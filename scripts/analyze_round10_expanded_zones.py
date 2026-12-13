"""Audit published expanded zones; diagnostics are globally selected, not CV.

The published thresholds were inspected on all training labels. Applying these
fixed global rules to OOF predictions cannot turn their selected zero-fraud
property into an independent OOF validation of the zone policy.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from fraud_public_v6 import align_csv_predictions

FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant",
         "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def masks(df):
    r, v = df.merchant_risk_score.to_numpy(), df.velocity_score.to_numpy()
    clean = (df[FLAGS] == 0).all(axis=1).to_numpy()
    old = ((r < 13.1) | ((v <= 4.1) & (r <= 20.)) |
           (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6.) & (r <= 25.)))))
    rules = {
        "all_r_lt13p1": r < 13.1,
        "all_v_le4p1_r_le21p5": (v <= 4.1) & (r <= 21.5),
        "all_v_le5p8_r_le20p1": (v <= 5.8) & (r <= 20.1),
        "all_v_le10_r_le13p6": (v <= 10.) & (r <= 13.6),
        "clean_v_le4p1_r_le34p6": clean & (v <= 4.1) & (r <= 34.6),
        "clean_v_le6_r_le25p3": clean & (v <= 6.) & (r <= 25.3),
        "clean_v_le10_r_le16p8": clean & (v <= 10.) & (r <= 16.8),
    }
    new = np.logical_or.reduce(list(rules.values()))
    return old, new, rules


def force_zone(scores, mask):
    score = rankdata(scores, method="average").astype(float)
    score[mask] -= len(score) + 1
    return score


def main():
    tr_path, te_path = ROOT / "data/train.csv", ROOT / "data/test.csv"
    source = ROOT / "outputs/round10/references/research/monya1.extracted.py"
    train = pd.read_csv(tr_path, usecols=["id", "merchant_risk_score", "velocity_score", "is_fraud", *FLAGS])
    test = pd.read_csv(te_path, usecols=["id", "merchant_risk_score", "velocity_score", *FLAGS])
    old_tr, new_tr, tr_rules = masks(train)
    old_te, new_te, te_rules = masks(test)
    y = train.is_fraud.to_numpy()
    add_tr, add_te = new_tr & ~old_tr, new_te & ~old_te
    if np.any(old_tr & ~new_tr) or np.any(old_te & ~new_te):
        raise ValueError("Expansion must contain every original zone row")
    if new_te.sum() != 18440 or new_tr.sum() != 43086:
        raise ValueError("Published expanded-zone count differs")

    region_counts = {}
    seen_tr, seen_te = old_tr.copy(), old_te.copy()
    for name in tr_rules:
        atr, ate = tr_rules[name] & ~old_tr, te_rules[name] & ~old_te
        unique_tr, unique_te = tr_rules[name] & ~seen_tr, te_rules[name] & ~seen_te
        region_counts[name] = {
            "extra_train_vs_original_with_overlap": int(atr.sum()),
            "extra_train_frauds_with_overlap": int(y[atr].sum()),
            "extra_test_vs_original_with_overlap": int(ate.sum()),
            "new_unique_train_in_list_order": int(unique_tr.sum()),
            "new_unique_train_frauds_in_list_order": int(y[unique_tr].sum()),
            "new_unique_test_in_list_order": int(unique_te.sum()),
        }
        seen_tr |= tr_rules[name]
        seen_te |= te_rules[name]

    own_oof_path = ROOT / "outputs/round4/oof_round4.csv"
    oof = pd.read_csv(own_oof_path)
    if not np.array_equal(oof.id.to_numpy(), train.id.to_numpy()) or not np.array_equal(oof.y_true, y):
        raise ValueError("Own OOF alignment differs")
    q17 = ROOT / "outputs/round6/public_inputs/neural_pool/amanatar_q17"
    if not np.array_equal(np.load(q17 / "y_train.npy"), y):
        raise ValueError("Q17 labels/order differs")
    predictions = {"own_round4_oof": oof.y_pred.to_numpy(),
                   "public_q17_anchor_oof": np.load(q17 / "oof_anchor_095370.npy").astype(float)}
    folds = {"own_round4_oof": oof.fold.to_numpy(),
             "public_q17_anchor_oof": np.load(q17 / "folds.npy")}
    diagnostics = {}
    for name, pred in predictions.items():
        old, new = force_zone(pred, old_tr), force_zone(pred, new_tr)
        per_fold = []
        for f in sorted(np.unique(folds[name]).tolist()):
            mask = folds[name] == f
            a, b = roc_auc_score(y[mask], old[mask]), roc_auc_score(y[mask], new[mask])
            per_fold.append({"fold": int(f), "old_zones_auc": float(a), "expanded_zones_auc": float(b),
                             "delta": float(b-a), "added_rows": int((mask & add_tr).sum()),
                             "added_frauds": int(y[mask & add_tr].sum())})
        base_auc = roc_auc_score(y, pred)
        old_auc, new_auc = roc_auc_score(y, old), roc_auc_score(y, new)
        diagnostics[name] = {
            "raw_oof_auc": float(base_auc), "old_global_zones_auc": float(old_auc),
            "expanded_global_zones_auc": float(new_auc), "expanded_vs_old_delta": float(new_auc-old_auc),
            "selected_region_training_frauds_demoted": int(y[add_tr].sum()),
            "fold_descriptions_global_selected_rules": per_fold,
            "independent_validation_of_zone_policy": False,
            "not_AG_or_own_round9_CV": True,
        }
    baseline_path = ROOT / "outputs/round9/final/submission_round9_rate_w100.csv"
    baseline = align_csv_predictions(baseline_path, test.id)
    rank = (rankdata(baseline) - .5) / len(baseline)
    new_rank = (rankdata(force_zone(baseline, new_te)) - .5) / len(baseline)
    original_nonzone_floor = float(baseline[~new_te].min())
    leakage = add_te & (baseline >= original_nonzone_floor)
    test_geometry = {
        "measured_own_baseline_public": .95777,
        "added_test_rows": int(add_te.sum()),
        "added_above_expanded_nonzone_floor": int(leakage.sum()),
        "added_baseline_rank_percentiles": {str(p): float(np.quantile(rank[add_te], p)) for p in (0., .5, .9, .99, 1.)},
        "added_in_baseline_top20pct": int(np.count_nonzero(add_te & (rank >= .8))),
        "added_in_baseline_top5pct": int(np.count_nonzero(add_te & (rank >= .95))),
        "added_in_baseline_top1pct": int(np.count_nonzero(add_te & (rank >= .99))),
        "mean_absolute_rank_places_vs_own_baseline": float(np.abs(new_rank-rank).mean()*len(rank)),
        "new_public_score": None,
        "note": "This describes affected test ranks only; unknown test labels prevent an AUC-gain estimate.",
    }
    output = ROOT / "outputs/round10/diagnostics/expanded_zone_audit.json"
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"local_source": source.relative_to(ROOT).as_posix(), "sha256": sha(source),
                   "method_attribution": "monya1 public Notebook v12, published get_zones_v2",
                   "source_zone_name": "Z1-Z6", "implementation_rectangles": 7,
                   "flags_all_equal_zero_for_clean_regions": FLAGS},
        "official_data_sha256": {"train": sha(tr_path), "test": sha(te_path)},
        "original": {"train_rows": int(old_tr.sum()), "train_frauds": int(y[old_tr].sum()), "test_rows": int(old_te.sum())},
        "expanded": {"train_rows": int(new_tr.sum()), "train_frauds": int(y[new_tr].sum()), "test_rows": int(new_te.sum())},
        "added": {"train_rows": int(add_tr.sum()), "train_frauds": int(y[add_tr].sum()), "test_rows": int(add_te.sum())},
        "rules": region_counts, "oof_diagnostics_not_independent_policy_validation": diagnostics,
        "own_measured_w100_test_rank_geometry": test_geometry,
        "selection_bias": "Published thresholds were verified/discovered on all train labels. Zero frauds in these selected regions and the OOF gains after applying them are descriptive training support, not independent evidence that the policy generalizes.",
        "new_public_score": None, "csv_exported": False, "automatic_submission": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
