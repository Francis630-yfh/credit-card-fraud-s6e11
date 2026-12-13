"""Audit published Rishabh V7 regions and the inherited 10.5% frozen prefix.

This verifies fixed published rules descriptively on the supplied train labels.
It neither discovers rules nor calls the result independent cross-validation.
The source's final Tier-2 probability gates cannot be reconstructed from its
three final ranking CSVs, and are explicitly kept separate from the raw union.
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
from fraud_public_v6 import align_csv_predictions

FLAGS = ["cvv_retry_count", "prior_disputes", "is_new_merchant",
         "is_foreign_transaction", "used_vpn", "ip_country_mismatch",
         "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
COLS = ["id", "merchant_risk_score", "velocity_score", "hours_since_last_txn",
        "txn_count_last_24h", "distance_from_home_km", "auth_method", *FLAGS]
INPUTS = {
    "train": ("data/train.csv", "87eaa10b8d17a7e4f657b8da1c66242431338bdd8b6ad45861521ac0c0e9fbd5"),
    "test": ("data/test.csv", "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0"),
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
    "anchor98": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "source99": ("outputs/round10/public_inputs/areebbb_v34/submission.csv", "f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff"),
    "s032": ("outputs/round10/final/submission_round10_middle_s032.csv", "7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985"),
    "s064": ("outputs/round10/final/submission_round10_middle_s064.csv", "47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf"),
    "rule_source": ("outputs/round10/references/research/rishabhbafnaiiitd_new.extracted.py", "0f43b8d8272ff3e54b4e4a043731012448700a3aba1a65a8d857b6ab57d536e8"),
}
RULE_DESCRIPTIONS = {
    "z01": "risk<13.1",
    "z02": "velocity<=4.1 and risk<=21.5",
    "z03": "velocity<=5.8 and risk<=20.1",
    "z04": "velocity<=10 and risk<=13.6",
    "z05": "clean and velocity<=4.1 and risk<=34.6",
    "z06": "clean and velocity<=6 and risk<=25.3",
    "z07": "clean and velocity<=10 and risk<=16.8",
    "z08": "clean and hours_since_last_txn<=1.70 and velocity<=10",
    "z09": "clean and txn_count_last_24h<=1 and velocity<=16 and risk<=25",
    "z10": "clean and distance_from_home_km<=5.3 and velocity<=16 and risk<=23.5",
    "z11": "clean and auth_method=Biometric and velocity<=8 and risk<=60",
    "z12": "clean and auth_method=Biometric and velocity<=16 and risk<=28",
    "z13": "clean and auth_method=PIN and velocity<=10 and risk<=31.5",
    "z14": "clean and velocity<=18 and risk<=16.2",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixed_rule_masks(frame):
    clean = frame[FLAGS].eq(0).all(axis=1).to_numpy()
    r, v = frame.merchant_risk_score.to_numpy(), frame.velocity_score.to_numpy()
    hrs, txn = frame.hours_since_last_txn.to_numpy(), frame.txn_count_last_24h.to_numpy()
    dst = frame.distance_from_home_km.to_numpy()
    bio, pin = frame.auth_method.eq("Biometric").to_numpy(), frame.auth_method.eq("PIN").to_numpy()
    rules = {
        "z01": r < 13.1,
        "z02": (v <= 4.1) & (r <= 21.5),
        "z03": (v <= 5.8) & (r <= 20.1),
        "z04": (v <= 10.) & (r <= 13.6),
        "z05": clean & (v <= 4.1) & (r <= 34.6),
        "z06": clean & (v <= 6.) & (r <= 25.3),
        "z07": clean & (v <= 10.) & (r <= 16.8),
        "z08": clean & (hrs <= 1.70) & (v <= 10.),
        "z09": clean & (txn <= 1) & (v <= 16.) & (r <= 25.),
        "z10": clean & (dst <= 5.3) & (v <= 16.) & (r <= 23.5),
        "z11": clean & bio & (v <= 8.) & (r <= 60.),
        "z12": clean & bio & (v <= 16.) & (r <= 28.),
        "z13": clean & pin & (v <= 10.) & (r <= 31.5),
        "z14": clean & (v <= 18.) & (r <= 16.2),
    }
    rules["base_z01_to_z07"] = np.logical_or.reduce([rules[f"z{i:02d}"] for i in range(1, 8)])
    rules["tier1_z01_to_z10"] = np.logical_or.reduce([rules[f"z{i:02d}"] for i in range(1, 11)])
    rules["tier2_z11_to_z14"] = np.logical_or.reduce([rules[f"z{i:02d}"] for i in range(11, 15)])
    rules["all14_raw_union"] = rules["tier1_z01_to_z10"] | rules["tier2_z11_to_z14"]
    return rules


def mask_geometry(scores, mask):
    ranks = rankdata(scores)
    return {
        "rows": int(mask.sum()),
        "min_rank": float(ranks[mask].min()), "max_rank": float(ranks[mask].max()),
        "first_nonregion_rank": float(ranks[~mask].min()),
        "all_region_strictly_below_all_other_rows": bool(scores[mask].max() < scores[~mask].min()),
        "region_rows_above_first_nonregion_row": int(np.count_nonzero(mask & (scores >= scores[~mask].min()))),
        "nonregion_rows_in_first_region_count_positions": int(np.count_nonzero((ranks <= mask.sum()) & ~mask)),
    }


def main():
    for key, (relative, expected) in INPUTS.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    sample = pd.read_csv(ROOT / INPUTS["sample"][0])
    train = pd.read_csv(ROOT / INPUTS["train"][0], usecols=COLS + ["is_fraud"])
    test = pd.read_csv(ROOT / INPUTS["test"][0], usecols=COLS)
    if len(train) != 699960 or len(test) != 299984 or not np.array_equal(test.id, sample.id):
        raise ValueError("Official row count/ID mismatch")
    tr_masks, te_masks = fixed_rule_masks(train), fixed_rule_masks(test)
    y = train.is_fraud.to_numpy()
    rule_statistics = {}
    for name in tr_masks:
        tr_mask, te_mask = tr_masks[name], te_masks[name]
        rule_statistics[name] = {
            "description": RULE_DESCRIPTIONS.get(name, name),
            "train_rows": int(tr_mask.sum()), "train_positives": int(y[tr_mask].sum()),
            "test_rows": int(te_mask.sum()),
            "is_independent_cv_measurement": False,
        }
    if (tr_masks["all14_raw_union"].sum() != 66749 or te_masks["all14_raw_union"].sum() != 28548
            or y[tr_masks["all14_raw_union"]].sum() != 0):
        raise ValueError("Exact published union counts changed")
    preds = {key: align_csv_predictions(ROOT / INPUTS[key][0], sample.id) for key in ("anchor98", "source99", "s032", "s064")}
    prefix = preds["anchor98"] <= .105
    all_zone = te_masks["all14_raw_union"]
    extra = prefix & ~all_zone
    anchor_ranks = rankdata(preds["anchor98"])
    frozen_geometry = {}
    for name, scores in preds.items():
        rs = rankdata(scores)
        frozen_geometry[name] = {
            "frozen_prefix": mask_geometry(scores, prefix),
            "raw14_regions": mask_geometry(scores, all_zone),
            "tier1_unconditional_regions": mask_geometry(scores, te_masks["tier1_z01_to_z10"]),
            "extra_nonzone_frozen_rows": {"rows": int(extra.sum()),
                "rank_min": float(rs[extra].min()), "rank_max": float(rs[extra].max()),
                "ranking_changes_vs_anchor": int(np.count_nonzero(rs[extra] != anchor_ranks[extra]))},
            "prefix_global_rank_changes_vs_anchor": int(np.count_nonzero(rs[prefix] != anchor_ranks[prefix])),
        }
    # Describe the fixed extra block, without calling it fraud-free or mining
    # corresponding train thresholds. Complete source-matched OOF is absent.
    extra_stats = {column: {str(q): float(np.quantile(test[column].to_numpy()[extra], q))
                           for q in (0., .25, .5, .75, 1.)}
                   for column in ("merchant_risk_score", "velocity_score", "hours_since_last_txn",
                                  "distance_from_home_km", "txn_count_last_24h")}
    extra_ids = sample.id.to_numpy(dtype=np.int64)[extra]
    prefix_breakdown = {
        "prefix_threshold_on_anchor_score": .105, "prefix_rows": int(prefix.sum()),
        "raw14_union_test_rows": int(all_zone.sum()),
        "raw14_rows_inside_prefix": int(np.count_nonzero(all_zone & prefix)),
        "raw14_rows_outside_prefix": int(np.count_nonzero(all_zone & ~prefix)),
        "extra_nonzone_prefix_rows": int(extra.sum()),
        "extra_row_ids_in_sample_order_int64le_sha256": hashlib.sha256(np.ascontiguousarray(extra_ids, dtype="<i8").tobytes()).hexdigest(),
        "extra_test_feature_quantiles_descriptive_only": extra_stats,
        "extra_train_positive_count": None,
        "why_extra_train_count_unknown": "The selection is a threshold on a test-only final public ranking. No train-side ranking of the complete scored source exists locally; the 2,950 test rows cannot be mapped to train rows or labelled using component-only OOF.",
    }
    parked = np.zeros(len(test), dtype=bool)
    sorted_indices = np.argsort(preds["anchor98"], kind="stable")
    for index in sorted_indices:
        if not all_zone[index]:
            break
        parked[index] = True
    outcome = {
        "passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": {"author": "rishabhbafnaiiitd", "version": 7, "run_id": 375776692,
            "notebook": "https://www.kaggle.com/code/rishabhbafnaiiitd/s6e11-minimal-essential-sota-pipeline?scriptVersionId=375776692",
            "source_text_sha256": INPUTS["rule_source"][1]},
        "input_sha256": {relative: digest for relative, digest in INPUTS.values()},
        "script_sha256": sha(Path(__file__)), "clean_flags": FLAGS,
        "rules": rule_statistics, "prefix_breakdown": prefix_breakdown,
        "prediction_geometry": frozen_geometry,
        "final_parking_gate": {
            "source_formula": "tier1(Z1-Z10) OR (tier2(Z11-Z14) AND tst_orth_prob<.01 AND m34_tst_prob<.01)",
            "raw_rule_union_is_not_necessarily_actual_gate": True,
            "exact_gate_reconstructed": False,
            "missing_inputs": ["source V7 98-stack calibrated test probabilities", "source V7 34-stack calibrated test probabilities"],
            "initial_contiguous_raw14_block_rows_in_anchor": int(parked.sum()),
            "block_is_only_rank_geometry_not_exact_gate_identification": True,
        },
        "oof_assessment": {
            "source_matched_full_oof_available": False,
            "monya34_pack_available_at_time_of_audit": False,
            "component_oof_can_prove_extra2950_fraud_free": False,
            "published_zero_support_is_independent_cv": False,
            "source_claimed_heldout_checks_reproduced": False,
            "reason": "Rules are fixed public discoveries checked on the full official training sample. This audit does not rerun discovery within held-out folds and has not obtained the source20k data. Zero observed positives is descriptive support, not a test-set guarantee.",
        },
        "controlled_unfreeze_assessment": {
            "extra_nonzone_prefix_is_heuristic_margin": True,
            "unfreezing_can_create_new_ranking_direction": True,
            "safe_or_better_auc_established": False,
            "raw14_is_already_exact_bottom_block_in_all_checked_files": True,
            "existing_middle_gate_is_zero_at_anchor_score_le_0105": True,
            "shrinking_frozen_mask_alone_does_not_supply_a_new_signal": True,
            "suggestion": "If tested, preserve the raw14 bottom block and its existing internal order, then apply one small predeclared independent correction to the extra non-region low-score rows. Keeping raw14 frozen instead of the larger prefix need not change the original ordering. The existing middle gate is zero below .105, so the additional 2,950 rows need an explicit different gate or independent signal to receive a correction; do not call unfreezing alone a new predictive model.",
            "avoid": "Do not label the extra rows negative, loosen public rules based on train labels, claim independent CV, or interpret rank movement as AUC gain.",
        },
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read": True, "labels_used_for_rule_discovery_or_parameter_fit": False,
        "csv_exported": False, "network_used": False, "credentials_read": False,
        "automatic_submission_performed": False,
    }
    out = ROOT / "outputs/round11/diagnostics/frozen_region_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(outcome, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"audit": str(out), "rules_union": rule_statistics["all14_raw_union"],
        "prefix_breakdown": {key: value for key, value in prefix_breakdown.items() if key != "extra_test_feature_quantiles_descriptive_only"},
        "prediction_geometry": frozen_geometry, "final_parking_gate": outcome["final_parking_gate"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
