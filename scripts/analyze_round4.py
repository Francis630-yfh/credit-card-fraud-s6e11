"""Compare fixed round-four candidates on the reused development rows only.

This script deliberately reads neither OOF predictions nor the earlier outer
holdout. Its fixed anchor and blend grid are screening diagnostics; repeated
search on these labels cannot certify independent generalisation or significance.
Re-running with unchanged candidate files repeats the same cases, not new trials.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
ANCHOR_NAMES = ("digit_boost_m20", "digit_boost_multismooth")
EXPECTED_ANCHOR_AUC = 0.9464421633017676
EXPECTED_ID_HASH = "b87755cf05baeb7aeb596ecd9999481e2a85205d1094dd46e59a273519c9c2de"
WEIGHTS = (0.1, 0.25, 0.5)
CLIP = 1e-7


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ordered_id_hash(ids: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def label_signature(ids: np.ndarray, labels: np.ndarray) -> str:
    """A stable, canonical-order signature of IDs together with their labels."""
    digest = hashlib.sha256()
    digest.update(np.asarray(ids, dtype="<i8").tobytes())
    digest.update(np.asarray(labels, dtype="int8").tobytes())
    return digest.hexdigest()


def read_predictions(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, float_precision="round_trip")
    if list(frame.columns) != ["id", "y_true", "y_pred"]:
        raise ValueError(f"Unexpected prediction columns: {path}")
    if frame.isna().any().any() or not frame.id.is_unique:
        raise ValueError(f"Missing values or duplicate IDs: {path}")
    raw_ids = frame.id.to_numpy()
    if not np.issubdtype(raw_ids.dtype, np.integer):
        raise ValueError(f"IDs must be saved as integers: {path}")
    if not np.isin(frame.y_true.to_numpy(), [0, 1]).all():
        raise ValueError(f"Labels must be 0/1: {path}")
    probabilities = frame.y_pred.to_numpy(dtype="float64")
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError(f"Invalid probability range: {path}")
    return frame


def metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, np.clip(probabilities, CLIP, 1 - CLIP))),
    }


def load_aligned(directory: Path, ids: np.ndarray, labels: np.ndarray) -> tuple:
    meta_path = directory / "metrics.json"
    pred_path = directory / "selection_predictions.csv"
    record = json.loads(meta_path.read_text())
    if record.get("candidate") != directory.name:
        raise ValueError(f"Metadata candidate name differs from its directory: {meta_path}")
    frame = read_predictions(pred_path)
    if len(frame) != len(ids) or not np.array_equal(np.sort(frame.id.to_numpy()), np.sort(ids)):
        raise ValueError(f"Development ID set differs from the anchor: {pred_path}")
    originally_aligned = np.array_equal(frame.id.to_numpy(), ids)
    aligned = frame.set_index("id").loc[ids]
    if not np.array_equal(aligned.y_true.to_numpy(), labels):
        raise ValueError(f"Development labels differ from the anchor: {pred_path}")
    declared_hash = record.get("selection_id_hash")
    if declared_hash != ordered_id_hash(ids):
        raise ValueError(f"Missing/inconsistent metadata selection_id_hash: {meta_path}")
    probabilities = aligned.y_pred.to_numpy(dtype="float64")
    measured = metrics(labels, probabilities)
    reported = record.get("selection_metrics", record.get("selection", {}))
    checked = {}
    for key, value in measured.items():
        if key in reported:
            error = abs(value - float(reported[key]))
            if error > 1e-9:
                raise ValueError(f"Reported {key} disagrees by {error}: {meta_path}")
            checked[key] = error
    audit = {
        "metrics_path": str(meta_path.relative_to(ROOT)),
        "prediction_path": str(pred_path.relative_to(ROOT)),
        "metrics_sha256": sha256(meta_path),
        "prediction_sha256": sha256(pred_path),
        "source_order_already_canonical": bool(originally_aligned),
        "canonical_selection_id_hash": ordered_id_hash(ids),
        "canonical_id_label_hash": label_signature(ids, labels),
        "metadata_metrics_absolute_errors": checked,
        "reported_selection_budget_count": max(1, len(record.get("selection_curve", []))),
    }
    return probabilities, record, measured, audit


def family(name: str, record: dict) -> str:
    kind = str(record.get("kind", record.get("model_kind", ""))).lower()
    if "cat" in kind or name.startswith("cat_"):
        return "catboost"
    if name.startswith("enc_") or "encoding" in kind:
        return "encoding"
    if "neural" in kind or name.startswith("nn_"):
        return "neural"
    if "xgb" in kind or name.startswith("xgb_"):
        return "xgboost"
    return kind or "other"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/round4")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    experiments = output / "experiments"
    output.mkdir(parents=True, exist_ok=True)

    anchor_root = ROOT / "outputs/round3/experiments"
    reference = read_predictions(anchor_root / ANCHOR_NAMES[0] / "selection_predictions.csv")
    ids = reference.id.to_numpy(dtype="int64")
    labels = reference.y_true.to_numpy(dtype="int8")
    if ordered_id_hash(ids) != EXPECTED_ID_HASH:
        raise ValueError("Round-three reference split hash changed")
    components, source_audit, component_rows = [], {}, []
    for name in ANCHOR_NAMES:
        probabilities, record, measured, audit = load_aligned(anchor_root / name, ids, labels)
        components.append(probabilities)
        source_audit[f"round3/{name}"] = audit
        component_rows.append({
            "name": name, "type": "reference_component", "family": "round3_reference",
            "candidate": name, "blend_space": None, "candidate_weight": None,
            **measured,
        })
    anchor_logits = np.mean([logit(np.clip(p, CLIP, 1 - CLIP)) for p in components], axis=0)
    anchor = expit(anchor_logits)
    anchor_metrics = metrics(labels, anchor)
    if abs(anchor_metrics["roc_auc"] - EXPECTED_ANCHOR_AUC) > 1e-12:
        raise ValueError(f"Fixed anchor AUC changed: {anchor_metrics['roc_auc']}")
    rows = [{
        "name": "round3_fixed_anchor", "type": "anchor", "family": "round3_reference",
        "candidate": None, "blend_space": "logit", "candidate_weight": None,
        **anchor_metrics,
    }, *component_rows]
    standalone, skipped, loaded = [], [], []
    anchor_ranks = rankdata(anchor)
    for directory in sorted(experiments.iterdir() if experiments.exists() else []):
        if not directory.is_dir():
            continue
        required = (directory / "metrics.json", directory / "selection_predictions.csv")
        if not all(path.is_file() for path in required):
            skipped.append({"candidate": directory.name, "reason": "Completion files are not both present"})
            continue
        probabilities, record, measured, audit = load_aligned(directory, ids, labels)
        name, kind = directory.name, family(directory.name, record)
        source_audit[f"round4/{name}"] = audit
        loaded.append(name)
        rank_correlation = (
            float(np.corrcoef(anchor_ranks, rankdata(probabilities))[0, 1])
            if np.ptp(probabilities) > 0 else None
        )
        single = {
            "name": name, "type": "standalone", "family": kind,
            "candidate": name, "blend_space": None, "candidate_weight": 1.0,
            "anchor_rank_correlation": rank_correlation, **measured,
        }
        rows.append(single)
        standalone.append(single)
        for weight in WEIGHTS:
            variants = {
                "logit": expit((1 - weight) * anchor_logits + weight * logit(np.clip(probabilities, CLIP, 1 - CLIP))),
                "probability": (1 - weight) * anchor + weight * probabilities,
            }
            for space, prediction in variants.items():
                rows.append({
                    "name": f"anchor+{weight:g}*{name}:{space}",
                    "type": "fixed_blend", "family": kind, "candidate": name,
                    "blend_space": space, "candidate_weight": weight,
                    "anchor_rank_correlation": rank_correlation,
                    **metrics(labels, prediction),
                })
    for row in rows:
        row["delta_auc_vs_anchor"] = row["roc_auc"] - anchor_metrics["roc_auc"]
    rows.sort(key=lambda row: (-row["roc_auc"], row["name"]))

    groups = {}
    for kind in sorted({row["family"] for row in standalone}):
        singles = [row for row in rows if row["family"] == kind and row["type"] == "standalone"]
        blends = [row for row in rows if row["family"] == kind and row["type"] == "fixed_blend"]
        best_single, best_blend = max(singles, key=lambda row: row["roc_auc"]), max(blends, key=lambda row: row["roc_auc"])
        groups[kind] = {
            "completed_candidates": len(singles),
            "best_standalone": best_single,
            "best_fixed_anchor_blend": best_blend,
            "observed_positive_blend_increment": bool(best_blend["delta_auc_vs_anchor"] > 0),
            "increment_at_least_0_0001": bool(best_blend["delta_auc_vs_anchor"] >= 0.0001),
            "interpretation": "Descriptive reused-development screening only; neither sign nor this threshold proves significance.",
        }
    candidate_budget_count = sum(source_audit[f"round4/{name}"]["reported_selection_budget_count"] for name in loaded)
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Repeated development comparison; no OOF or old outer predictions/labels loaded.",
        "split": {
            "rows": len(ids), "positives": int(labels.sum()),
            "selection_id_hash": ordered_id_hash(ids), "canonical_id_label_hash": label_signature(ids, labels),
        },
        "fixed_anchor": {
            "components": list(ANCHOR_NAMES), "weights": [0.5, 0.5], "space": "logit", "clip": CLIP,
            "expected_auc": EXPECTED_ANCHOR_AUC, "metrics": anchor_metrics,
        },
        "fixed_grid": {"candidate_weights": list(WEIGHTS), "spaces": ["logit", "probability"], "anchor_weight": "1-candidate_weight"},
        "search_accounting": {
            "completed_round4_candidates": len(loaded),
            "round4_standalone_cases": len(loaded),
            "fixed_anchor_blend_cases": len(loaded) * len(WEIGHTS) * 2,
            "round4_comparison_cases": len(loaded) * (1 + len(WEIGHTS) * 2),
            "reported_round4_model_budget_cases_lower_bound": candidate_budget_count,
            "extra_budget_cases_before_saved_best_predictions": candidate_budget_count - len(loaded),
            "reference_cases_in_table": 3,
            "accounting_note": "Counts are unique saved candidates and this fixed grid at this snapshot, not cumulative reruns; earlier unrecorded searches, inner stopping trials and prior rounds are not fully counted.",
            "selection_bias_note": "Both saved model budgets and any best row in this table were selected using reused development labels; scores are optimistic selection diagnostics and are not untouched validation results.",
        },
        "groups": groups, "ranking": rows, "sources": source_audit, "skipped_incomplete": skipped,
        "recommendation_note": "Use only as a development screen before freezing a CV recipe. Do not tune weights using OOF or the earlier outer holdout; no statistical-significance claim is made here.",
    }
    json_path = output / "development_comparison.json"
    json_tmp = json_path.with_suffix(".json.tmp")
    json_tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    json_tmp.replace(json_path)
    csv_path = output / "development_comparison.csv"
    csv_tmp = csv_path.with_suffix(".csv.tmp")
    pd.DataFrame(rows).to_csv(csv_tmp, index=False)
    csv_tmp.replace(csv_path)
    print(json.dumps({
        "anchor_auc": anchor_metrics["roc_auc"], "completed_candidates": len(loaded),
        "comparison_cases": result["search_accounting"]["round4_comparison_cases"],
        "groups": {key: {
            "best_standalone": value["best_standalone"]["name"],
            "standalone_auc": value["best_standalone"]["roc_auc"],
            "best_blend": value["best_fixed_anchor_blend"]["name"],
            "blend_auc": value["best_fixed_anchor_blend"]["roc_auc"],
            "blend_gain": value["best_fixed_anchor_blend"]["delta_auc_vs_anchor"],
        } for key, value in groups.items()},
        "json_path": str(json_path), "csv_path": str(csv_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
