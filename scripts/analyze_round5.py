"""Screen round-five models against the frozen round-four development blend.

Only selection_predictions.csv and its metrics.json are read. Neither old outer
holdout predictions nor OOF predictions are read. The blend weights below are
fixed before comparison; a favourable row is a reused-development diagnostic,
not an independent estimate of generalisation or statistical significance.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import rankdata

from analyze_round4 import (
    CLIP, EXPECTED_ID_HASH, label_signature, load_aligned, metrics,
    ordered_id_hash, read_predictions, sha256,
)


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_ROUND3_AUC = 0.9464421633017676
EXPECTED_ROUND4_AUC = 0.9466121321283523
WEIGHTS = (0.1, 0.25, 0.5, 0.75)
ROUND3_COMPONENTS = ("digit_boost_m20", "digit_boost_multismooth")
ROUND4_COMPONENTS = ("lgb_enc_scalecv3", "cat_offset_d2_long")


def family(name: str, record: dict) -> str:
    kind = str(record.get("kind", record.get("model_kind", ""))).lower()
    if "character" in kind or name.startswith("char_"):
        return "numeric_character_network"
    if "realmlp" in name or "neural" in kind:
        return "realmlp"
    if name.startswith("neighbor"):
        return "neighbor_frequency"
    if name.startswith("tebag"):
        return "target_encoding_bag"
    return kind or "other"


def paired_auc_interval(labels: np.ndarray, reference: np.ndarray, candidate: np.ndarray) -> dict:
    """Paired DeLong/Wald interval using per-positive and per-negative placements.

    Searchsorted gives half credit for ties. Differencing the placements before
    estimating their variance retains the covariance between paired predictions.
    """
    positives, negatives = labels == 1, labels == 0
    m, n = int(positives.sum()), int(negatives.sum())
    if min(m, n) < 2:
        raise ValueError("Paired AUC interval requires at least two observations of each class")

    def placements(scores):
        pos, neg = scores[positives], scores[negatives]
        sorted_pos, sorted_neg = np.sort(pos), np.sort(neg)
        v_pos = (np.searchsorted(sorted_neg, pos, "left") + np.searchsorted(sorted_neg, pos, "right")) / (2. * n)
        v_neg = 1. - (np.searchsorted(sorted_pos, neg, "left") + np.searchsorted(sorted_pos, neg, "right")) / (2. * m)
        return v_pos, v_neg

    ref_pos, ref_neg = placements(reference)
    new_pos, new_neg = placements(candidate)
    reference_auc, candidate_auc = float(ref_pos.mean()), float(new_pos.mean())
    delta = candidate_auc - reference_auc
    variance = float(np.var(new_pos - ref_pos, ddof=1) / m + np.var(new_neg - ref_neg, ddof=1) / n)
    standard_error = float(np.sqrt(max(variance, 0.)))
    radius = NormalDist().inv_cdf(.975) * standard_error
    return {
        "method": "Paired DeLong placement covariance with ties; asymptotic normal 95% interval",
        "reference_auc": reference_auc, "candidate_auc": candidate_auc,
        "delta_auc": delta, "standard_error": standard_error,
        "confidence_level": .95, "lower": delta - radius, "upper": delta + radius,
        "includes_zero": bool(delta - radius <= 0 <= delta + radius),
        "rows": len(labels), "positives": m, "negatives": n,
        "selection_caveat": "Diagnostic only: reused development labels and prior/current searches make this interval conditional on selected predictions. It does not correct model/weight-selection bias or prove independent generalisation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/round5")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    experiments = output / "experiments"
    output.mkdir(parents=True, exist_ok=True)

    round3_root = ROOT / "outputs/round3/experiments"
    round4_root = ROOT / "outputs/round4/experiments"
    reference = read_predictions(round3_root / ROUND3_COMPONENTS[0] / "selection_predictions.csv")
    ids = reference.id.to_numpy(dtype="int64")
    labels = reference.y_true.to_numpy(dtype="int8")
    if ordered_id_hash(ids) != EXPECTED_ID_HASH:
        raise ValueError("Frozen development selection ID hash changed")

    sources, rows, logits = {}, [], {}
    for round_name, directory, names in (
        ("round3", round3_root, ROUND3_COMPONENTS),
        ("round4", round4_root, ROUND4_COMPONENTS),
    ):
        for name in names:
            probabilities, record, measured, audit = load_aligned(directory / name, ids, labels)
            sources[f"{round_name}/{name}"] = audit
            logits[name] = logit(np.clip(probabilities, CLIP, 1 - CLIP))
            rows.append({
                "name": f"{round_name}/{name}", "type": "reference_component",
                "family": "frozen_reference", "candidate": None,
                "blend_space": None, "candidate_weight": None, **measured,
            })
    round3_logits = .5 * logits[ROUND3_COMPONENTS[0]] + .5 * logits[ROUND3_COMPONENTS[1]]
    round3 = expit(round3_logits)
    round3_metrics = metrics(labels, round3)
    if abs(round3_metrics["roc_auc"] - EXPECTED_ROUND3_AUC) > 1e-12:
        raise ValueError(f"Frozen round-three anchor changed: {round3_metrics['roc_auc']}")
    anchor_logits = .5 * round3_logits + .25 * logits[ROUND4_COMPONENTS[0]] + .25 * logits[ROUND4_COMPONENTS[1]]
    anchor = expit(anchor_logits)
    anchor_metrics = metrics(labels, anchor)
    if abs(anchor_metrics["roc_auc"] - EXPECTED_ROUND4_AUC) > 1e-12:
        raise ValueError(f"Frozen round-four anchor changed: {anchor_metrics['roc_auc']}")
    for name, measured in (("round3_fixed_anchor", round3_metrics), ("round4_fixed_anchor", anchor_metrics)):
        rows.append({
            "name": name, "type": "anchor" if name.startswith("round4") else "earlier_reference",
            "family": "frozen_reference", "candidate": None,
            "blend_space": "logit", "candidate_weight": None, **measured,
        })

    loaded, skipped, standalone = [], [], []
    best_new_row, best_new_prediction = None, None
    best_single_row, best_single_prediction = None, None
    anchor_ranks = rankdata(anchor)
    for directory in sorted(experiments.iterdir() if experiments.exists() else []):
        if not directory.is_dir():
            continue
        completion = [directory / "metrics.json", directory / "selection_predictions.csv"]
        missing = [p.name for p in completion if not p.is_file()]
        if missing:
            skipped.append({"candidate": directory.name, "missing": missing,
                            "reason": "Require both saved metadata and selection predictions; no metrics inferred from unfinished outputs."})
            continue
        probabilities, record, measured, audit = load_aligned(directory, ids, labels)
        name, kind = directory.name, family(directory.name, record)
        audit["checkpoint_status"] = record.get("checkpoint_status", "Not specified by candidate metadata")
        sources[f"round5/{name}"] = audit
        loaded.append(name)
        correlation = float(np.corrcoef(anchor_ranks, rankdata(probabilities))[0, 1]) if np.ptp(probabilities) else None
        single = {
            "name": name, "type": "standalone", "family": kind,
            "candidate": name, "blend_space": None, "candidate_weight": 1.,
            "anchor_rank_correlation": correlation, **measured,
        }
        standalone.append(single)
        rows.append(single)
        if best_new_row is None or single["roc_auc"] > best_new_row["roc_auc"]:
            best_new_row, best_new_prediction = single, probabilities.copy()
        if best_single_row is None or single["roc_auc"] > best_single_row["roc_auc"]:
            best_single_row, best_single_prediction = single, probabilities.copy()
        candidate_logits = logit(np.clip(probabilities, CLIP, 1 - CLIP))
        for weight in WEIGHTS:
            variants = {
                "logit": expit((1 - weight) * anchor_logits + weight * candidate_logits),
                "probability": (1 - weight) * anchor + weight * probabilities,
            }
            for space, prediction in variants.items():
                row = {
                    "name": f"anchor+{weight:g}*{name}:{space}", "type": "fixed_blend",
                    "family": kind, "candidate": name, "blend_space": space,
                    "candidate_weight": weight, "anchor_rank_correlation": correlation,
                    **metrics(labels, prediction),
                }
                rows.append(row)
                if best_new_row is None or row["roc_auc"] > best_new_row["roc_auc"]:
                    best_new_row, best_new_prediction = row, prediction.copy()
    for row in rows:
        row["delta_auc_vs_anchor"] = row["roc_auc"] - anchor_metrics["roc_auc"]
        row["delta_ap_vs_anchor"] = row["average_precision"] - anchor_metrics["average_precision"]
        row["delta_log_loss_vs_anchor"] = row["log_loss"] - anchor_metrics["log_loss"]
    rows.sort(key=lambda row: (-row["roc_auc"], row["name"]))

    candidate_summaries = {}
    for single in standalone:
        name = single["candidate"]
        blends = [r for r in rows if r["candidate"] == name and r["type"] == "fixed_blend"]
        best = max(blends, key=lambda r: r["roc_auc"])
        candidate_summaries[name] = {
            "family": single["family"], "standalone": single, "best_fixed_blend": best,
            "all_eight_blends_positive": all(r["delta_auc_vs_anchor"] > 0 for r in blends),
            "positive_fixed_blend_cases": sum(r["delta_auc_vs_anchor"] > 0 for r in blends),
            "best_increment_at_least_0_0001": best["delta_auc_vs_anchor"] >= .0001,
            "interpretation": "Screening only. A positive observed delta, including one above 0.0001, is not a significance claim.",
        }
    count = len(loaded)
    budget = sum(sources[f"round5/{name}"]["reported_selection_budget_count"] for name in loaded)
    paired_ci = {
        "round4_anchor_vs_round3_anchor": paired_auc_interval(labels, round3, anchor),
        "best_new_case_vs_round4_anchor": (
            {"case_name": best_new_row["name"], **paired_auc_interval(labels, anchor, best_new_prediction)}
            if best_new_row is not None else None
        ),
        "best_new_standalone_vs_round4_anchor": (
            {"case_name": best_single_row["name"], **paired_auc_interval(labels, anchor, best_single_prediction)}
            if best_single_row is not None else None
        ),
    }
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Reused development selection only. No OOF or old outer holdout predictions/labels read. No training performed.",
        "split": {"rows": len(ids), "positives": int(labels.sum()),
                  "selection_id_hash": ordered_id_hash(ids), "canonical_id_label_hash": label_signature(ids, labels)},
        "fixed_anchor": {
            "name": "round4_fixed_anchor", "space": "logit", "clip": CLIP,
            "nested_components": {"round3_fixed_anchor": .5, "lgb_enc_scalecv3": .25, "cat_offset_d2_long": .25},
            "flattened_components": {"round3/digit_boost_m20": .25, "round3/digit_boost_multismooth": .25,
                                     "round4/lgb_enc_scalecv3": .25, "round4/cat_offset_d2_long": .25},
            "round3_expected_auc": EXPECTED_ROUND3_AUC, "round3_measured_metrics": round3_metrics,
            "expected_auc": EXPECTED_ROUND4_AUC, "metrics": anchor_metrics,
        },
        "fixed_grid": {"candidate_weights": list(WEIGHTS), "spaces": ["logit", "probability"],
                       "anchor_weight": "1-candidate_weight", "additional_subset_or_joint_weight_search": False},
        "search_accounting": {
            "completed_round5_candidates": count, "round5_standalone_cases": count,
            "fixed_anchor_blend_cases": count * len(WEIGHTS) * 2,
            "round5_comparison_cases": count * (1 + len(WEIGHTS) * 2),
            "reported_model_budget_cases_lower_bound": budget,
            "extra_budget_cases_before_saved_best_predictions": budget - count,
            "reference_cases_in_table": 6,
            "incomplete_directories": len(skipped),
            "accounting_note": "Counts are unique completed saved candidates and the fixed grid at this snapshot; unchanged reruns do not constitute new trials. Internal stopping, failed configurations, and all prior-round searches are not fully counted here.",
            "selection_bias_note": "The anchor itself was selected in an earlier search on these same labels. Comparing more cases and reporting their maximum adds selection bias. New OOF must be a diagnostic after recipe freeze, never a source for blend-weight tuning.",
        },
        "candidate_summaries": candidate_summaries, "ranking": rows,
        "baseline_auc": anchor_metrics["roc_auc"],
        "candidates": [{"candidate": r["candidate"], "family": r["family"], "auc": r["roc_auc"],
                        "average_precision": r["average_precision"], "log_loss": r["log_loss"]} for r in standalone],
        "cases": [r for r in rows if r["type"] in ("standalone", "fixed_blend")],
        "best_case": best_new_row, "paired_ci": paired_ci,
        "sources": sources, "skipped_incomplete": skipped,
        "script_sha256": sha256(Path(__file__)),
        "helper_script_sha256": sha256(Path(__file__).with_name("analyze_round4.py")),
        "recommendation_note": "Use a meaningful development gain and methodological diversity to decide whether to freeze a new recipe for CV. No observed gain here establishes 0.956 Public AUC or statistical significance.",
    }
    for suffix, content in (("json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n"),
                            ("csv", pd.DataFrame(rows).to_csv(index=False))):
        path = output / f"development_comparison.{suffix}"
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(content)
        temporary.replace(path)
    print(json.dumps({
        "anchor_metrics": anchor_metrics, "completed_candidates": loaded,
        "comparison_cases": result["search_accounting"]["round5_comparison_cases"],
        "best_case": best_new_row,
        "paired_ci": paired_ci,
        "candidate_best_blends": {name: {"name": summary["best_fixed_blend"]["name"],
            "roc_auc": summary["best_fixed_blend"]["roc_auc"],
            "delta_auc_vs_anchor": summary["best_fixed_blend"]["delta_auc_vs_anchor"]}
            for name, summary in candidate_summaries.items()},
        "skipped_incomplete": skipped, "json_path": str(output / "development_comparison.json"),
    }, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
