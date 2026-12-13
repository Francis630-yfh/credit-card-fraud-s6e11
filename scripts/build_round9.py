"""Two fixed weights on the exact Round 8 direction; no train or submission."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src"), "/tmp/fraud-competition-deps"]

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission
from fraud_rank_v6 import ZONES

FROZEN_V8 = ROOT / "scripts/build_round8.py"
FROZEN_V8_SHA256 = "6ff4ea0aa7c1fe771b8be171f6b6640a74c5a7184cc895a2db464b7d141078d4"
if hashlib.sha256(FROZEN_V8.read_bytes()).hexdigest() != FROZEN_V8_SHA256:
    raise ValueError("Frozen Round 8 helper implementation changed")
from build_round8 import INPUTS as ROUND8_INPUTS, sha, u, changes

INPUTS = dict(ROUND8_INPUTS)
INPUTS["round8_w050"] = (
    "outputs/round8/final/submission_round8_rate_orth050.csv",
    "62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c")
SPECS = (("w100", 1., "submission_round9_rate_w100.csv"),
         ("w150", 1.5, "submission_round9_rate_w150.csv"))


def rebuild():
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    sample, test = pd.read_csv(paths["sample"]), pd.read_csv(paths["test"])
    if len(sample) != 299984 or not np.array_equal(sample.id, test.id):
        raise ValueError("Official sample/test ID order differs")
    ag, ac, prediction_a, prediction_b, measured050 = [align_csv_predictions(paths[key], sample.id)
        for key in ("ag", "ac", "a", "b", "round8_w050")]
    curve = np.load(paths["curve"], allow_pickle=False)
    direction = np.load(paths["direction"], allow_pickle=False).astype(np.float64)
    if curve.ndim != 2 or curve.shape[0] != 2 or not np.isfinite(curve).all() or not np.all(np.diff(curve[0]) > 0):
        raise ValueError("Invalid pinned rank-to-risk curve")
    if direction.shape != (len(sample),) or not np.isfinite(direction).all():
        raise ValueError("Invalid pinned public direction")
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([
        z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published))
        for z in ZONES])
    nonzone = ~zones
    if int(zones.sum()) != 16730 or np.abs(direction[zones]).max() >= 1e-6:
        raise ValueError("Pinned zone mask/direction differs")

    def zr(raw):
        score = u(raw)
        score[zones] -= 2.
        return u(score)

    q = logit(u(ac))
    qc = np.clip(q, curve[0, 0], curve[0, -1])
    prior = expit(PchipInterpolator(curve[0], curve[1])(qc) + .5 * (q - qc))
    checks = {}

    def check_reference(name, rebuilt, observed):
        mismatch = int(np.count_nonzero(rankdata(rebuilt) != rankdata(observed)))
        if mismatch:
            raise ValueError(f"Frozen reference formula differs: {name}, {mismatch} rows")
        checks[name] = {"rank_mismatch_rows": mismatch, "ranking_and_ties_exact": True}

    check_reference("public_AG_t050", zr(prior + .5 * direction), ag)
    left = logit(u(ag))
    gap = left - logit(u(ac))
    continuation_cap = float(np.quantile(np.abs(gap[nonzone]), .99))
    clipped_gap = np.clip(gap, -continuation_cap, continuation_cap)
    check_reference("measured_A165", zr(left + 1.65 * clipped_gap), prediction_a)
    check_reference("measured_B205", zr(left + 2.05 * clipped_gap), prediction_b)

    # Reconstruct the original raw orth vector from the original pins, rather
    # than approximating it using the exported w=.50 CSV's rank difference.
    rate_t100 = zr(prior + direction)
    a, b = logit(u(prediction_a)), logit(u(prediction_b))
    residual, d = logit(u(rate_t100)) - a, b - a
    cap = float(np.quantile(np.abs(residual[nonzone]), .99))
    residual_clipped = np.clip(residual, -cap, cap)
    denominator = float(d[nonzone] @ d[nonzone])
    if not denominator > 0:
        raise ValueError("A/B transformed directions are identical")
    beta = float((residual_clipped[nonzone] @ d[nonzone]) / denominator)
    if not np.isclose(cap, .2133427930807628, rtol=0, atol=5e-15):
        raise ValueError("Original Round 8 residual cap changed")
    if not np.isclose(beta, -1.467080797006498, rtol=0, atol=5e-13):
        raise ValueError("Original Round 8 projection coefficient changed")
    orth = residual_clipped - beta * d
    check_reference("measured_round8_w050", zr(a + .50 * orth), measured050)
    predictions = {name: zr(a + weight * orth) for name, weight, _ in SPECS}
    for name, prediction in predictions.items():
        if not np.isfinite(prediction).all() or not prediction[zones].max() < prediction[nonzone].min():
            raise ValueError(f"Invalid final ranking: {name}")
    statistics = {name: {"weight": weight,
                        "rank_changes_vs_measured_w050": changes(predictions[name], measured050),
                        "rank_changes_vs_A165": changes(predictions[name], prediction_a),
                        "new_public_score": None, "new_cv_score": None}
                  for name, weight, _ in SPECS}
    statistics["w150"]["rank_changes_vs_w100"] = changes(predictions["w150"], predictions["w100"])
    diagnostic = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "fixed_weight_extension_on_original_round8_raw_orthogonal_direction",
        "input_sha256": {relative: digest for relative, digest in INPUTS.values()},
        "code_sha256": {path.relative_to(ROOT).as_posix(): sha(path) for path in
                        (Path(__file__), FROZEN_V8, ROOT / "src/fraud_public_v6.py", ROOT / "src/fraud_rank_v6.py")},
        "reference_checks": checks, "zone_rows": int(zones.sum()),
        "parameters": {"rate_t": 1., "clip_quantile_nonzone": .99, "residual_cap": cap,
                       "beta": beta, "weights": [1., 1.5], "original_measured_weight": .50},
        "original_raw_orthogonal_vector": {
            "reconstructed_from_original_curve_direction_AC_A_B": True,
            "exported_csv_rank_difference_approximation_used": False,
            "shape": list(orth.shape), "dtype": str(orth.dtype),
            "c_contiguous_float64_bytes_sha256": hashlib.sha256(np.ascontiguousarray(orth).tobytes()).hexdigest(),
            "dot_with_plateau_direction_nonzone_before_reranking": float(orth[nonzone] @ d[nonzone])},
        "candidates": statistics,
        "selection_note": "Only the scalar weight changes. Rank displacement is geometric sensitivity, not a forecast of candidate score.",
        "new_public_score": None, "new_cv_score": None, "train_labels_read": False,
        "automatic_submission_performed": False,
    }
    return sample, predictions, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnose-only", action="store_true", help="Save diagnostics without exporting CSV/ZIP")
    args = parser.parse_args()
    sample, predictions, diagnostic = rebuild()
    round_path = ROOT / "outputs/round9"
    diag_path = round_path / "diagnostics/weight_sensitivity.json"
    diag_path.parent.mkdir(parents=True, exist_ok=True)
    diag_path.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")
    if args.diagnose_only:
        print(json.dumps({"passed": True, "exported": False, "diagnostic": str(diag_path),
                          "reference_checks": diagnostic["reference_checks"],
                          "candidates": diagnostic["candidates"]}, indent=2, allow_nan=False))
        return
    out = round_path / "final"
    out.mkdir(parents=True, exist_ok=True)
    recipe = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "method": diagnostic["method"],
        "baseline_user_report": {
            "reported_date": "2026-11-28", "evidence": "User report in this conversation",
            "round8_rate_orth050": {"public_score": .95771, "weight": .50,
                "csv_sha256": "62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c",
                "rank": 49, "rank_is_snapshot": True,
                "rank_source": "Official public leaderboard snapshot outputs/round9/references/leaderboard_snapshot.json"},
            "round8_tail_plus": {"public_score": .95760,
                "csv_sha256": "9b907f3d5b7602ac6f3a20e52b409c00fd2e7c66c1b7d7db68a2f5d56382793b"},
            "round7_A165_B205": {"public_score": .95763, "rank_snapshot_approximate": 73}},
        "sources": [
            {"author": "goodpjw2008", "version": 50, "run_id": 373761556,
             "notebook": "https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556",
             "pin_dataset": "https://www.kaggle.com/datasets/goodpjw2008/s6e11-board-model-pinned-inputs",
             "dataset_id": 13470304, "dataset_version_id": 22774486},
            {"author": "daoviet", "version": 20, "run_id": 374878420,
             "notebook": "https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420"}],
        "input_sha256": diagnostic["input_sha256"], "code_sha256": diagnostic["code_sha256"],
        "U": "(average_rank-.5)/N", "Zr": "U(U(raw)-2*zone_mask)",
        "zones": [asdict(z) for z in ZONES], "zone_rows": diagnostic["zone_rows"],
        "reference_checks": diagnostic["reference_checks"],
        "parameters": diagnostic["parameters"],
        "formula": {"q": "logit(U(AC))", "qc": "clip(q,curve_x_min,curve_x_max)",
                    "prior": "expit(PCHIP(curve_x,curve_y)(qc)+.5*(q-qc))",
                    "rate_t100": "Zr(prior+direction_AG)",
                    "a": "logit(U(A165))", "b": "logit(U(B205))", "r": "logit(U(rate_t100))-a", "d": "b-a",
                    "cap": "quantile(abs(r[nonzone]),.99)", "rclip": "clip(r,-cap,cap)",
                    "beta": "dot(rclip[nonzone],d[nonzone])/dot(d[nonzone],d[nonzone])",
                    "orth": "rclip-beta*d", "prediction": "Zr(a+weight*orth)"},
        "original_raw_orthogonal_vector": diagnostic["original_raw_orthogonal_vector"],
        "selection_note": "Predeclared one-axis extension: w=1.0 and1.5 on the exact original raw orth direction after user measured w=.50 at.95771. No tail direction, zone changes, seed search or local test-label optimization.",
        "source_model_completeness": "Pinned numerical inputs reproduce the public AG move; the complete 244-score fitting model and uncertainty are unavailable. No Public score forecast is claimed.",
        "safe_export": "average_rank/(N+1), preserving complete ordering and ties at 15 decimals",
        "new_public_score": None, "new_cv_score": None, "random_seed": None, "deterministic": True,
        "external_predictions_used": True, "new_model_training": False, "train_labels_read": False,
        "automatic_submission_performed": False, "candidates": [],
    }
    for name, weight, filename in SPECS:
        entry = {"name": name, "weight": weight, **diagnostic["candidates"][name],
                 "validation": export_submission(sample.id, predictions[name], out / filename, rank_encode=True)}
        recipe["candidates"].append(entry)
        print(json.dumps({"candidate": name, "weight": weight, "rows": len(sample),
                          "zip": entry["validation"]["zip"], "csv_sha256": entry["validation"]["csv_sha256"]}), flush=True)
    (out / "recipe.json").write_text(json.dumps(recipe, indent=2, allow_nan=False) + "\n")
    (out / "validation.json").write_text(json.dumps({"passed": True,
        "reference_checks": recipe["reference_checks"],
        "candidates": {entry["name"]: entry["validation"] for entry in recipe["candidates"]},
        "new_public_score": None, "new_cv_score": None}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
