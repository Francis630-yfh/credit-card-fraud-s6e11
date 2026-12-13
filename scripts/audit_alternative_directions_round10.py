"""Inspect two pinned public directions without fitting labels or exporting CSVs."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), "/tmp/fraud-competition-deps"]

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.special import expit, logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions
from fraud_rank_v6 import ZONES
from build_round8 import INPUTS, changes

PINS = {
    "ad": ("outputs/round10/public_inputs/board_pins/board_direction_ad.npy", "c7f71c957dfab59bb0f71f52924af641aff08be82a49d3c3a7e80f78f320b20f"),
    "ae": ("outputs/round10/public_inputs/board_pins/board_direction_ae.npy", "ccc3e848de774a5555258566e2024539d397f58b65e64643f1ffee807841cb9c"),
    "w100": ("outputs/round9/final/submission_round9_rate_w100.csv", "639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(values):
    return (rankdata(values, method="average") - .5) / len(values)


def lr(values):
    return logit(u(values))


def main():
    all_inputs = {**INPUTS, **PINS}
    for name, (relative, expected) in all_inputs.items():
        if sha(ROOT / relative) != expected:
            raise ValueError(f"Input SHA changed: {name}")
    sample = pd.read_csv(ROOT / INPUTS["sample"][0])
    test = pd.read_csv(ROOT / INPUTS["test"][0])
    if len(sample) != 299984 or not sample.id.is_unique or not np.array_equal(sample.id, test.id):
        raise ValueError("Official row IDs differ")
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published)) for z in ZONES])
    nonzone = ~zones
    if int(zones.sum()) != 16730:
        raise ValueError("Zone count differs")

    def zr(raw):
        return u(u(raw) - 2 * zones)

    pred = {name: align_csv_predictions(ROOT / all_inputs[name][0], sample.id) for name in ("ag", "ac", "a", "b", "w100")}
    direction = {name: np.load(ROOT / all_inputs[name][0], allow_pickle=False).astype(np.float64) for name in ("ad", "ae", "direction")}
    for name, value in direction.items():
        if value.shape != (len(sample),) or not np.isfinite(value).all() or np.abs(value[zones]).max() >= 1e-6:
            raise ValueError(f"Invalid direction: {name}")
    ad = zr(u(pred["ac"]) + .008 * direction["ad"])
    ae = zr(u(ad) + .03 * direction["ae"])

    curve = np.load(ROOT / INPUTS["curve"][0], allow_pickle=False)
    q = lr(pred["ac"])
    qc = np.clip(q, curve[0, 0], curve[0, -1])
    prior = expit(PchipInterpolator(curve[0], curve[1])(qc) + .5 * (q - qc))
    if not np.array_equal(rankdata(zr(prior + .5 * direction["direction"])), rankdata(pred["ag"])):
        raise ValueError("AG exact reconstruction differs")
    raw_rate_residual = lr(zr(prior + direction["direction"])) - lr(pred["a"])
    cap = float(np.quantile(np.abs(raw_rate_residual[nonzone]), .99))
    rate_clip = np.clip(raw_rate_residual, -cap, cap)
    plateau = lr(pred["b"]) - lr(pred["a"])
    beta = float(rate_clip[nonzone] @ plateau[nonzone] / (plateau[nonzone] @ plateau[nonzone]))
    orth = rate_clip - beta * plateau
    if not np.array_equal(rankdata(zr(lr(pred["a"]) + orth)), rankdata(pred["w100"])):
        raise ValueError("Measured w100 exact reconstruction differs")

    # All comparisons and projections use logit ranks. The source AD/AE pins
    # themselves are rank-space moves; directly adding them to logit scores
    # would mix scales and exaggerate the new-axis interpretation.
    old_basis = np.column_stack((plateau[nonzone], orth[nonzone]))
    old_full = np.column_stack((plateau, orth))
    directions = {
        "step_ad_from_ac": lr(ad) - lr(pred["ac"]),
        "step_ae_from_ad": lr(ae) - lr(ad),
    }
    old_orth_rms = float(np.sqrt(np.mean(orth[nonzone] ** 2)))
    candidate_details = {}
    residuals = {}
    for name, value in directions.items():
        cutoff = float(np.quantile(np.abs(value[nonzone]), .99))
        value_clipped = np.clip(value, -cutoff, cutoff)
        value_clipped[zones] = 0.
        coefficients = np.linalg.lstsq(old_basis, value_clipped[nonzone], rcond=None)[0]
        residual = value_clipped - old_full @ coefficients
        residual[zones] = 0.
        rms = float(np.sqrt(np.mean(residual[nonzone] ** 2)))
        input_norm = float(np.linalg.norm(value_clipped[nonzone]))
        residual_norm = float(np.linalg.norm(residual[nonzone]))
        normalized = residual * old_orth_rms / rms
        # One fixed geometry probe per axis; displacement is not a score estimate.
        probe = zr(lr(pred["w100"]) + .15 * normalized)
        candidate_details[name] = {
            "public_source_scores": {"step_ac": .95570, "step_ad": .95582, "step_ae": .95597},
            "source_measured_gain_does_not_transfer_to_current_baseline": True,
            "space": "logit average ranks", "clip_quantile": .99,
            "native_clip_cap": cutoff, "native_clipped_rms_nonzone": float(np.sqrt(np.mean(value_clipped[nonzone] ** 2))),
            "projection_basis": ["Round7 B minus A", "Round8 original raw orth"],
            "projection_coefficients": coefficients.tolist(),
            "residual_rms_nonzone": rms,
            "residual_norm_fraction": residual_norm / input_norm,
            "residual_energy_fraction": (residual_norm / input_norm) ** 2,
            "dot_with_old_basis_nonzone": (old_basis.T @ residual[nonzone]).tolist(),
            "native_cosine_plateau": float(value_clipped[nonzone] @ plateau[nonzone] / (input_norm * np.linalg.norm(plateau[nonzone]))),
            "native_cosine_orth": float(value_clipped[nonzone] @ orth[nonzone] / (input_norm * np.linalg.norm(orth[nonzone]))),
            "fixed_geometric_probe": {"formula": "Zr(L(w100)+0.15*residual*RMS(original_orth)/RMS(residual))",
                "mean_abs_added_logit_score_nonzone": float(np.mean(np.abs(.15 * normalized[nonzone]))),
                "rank_displacement_vs_w100": changes(probe, pred["w100"]),
                "new_public_score": None, "new_cv_score": None},
        }
        residuals[name] = residual
    ad_res, ae_res = residuals.values()
    cosine = float(ad_res[nonzone] @ ae_res[nonzone] / (np.linalg.norm(ad_res[nonzone]) * np.linalg.norm(ae_res[nonzone])))
    output = {
        "passed": True, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "baseline_user_report": {"round9_w100_public": .95777, "evidence": "User message 2026-11-30"},
        "input_sha256": {relative: expected for relative, expected in all_inputs.values()},
        "script_sha256": sha(Path(__file__)), "zones": int(zones.sum()),
        "source": {"notebook": "https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556",
            "version": 50, "run_id": 373761556,
            "dataset": "https://www.kaggle.com/datasets/goodpjw2008/s6e11-board-model-pinned-inputs",
            "dataset_version_id": 22774486,
            "source_formula": {"AD": "Zr(U(AC)+.008*direction_AD)", "AE": "Zr(U(AD)+.03*direction_AE)"}},
        "original_orth_rms_nonzone": old_orth_rms,
        "original_direction_references_exact": {"AG": True, "w100": True},
        "residual_ad_ae_cosine_nonzone": cosine,
        "directions": candidate_details,
        "recommendation": "AD and AE retain substantial geometry outside the old two-axis span, while their own residuals are strongly correlated. They have no OOF/test-score validation at w100. Use at most one normalized orthogonal AE/AD probe as an optional alternative after comparing newly released public sources; do not add native U-space pins directly to L(w100).",
        "train_labels_read": False, "test_labels_available": False,
        "full_244_file_board_model_reconstructed": False,
        "new_public_score": None, "new_cv_score": None,
        "csv_exported": False, "automatic_submission_performed": False,
    }
    out = ROOT / "outputs/round10/diagnostics/alternative_directions_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"audit": str(out), "residual_ad_ae_cosine": cosine,
        "directions": {name: {key: entry[key] for key in ("residual_energy_fraction", "native_cosine_orth", "fixed_geometric_probe")} for name, entry in candidate_details.items()}}, indent=2))


if __name__ == "__main__":
    main()
