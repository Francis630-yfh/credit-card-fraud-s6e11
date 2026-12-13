"""Deterministic Round 10 geometry diagnostics, without labels or CSV export.

None of the reported rank sensitivities or Public-only curvature descriptions
establish candidate quality. This script reads the frozen Round 8/9 pins and
reconstructs the exact original raw orthogonal direction before any extension.
"""
from __future__ import annotations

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

from build_round9 import INPUTS, FROZEN_V8_SHA256
from build_round8 import sha, u, changes
from fraud_public_v6 import align_csv_predictions
from fraud_rank_v6 import ZONES


def dot_summary(x, y, mask):
    xx, yy = x[mask], y[mask]
    denominator = float(np.linalg.norm(xx) * np.linalg.norm(yy))
    return {
        "cosine": float(xx @ yy / denominator) if denominator else None,
        "pearson": float(np.corrcoef(xx, yy)[0, 1]),
        "dot": float(xx @ yy),
    }


def main():
    if sha(ROOT / "scripts/build_round8.py") != FROZEN_V8_SHA256:
        raise ValueError("Frozen Round 8 changed")
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    sample, test = pd.read_csv(paths["sample"]), pd.read_csv(paths["test"])
    if len(sample) != 299984 or not np.array_equal(sample.id, test.id):
        raise ValueError("Official ID order differs")
    ag, ac, ap, bp, measured050 = [align_csv_predictions(paths[key], sample.id)
                                  for key in ("ag", "ac", "a", "b", "round8_w050")]
    curve = np.load(paths["curve"], allow_pickle=False)
    direction = np.load(paths["direction"], allow_pickle=False).astype(np.float64)
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([
        z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published))
        for z in ZONES])
    nz = ~zones
    if int(zones.sum()) != 16730:
        raise ValueError("Zone count differs")

    def zr(raw):
        result = u(raw)
        result[zones] -= 2.
        return u(result)

    checks = {}

    def check(name, rebuilt, observed):
        mismatch = int(np.count_nonzero(rankdata(rebuilt) != rankdata(observed)))
        if mismatch:
            raise ValueError(f"Reference differs: {name}, {mismatch}")
        checks[name] = {"rank_mismatch_rows": mismatch}

    q = logit(u(ac))
    qc = np.clip(q, curve[0, 0], curve[0, -1])
    prior = expit(PchipInterpolator(curve[0], curve[1])(qc) + .5 * (q - qc))
    check("AG_t050", zr(prior + .5 * direction), ag)
    left, right = logit(u(ag)), logit(u(ac))
    gap = left - right
    continuation_cap = float(np.quantile(np.abs(gap[nz]), .99))
    clipped_gap = np.clip(gap, -continuation_cap, continuation_cap)
    check("A165", zr(left + 1.65 * clipped_gap), ap)
    check("B205", zr(left + 2.05 * clipped_gap), bp)
    a, b = logit(u(ap)), logit(u(bp))
    d = b - a
    residual = logit(u(zr(prior + direction))) - a

    def orth_at_clip(quantile):
        cap = float(np.quantile(np.abs(residual[nz]), quantile))
        rclip = np.clip(residual, -cap, cap)
        beta = float(rclip[nz] @ d[nz] / (d[nz] @ d[nz]))
        return rclip - beta * d, cap, beta

    orth, cap, beta = orth_at_clip(.99)
    check("measured_w050", zr(a + .5 * orth), measured050)
    w100 = zr(a + orth)
    w100_path = ROOT / "outputs/round9/final/submission_round9_rate_w100.csv"
    check("measured_w100", w100, align_csv_predictions(w100_path, sample.id))

    # Measured failed tail trial: relative to its unmeasured alpha=1.85 center.
    # Separate that actual direction before removing the two already-used axes.
    x = np.clip((u(ap) - .80) / .20, 0, 1)
    smooth = x * x * (3 - 2 * x)
    center = zr(left + 1.85 * clipped_gap)
    tail_plus = zr(left + (1.85 + .30 * smooth) * clipped_gap)
    tail_path = ROOT / "outputs/round8/final/submission_round8_tail_plus.csv"
    check("measured_tail_plus", tail_plus, align_csv_predictions(tail_path, sample.id))
    tail_axis = logit(u(tail_plus)) - logit(u(center))
    basis = np.column_stack([d, orth])
    coefficients = np.linalg.lstsq(basis[nz], tail_axis[nz], rcond=None)[0]
    tail_perp = tail_axis - basis @ coefficients
    orth995, cap995, beta995 = orth_at_clip(.995)

    raw = {
        "rate_w150": a + 1.5 * orth,
        "rate_w200": a + 2.0 * orth,
        "rate_w250": a + 2.5 * orth,
        "rate_clip995_w150": a + 1.5 * orth995,
        "rate_clip995_w200": a + 2.0 * orth995,
        "rate_w100_minus_tail_perp100": a + orth - tail_perp,
        "rate_w100_minus_tail_perp200": a + orth - 2 * tail_perp,
    }
    out = ROOT / "outputs/round10/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    array_paths = {}
    statistics = {}
    for name, value in raw.items():
        prediction = zr(value)
        if not np.isfinite(prediction).all() or not prediction[zones].max() < prediction[nz].min():
            raise ValueError(f"Invalid ranking {name}")
        path = out / f"{name}.npy"
        np.save(path, prediction, allow_pickle=False)
        array_paths[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
        statistics[name] = {
            "rank_changes_vs_measured_w100": changes(prediction, w100),
            "raw_shift_vs_measured_w100": {
                "rms_nonzone": float(np.sqrt(np.mean((value[nz] - (a + orth)[nz]) ** 2))),
                "p99_abs_nonzone": float(np.quantile(np.abs(value[nz] - (a + orth)[nz]), .99)),
            },
            "new_public_score": None, "new_cv_score": None,
        }
    np.save(out / "raw_a.npy", a, allow_pickle=False)
    np.save(out / "raw_orth.npy", orth, allow_pickle=False)
    np.save(out / "raw_tail_perp.npy", tail_perp, allow_pickle=False)
    np.save(out / "raw_orth_clip995.npy", orth995, allow_pickle=False)
    # The three rounded observations support only descriptive finite differences.
    weights = np.array([0., .5, 1.])
    scores = np.array([.95763, .95771, .95777])
    first_diffs = np.diff(scores)
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "deterministic_geometry_only_no_quality_selection",
        "reference_checks": checks,
        "input_sha256": {relative: digest for relative, digest in INPUTS.values()},
        "code_sha256": sha(Path(__file__)),
        "zone_rows": int(zones.sum()),
        "raw_orth_parameters": {"clip_quantile": .99, "cap": cap, "beta": beta},
        "raw_clip995_parameters": {"clip_quantile": .995, "cap": cap995, "beta": beta995},
        "tail_perpendicular": {
            "defined_relative_to": "unmeasured alpha=1.85 center, not A165",
            "failed_tail_plus_public": .95760,
            "tail_center_public": None,
            "projection_basis": ["B205 minus A165 in logit rank space", "original raw orth"],
            "projection_coefficients": coefficients.tolist(),
            "rms_nonzone": float(np.sqrt(np.mean(tail_perp[nz] ** 2))),
            "rms_ratio_to_original_orth": float(np.linalg.norm(tail_perp[nz]) / np.linalg.norm(orth[nz])),
            "relation_to_global_alpha_axis": dot_summary(tail_perp, d, nz),
            "relation_to_original_orth_axis": dot_summary(tail_perp, orth, nz),
            "quality_caution": "The tail center was not measured. Failure relative to A/B does not establish an inverted tail axis improves AUC.",
        },
        "clip995_relation_to_original": dot_summary(orth995, orth, nz),
        "observed_public_descriptive_only": {
            "weights": weights.tolist(), "rounded_public": scores.tolist(),
            "increments_per_half_step": first_diffs.tolist(),
            "second_difference_per_half_step": float(np.diff(scores, n=2)[0]),
            "score_rounding_resolution": .00001,
            "forecast_fitted": False,
            "caution": "Three Public observations are not an independent validation set and do not justify a .958 forecast or an optimum claim.",
        },
        "candidate_arrays": array_paths, "candidates": statistics,
        "train_labels_read": False, "automatic_submission_performed": False,
        "csv_exported": False, "new_public_score": None, "new_cv_score": None,
        "selection_note": "Geometry only. No candidate selected as best and no rank displacement interpreted as predictive performance.",
    }
    output = out / "direction_geometry.json"
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "diagnostic": str(output),
        "tail_perpendicular": result["tail_perpendicular"],
        "candidates": {name: {"mean_absolute_places": info["rank_changes_vs_measured_w100"]["mean_absolute_places"],
                             "top_1pct": info["rank_changes_vs_measured_w100"]["tails"]["top_01pct"]}
                       for name, info in statistics.items()}}, indent=2))


if __name__ == "__main__":
    main()
