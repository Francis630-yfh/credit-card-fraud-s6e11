"""Three fixed non-platform rank probes; no training labels or CSV exports.

All diagnostics measure geometry, not AUC. Monya's .95792 output shares the
areeb82/34-model ancestors of the current frontier. Its rank-only CSV cannot
be inverted into an independently identified LM-probability vector.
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
from scipy.special import logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions

INPUTS = {
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
    "reference98": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "own_s032": ("outputs/round10/final/submission_round10_middle_s032.csv", "7e8dd5675c0e398bc7b4d1a05cd5626051b9e11dac6744493cb644be512fd985"),
    "own_s064": ("outputs/round10/final/submission_round10_middle_s064.csv", "47ea0c1ef6529ae392e9232d108617e13f6b29d8ebc6bc1326544cc18a572acf"),
    "monya12": ("outputs/round10/public_inputs/monya1_v12/submission.csv", "543afaa70222b5ada69c6976437e7cf1c544a078f4f5d41d883d7d8b8cd0026e"),
    "own_rate_w050": ("outputs/round8/final/submission_round8_rate_orth050.csv", "62756d5a8387e228c986e11aa3b7566cb92171baab2251999d9f115cf8c2104c"),
    "own_rate_w100": ("outputs/round9/final/submission_round9_rate_w100.csv", "639531e0696e3b79e4a78ad71d7a0b6e4378a15dd7d04fc3841307de62f1c1f4"),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(score):
    return (rankdata(score, method="average") - .5) / len(score)


def geometry(prediction, baseline):
    rnew, rold = rankdata(prediction), rankdata(baseline)
    delta = rnew - rold
    info = {"changed_rows": int(np.count_nonzero(delta)),
            "mean_absolute_places": float(np.abs(delta).mean()),
            "p99_absolute_places": float(np.quantile(np.abs(delta), .99)),
            "max_absolute_places": float(np.abs(delta).max()),
            "spearman": float(np.corrcoef(rnew, rold)[0, 1]), "tails": {}}
    for fraction in (.01, .05, .20):
        old = rold > len(rold)*(1-fraction)
        new = rnew > len(rnew)*(1-fraction)
        info["tails"][f"top_{int(fraction*100):02d}pct"] = {
            "mean_absolute_places": float(np.abs(delta[old]).mean()),
            "entered_rows": int(np.count_nonzero(new & ~old)),
            "exited_rows": int(np.count_nonzero(old & ~new)),
        }
    return info


def relation(x, y):
    return {"cosine": float(x @ y / (np.linalg.norm(x)*np.linalg.norm(y))),
            "pearson": float(np.corrcoef(x, y)[0, 1])}


def main():
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    hashes = {}
    for key, (relative, expected) in INPUTS.items():
        actual = sha(paths[key])
        if expected is not None and actual != expected:
            raise ValueError(f"Pinned input differs: {key}")
        hashes[relative] = actual
    sample = pd.read_csv(paths["sample"])
    if len(sample) != 299984 or not sample.id.is_unique:
        raise ValueError("Official sample differs")
    scores = {key: align_csv_predictions(path, sample.id) for key, path in paths.items() if key != "sample"}
    reference, baseline = scores["reference98"], scores["own_s032"]
    frozen = reference <= .105
    active = ~frozen
    if frozen.sum() != 31498:
        raise ValueError("Frozen count differs")
    baseline_l = logit(u(baseline[active]))
    # Use the actually submitted s032/s064 difference as the measured plateau
    # tangent in active rank-logit space, not an unverified calibration proxy.
    platform = logit(u(scores["own_s064"][active])) - baseline_l
    denominator = platform @ platform
    if denominator <= 0:
        raise ValueError("Submitted platform directions are identical")
    monya_residual = logit(u(scores["monya12"][active])) - baseline_l
    old_step = logit(u(scores["own_rate_w100"][active])) - logit(u(scores["own_rate_w050"][active]))
    caps = {"monya_residual": float(np.quantile(np.abs(monya_residual), .985)),
            "old_rate_step": float(np.quantile(np.abs(old_step), .985))}
    monya_clipped = np.clip(monya_residual, -caps["monya_residual"], caps["monya_residual"])
    old_clipped = np.clip(old_step, -caps["old_rate_step"], caps["old_rate_step"])
    q = reference[active]
    middle = np.interp(q, [.105,.30,.78,.96,1.], [0.,.4,1.,.3,0.])
    tail = np.interp(q, [.105,.65,.80,.96,.995,1.], [0.,0.,.5,1.,.35,0.])
    axes = {
        "monya_middle_005": (middle*monya_clipped, .05),
        "monya_tail_005": (tail*monya_clipped, .05),
        "old_rate_step_050": (old_clipped, .50),
    }
    output = ROOT / "outputs/round11/diagnostics"
    output.mkdir(parents=True, exist_ok=True)
    stats, residuals = {}, {}
    for name, (preprojection, weight) in axes.items():
        beta = float(preprojection @ platform / denominator)
        residual = preprojection - beta * platform
        residuals[name] = residual
        raw = baseline_l + weight*residual
        prediction = baseline.copy()
        prediction[active] = (rankdata(raw)-.5+int(frozen.sum()))/len(sample)
        if not np.array_equal(prediction[frozen], baseline[frozen]):
            raise ValueError("Frozen values differ")
        if not prediction[frozen].max() < prediction[active].min():
            raise ValueError("Frozen prefix crosses active region")
        if np.any(rankdata(prediction)[frozen] != rankdata(baseline)[frozen]):
            raise ValueError("Frozen ordering differs")
        np.save(output/f"{name}.npy", prediction, allow_pickle=False)
        np.save(output/f"{name}_raw_active_residual.npy", residual, allow_pickle=False)
        stats[name] = {
            "fixed_weight": weight, "projected_platform_beta": beta,
            "raw_nonplatform_dot": float(residual @ platform),
            "raw_residual_rms": float(np.sqrt(np.mean(residual**2))),
            "projection_retained_norm_fraction": float(np.linalg.norm(residual)/np.linalg.norm(preprojection)),
            "rank_changes_vs_user_scored_s032": geometry(prediction, baseline),
            "frozen_values_exact": True, "frozen_rank_mismatch_rows": 0,
            "new_public_score": None, "new_cv_score": None,
            "array_path": (output/f"{name}.npy").relative_to(ROOT).as_posix(),
            "array_sha256": sha(output/f"{name}.npy"),
        }
    correlations = {f"{name1}__{name2}": relation(value1, value2)
        for i,(name1,value1) in enumerate(residuals.items())
        for name2,value2 in list(residuals.items())[i+1:]}
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "three_fixed_rank_residual_axes_orthogonal_to_measured_plateau",
        "input_sha256": hashes, "code_sha256": sha(Path(__file__)),
        "measured_own_baseline": {"name": "Round10 s032", "public_score": .95799},
        "measured_own_platform_s064_public": .95799,
        "parameters": {"frozen_reference_threshold": .105, "frozen_rows": int(frozen.sum()),
                       "residual_clip_quantile": .985, "caps": caps,
                       "weights": {name: value[1] for name,value in axes.items()}},
        "axis_pair_geometry": correlations, "candidates": stats,
        "signal_provenance": {
            "monya12": "Public .95792 ranking: rank(.92*zone-fixed areeb82 rank+.08*LM34 probability), followed by zone enforcement. Contains shared upstream predictions; not a purely independent LM signal.",
            "old94_source": "areeb old94 uses the same areeb82/LM34 pair with 20% LM probability. Thus monya12 overlaps both areeb34 references.",
            "lm_probability_inversion_possible": False,
            "inversion_note": "Final rank transforms discard the pre-ranking mixture values. These numerical CSVs alone do not identify the original LM34 probabilities.",
            "old_rate": "Difference between own measured rate w=.50 and w=1.00 in active logit ranks. This isolates the earlier successful correction step instead of blending toward the entire weaker old prediction.",
            "platform": "Submitted s064 minus submitted s032 in active logit ranks. Both display .95799; equality is rounded Public feedback, not evidence of exact equal AUC.",
        },
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read": False, "new_model_training": False,
        "csv_exported": False, "automatic_submission": False,
        "interpretation": "All diagnostics are geometric. Removing a common tangent changes score directions, not statistical independence; no selected residual is claimed to improve AUC or reach .958.",
    }
    path = output/"fusion_geometry.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
