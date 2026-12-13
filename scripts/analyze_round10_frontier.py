"""Reproduce and diagnose fixed extensions of areebbb's public middle shrink.

The public author reported .95799 for the .16 correction. This script verifies
the downloaded .16 winner's full ordering, but has no labels or matched OOF for
the complete source and makes no performance claim for new coefficients.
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
    "reference98": ("outputs/round10/public_inputs/areebbb_v34/n32_exact.csv", "0882ebef4117e53c5cb8baff41d939ff7dd1a590dbde9efa740f2d7b278551d7"),
    "old94": ("outputs/round10/public_inputs/areebbb_v34/n30_lm20.csv", "a932bed25f58a7f39c769f57a922ee56e3bdee30d4bf190bae7528ea46492cbd"),
    "winner99": ("outputs/round10/public_inputs/areebbb_v34/submission.csv", "f161437d63aec7acbcbd87556bc8d6018cbb99456530b64b84fdd0411cf974ff"),
    "sample": ("data/sample_submission.csv", "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"),
}
SPECS = (("frontier_s016", .16), ("frontier_s032", .32),
         ("frontier_s048", .48), ("frontier_s064", .64))
SOURCE = {
    "author": "areebbb", "version": 34, "run_id": 375927806,
    "notebook": "https://www.kaggle.com/code/areebbb/s6e11-the-small-rank-shift-that-hit-0-95799?scriptVersionId=375927806",
    "source_reported_scored_coefficient": .16,
    "source_reported_public_score": .95799,
    "source_reported_v34_followup_coefficient": .32,
    "source_v34_followup_public_score": None,
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unit_rank(score):
    return (rankdata(score, method="average") - .5) / len(score)


def rank_geometry(prediction, baseline):
    new, old = rankdata(prediction), rankdata(baseline)
    delta = new - old
    result = {
        "changed_rows": int(np.count_nonzero(delta)),
        "mean_absolute_places": float(np.mean(np.abs(delta))),
        "median_absolute_places": float(np.median(np.abs(delta))),
        "p99_absolute_places": float(np.quantile(np.abs(delta), .99)),
        "max_absolute_places": float(np.max(np.abs(delta))),
        "spearman": float(np.corrcoef(new, old)[0, 1]),
        "tails": {},
    }
    for fraction in (.01, .05, .20):
        mask, new_mask = old > len(old) * (1 - fraction), new > len(new) * (1-fraction)
        result["tails"][f"top_{int(fraction*100):02d}pct"] = {
            "baseline_rows": int(mask.sum()),
            "mean_absolute_places": float(np.abs(delta[mask]).mean()),
            "entered_rows": int(np.count_nonzero(new_mask & ~mask)),
            "exited_rows": int(np.count_nonzero(mask & ~new_mask)),
        }
    return result


def rebuild():
    paths = {key: ROOT / relative for key, (relative, _) in INPUTS.items()}
    for key, (_, expected) in INPUTS.items():
        if sha(paths[key]) != expected:
            raise ValueError(f"Pinned input differs: {key}")
    sample = pd.read_csv(paths["sample"])
    if len(sample) != 299984 or not sample.id.is_unique:
        raise ValueError("Official sample shape or unique IDs differ")
    anchor, old94, winner = [align_csv_predictions(paths[key], sample.id)
                             for key in ("reference98", "old94", "winner99")]
    frozen = anchor <= .105
    active = ~frozen
    count_frozen = int(frozen.sum())
    if not count_frozen > 28548 or active.sum() == 0:
        raise ValueError("Frozen/active partition differs")
    active_logit = logit(unit_rank(anchor[active]))
    gap = active_logit - logit(unit_rank(old94[active]))
    cap = float(np.quantile(np.abs(gap), .985))
    clipped = np.clip(gap, -cap, cap)
    middle = np.interp(anchor[active], [.105, .30, .78, .96, 1.], [0., .4, 1., .3, 0.])
    correction = middle * clipped
    predictions, statistics = {}, {}
    for name, coefficient in SPECS:
        raw = active_logit - coefficient * correction
        prediction = anchor.copy()
        prediction[active] = (rankdata(raw, method="average") - .5 + count_frozen) / len(sample)
        if not np.array_equal(prediction[frozen], anchor[frozen]):
            raise ValueError("Frozen values changed")
        if not prediction[frozen].max() < prediction[active].min():
            raise ValueError("Frozen prefix no longer below active rows")
        if not np.isfinite(prediction).all() or not np.all((prediction >= 0) & (prediction <= 1)):
            raise ValueError("Prediction contains invalid values")
        if np.any(rankdata(prediction)[frozen] != rankdata(anchor)[frozen]):
            raise ValueError("Frozen rank changed")
        predictions[name] = prediction
        statistics[name] = {
            "coefficient": coefficient,
            "rank_changes_vs_source_scored_winner": rank_geometry(prediction, winner),
            "frozen_values_exact": True, "frozen_rank_changes": 0,
            "new_public_score": None, "new_cv_score": None,
        }
    rebuilt_winner = predictions["frontier_s016"]
    mismatch = int(np.count_nonzero(rankdata(rebuilt_winner) != rankdata(winner)))
    if mismatch:
        raise ValueError(f"Source .16 winner rank differs: {mismatch}")
    diagnostic = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "fixed_middle_disagreement_shrink_extension_of_credited_public_frontier",
        "source": SOURCE,
        "input_sha256": {relative: digest for relative, digest in INPUTS.values()},
        "code_sha256": sha(Path(__file__)),
        "reference_checks": {"source_scored_s016_winner": {
            "rank_mismatch_rows": mismatch,
            "ranking_and_ties_exact": True,
            "max_abs_float_difference": float(np.max(np.abs(rebuilt_winner-winner))),
        }},
        "parameters": {
            "frozen_reference_threshold": .105,
            "frozen_rows": count_frozen, "active_rows": int(active.sum()),
            "gap_clip_quantile": .985, "gap_clip_cap": cap,
            "middle_knots": [.105, .30, .78, .96, 1.],
            "middle_values": [0., .4, 1., .3, 0.],
            "coefficients": [coefficient for _, coefficient in SPECS],
        },
        "formula": {
            "U": "(average_rank-.5)/length",
            "frozen": "reference98<=.105",
            "active_logit": "logit(U(reference98[active]))",
            "gap": "active_logit-logit(U(old94[active]))",
            "clipped": "clip(gap,-quantile(abs(gap),.985),quantile(abs(gap),.985))",
            "middle": "interp(reference98[active],middle_knots,middle_values)",
            "raw_active_score": "active_logit-coefficient*middle*clipped",
            "prediction_frozen": "reference98[frozen]",
            "prediction_active": "(average_rank(raw_active_score)-.5+nfrozen)/ntotal",
        },
        "candidates": statistics,
        "new_public_score": None, "new_cv_score": None,
        "train_labels_read": False, "new_model_training": False,
        "external_predictions_used": True, "automatic_submission_performed": False,
        "csv_exported": False,
        "selection_note": "Coefficients are fixed geometric probes. The .16 ordering exactly reproduces the publicly scored source; higher coefficients are unscored and their rank movement does not establish improved AUC.",
    }
    return sample, predictions, diagnostic


def main():
    _, predictions, diagnostic = rebuild()
    out = ROOT / "outputs/round10/diagnostics"
    out.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, prediction in predictions.items():
        path = out / f"{name}.npy"
        np.save(path, prediction, allow_pickle=False)
        arrays[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": sha(path)}
    diagnostic["candidate_arrays"] = arrays
    path = out / "frontier_geometry.json"
    path.write_text(json.dumps(diagnostic, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "diagnostic": str(path),
        "reference_checks": diagnostic["reference_checks"], "parameters": diagnostic["parameters"],
        "candidates": diagnostic["candidates"]}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
