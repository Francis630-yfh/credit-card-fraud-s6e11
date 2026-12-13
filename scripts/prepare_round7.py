"""Prepare one deterministic, attributed Round 7 prediction blend; never submit.

Examples:
  python scripts/prepare_round7.py --base baseline.csv --alternative other.csv \
      --weight 0.12 --space logit_rank --output outputs/round7/candidate.csv

The alternative weight is used exactly as supplied. Seeds do not affect this
fixed transformation; leaderboard feedback must be recorded separately.
"""
from __future__ import annotations

import argparse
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

from fraud_public_v6 import align_csv_predictions, export_submission, weighted_blend


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--alternative", type=Path, required=True)
    parser.add_argument("--weight", type=float, required=True,
                        help="Alternative weight; base weight is 1-weight. May extrapolate.")
    parser.add_argument("--space", choices=("rank", "logit_rank", "probability"), default="logit_rank")
    parser.add_argument("--rank-convention", choices=("midpoint", "n_plus_one"), default="midpoint",
                        help="midpoint=(average_rank-.5)/N; n_plus_one=average_rank/(N+1)")
    parser.add_argument("--residual-clip-quantile", type=float, default=None,
                        help="Optional quantile of absolute transformed alt-base residual; logit_rank only")
    parser.add_argument("--sample", type=Path, default=ROOT / "data/sample_submission.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/round7/submission_round7.csv")
    parser.add_argument("--base-source", default=None, help="Optional source URL or provenance description")
    parser.add_argument("--alternative-source", default=None, help="Optional source URL or provenance description")
    parser.add_argument("--note", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not np.isfinite(args.weight):
        raise ValueError("Weight must be finite")
    if args.residual_clip_quantile is not None:
        if args.space != "logit_rank" or not (0 < args.residual_clip_quantile <= 1):
            raise ValueError("Residual clipping requires logit_rank and a quantile in (0,1]")
    base_path, alternative_path, sample_path = [
        path.resolve(strict=True) for path in (args.base, args.alternative, args.sample)]
    output = args.output.resolve()
    if output.suffix.lower() != ".csv":
        raise ValueError("Output must have a .csv suffix")
    if output.is_relative_to(ROOT / "outputs/round6"):
        raise ValueError("Round 6 artifacts are immutable; choose a Round 7 output path")
    if output in (base_path, alternative_path, sample_path):
        raise ValueError("Output must differ from every input")
    artifacts = [output.with_suffix(suffix) for suffix in
                 (".csv", ".zip", ".sha256", ".validation.json", ".recipe.json")]
    if not args.overwrite and any(path.exists() for path in artifacts):
        raise FileExistsError("A candidate artifact already exists; choose another name or --overwrite")

    sample = pd.read_csv(sample_path)
    if sample.columns.tolist() != ["id", "is_fraud"]:
        raise ValueError("Expected sample columns: id,is_fraud")
    base = align_csv_predictions(base_path, sample.id)
    alternative = align_csv_predictions(alternative_path, sample.id)
    limit = None
    if args.space == "probability":
        scores = weighted_blend([base, alternative], [1 - args.weight, args.weight], space="probability")
    else:
        def transform(values):
            ranks = rankdata(values, method="average")
            unit = ((ranks - .5) / len(values) if args.rank_convention == "midpoint"
                    else ranks / (len(values) + 1))
            return logit(unit) if args.space == "logit_rank" else unit

        left, right = transform(base), transform(alternative)
        if args.residual_clip_quantile is None:
            scores = (1 - args.weight) * left + args.weight * right
        else:
            residual = right - left
            limit = float(np.quantile(np.abs(residual), args.residual_clip_quantile))
            scores = left + args.weight * np.clip(residual, -limit, limit)
    base_ranks = rankdata(base, method="average")
    candidate_ranks = rankdata(scores, method="average")
    changes = candidate_ranks - base_ranks
    validation = export_submission(sample.id, scores, output)
    recipe = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "deterministic_fixed_weight_public_prediction_blend",
        "space": args.space,
        "rank_convention": args.rank_convention if args.space != "probability" else None,
        "weights": {"base": 1 - args.weight, "alternative": args.weight},
        "formula": ("transform(base)*(1-weight) + transform(alternative)*weight"
                    if limit is None else "transform(base)+weight*clip(transform(alternative)-transform(base),-limit,limit)"),
        "transform_note": "rank uses declared convention; logit_rank=logit(rank); probability=unchanged",
        "residual_clip_quantile": args.residual_clip_quantile,
        "residual_clip_absolute_limit": limit,
        "inputs": {
            "base": {"path": str(base_path), "sha256": sha256(base_path), "source": args.base_source},
            "alternative": {"path": str(alternative_path), "sha256": sha256(alternative_path),
                            "source": args.alternative_source},
            "sample": {"path": str(sample_path), "sha256": sha256(sample_path)},
        },
        "code_sha256": {
            "scripts/prepare_round7.py": sha256(Path(__file__)),
            "src/fraud_public_v6.py": sha256(ROOT / "src/fraud_public_v6.py"),
        },
        "rows": len(sample),
        "rank_changed_rows_vs_base": int(np.count_nonzero(changes)),
        "max_absolute_rank_change_vs_base": float(np.max(np.abs(changes))),
        "mean_absolute_rank_change_vs_base": float(np.mean(np.abs(changes))),
        "baseline_user_report": {
            "round": 6, "public_score": 0.95758, "rank_approximate": 110,
            "report_date": "2026-11-28", "evidence": "User report in this conversation",
            "not_candidate_performance": True,
        },
        "candidate_public_score": None,
        "candidate_cv_score": None,
        "new_training_performed": False,
        "random_seed_used": None,
        "deterministic": True,
        "external_predictions_used": True,
        "automatic_submission_performed": False,
        "note": args.note,
        "validation": validation,
    }
    recipe_path = output.with_suffix(".recipe.json")
    recipe_path.write_text(json.dumps(recipe, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": validation["passed"], "rows": validation["rows"],
                      "csv": str(output), "zip": validation["zip"],
                      "csv_sha256": validation["csv_sha256"], "recipe": str(recipe_path),
                      "rank_changed_rows_vs_base": recipe["rank_changed_rows_vs_base"],
                      "candidate_public_score": None}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
