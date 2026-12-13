"""Two predeclared rank-continuation candidates; does not train or submit."""
from __future__ import annotations

from dataclasses import asdict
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
from fraud_public_v6 import align_csv_predictions, export_submission
from fraud_rank_v6 import ZONES


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def u(values):
    return (rankdata(values, method="average") - .5) / len(values)


def main():
    out = ROOT / "outputs/round7/final"
    out.mkdir(parents=True, exist_ok=True)
    paths = {
        "ag": ROOT / "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission.csv",
        "ac": ROOT / "outputs/round6/public_inputs/neural_pool/goodpjw2008_v50/submission_step_ac.csv",
        "baseline": ROOT / "outputs/round6/final/submission_round6.csv",
        "reference_135": ROOT / "outputs/round7/public_inputs/mzishran_v13/submission.csv",
        "test": ROOT / "data/test.csv",
        "sample": ROOT / "data/sample_submission.csv",
    }
    expected = {
        "ag": "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a",
        "ac": "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484",
        "baseline": "65fe5db529749db97937fe1dafb798f23d4e8b75b506f403553b437811fbaae3",
        "reference_135": "d62a32f5c673a90201529dcec6f61964fde4e6d060189f1cea2da1bbabc99221",
        "test": "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0",
        "sample": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa",
    }
    for key, path in paths.items():
        if digest(path) != expected[key]:
            raise ValueError(f"Pinned input differs: {key}")
    sample = pd.read_csv(paths["sample"])
    test = pd.read_csv(paths["test"])
    if len(sample) != 299984 or not np.array_equal(sample.id, test.id):
        raise ValueError("Test/sample row order differs")
    ag, ac, baseline, reference = [align_csv_predictions(paths[key], sample.id)
                                   for key in ("ag", "ac", "baseline", "reference_135")]
    risk = test.merchant_risk_score.to_numpy()
    zones = np.logical_or.reduce([
        z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published))
        for z in ZONES])
    if int(zones.sum()) != 16730:
        raise ValueError("Published zone mask differs")
    left, right = logit(u(ag)), logit(u(ac))
    gap = left - right
    cap = float(np.quantile(np.abs(gap[~zones]), .99))
    clipped = np.clip(gap, -cap, cap)

    def continuation(alpha):
        score = u(left + alpha * clipped)
        score[zones] -= 2.
        return u(score)

    baseline_ranks = rankdata(baseline)
    checks = {}
    for name, alpha, observed in (("round6", 1.28, baseline), ("mzishran_v13", 1.35, reference)):
        mismatch = int(np.count_nonzero(rankdata(continuation(alpha)) != rankdata(observed)))
        checks[name] = {"alpha": alpha, "rank_mismatch_rows": mismatch}
        if mismatch:
            raise ValueError(f"Independent formula check failed: {name}")

    # Fixed before any new Kaggle feedback. These are unscored experiments,
    # not coefficients selected with unavailable OOF or test labels.
    candidates = [("A", 1.65, "submission_round7_a165.csv"),
                  ("B", 2.05, "submission_round7_b205.csv")]
    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "method": "credited_public_rank_continuation_alpha_extension",
        "baseline_user_report": {"round": 6, "public_score": .95758, "rank_approximate": 110,
                                 "reported_date": "2026-11-28", "evidence": "user message"},
        "source_reference_135": {
            "author": "mzishran", "version": 13, "run_id": 375068655,
            "url": "https://www.kaggle.com/code/mzishran/credit-card-fraud-tuning-step-ag-continuation?scriptVersionId=375068655",
            "source_reported_public_score": .95760,
            "score_scope": "Source result, not a new submission by this project"},
        "upstream": [
            "https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556",
            "https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420"],
        "formula": "U(U(logit(U(AG))+alpha*clip(logit(U(AG))-logit(U(AC)),-cap,cap))-2*zones)",
        "U": "(average_rank-.5)/N", "clip_quantile": .99, "clip_cap": cap,
        "zones": [asdict(z) for z in ZONES], "zone_rows": int(zones.sum()),
        "input_sha256": {paths[key].relative_to(ROOT).as_posix(): expected[key] for key in paths},
        "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in
                        (Path(__file__), ROOT / "src/fraud_public_v6.py", ROOT / "src/fraud_rank_v6.py")},
        "independent_reference_checks": checks,
        "selection": "Two fixed alpha values 1.65/2.05; try A first, then use actual feedback to decide B. No best candidate is known locally.",
        "source_history_caution": "Published scores influenced this exploratory extension; it has no independent CV and may overfit the public leaderboard.",
        "random_seed": None, "deterministic": True, "new_model_training": False,
        "external_predictions_used": True, "paired_oof_for_full_chain_available": False,
        "new_cv_score": None, "new_public_score": None, "automatic_submission_performed": False,
        "candidates": [],
    }
    for name, alpha, filename in candidates:
        score = continuation(alpha)
        ranks = rankdata(score)
        if not score[zones].max() < score[~zones].min():
            raise ValueError("Zone ordering not retained")
        shift = ranks - baseline_ranks
        if not np.count_nonzero(shift):
            raise ValueError("Candidate did not change rankings")
        entry = {
            "name": name, "alpha": alpha, "new_public_score": None, "new_cv_score": None,
            "rank_changes_vs_baseline": {
                "rows": int(np.count_nonzero(shift)),
                "mean_absolute_places": float(np.mean(np.abs(shift))),
                "p99_absolute_places": float(np.quantile(np.abs(shift), .99)),
                "max_absolute_places": float(np.max(np.abs(shift))),
                "spearman": float(np.corrcoef(ranks, baseline_ranks)[0, 1])},
            "validation": export_submission(sample.id, score, out / filename, rank_encode=True),
        }
        result["candidates"].append(entry)
        print(json.dumps({"candidate": name, "alpha": alpha, "rows": len(score),
                          "zip": entry["validation"]["zip"],
                          "csv_sha256": entry["validation"]["csv_sha256"]}), flush=True)
    (out / "recipe.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
