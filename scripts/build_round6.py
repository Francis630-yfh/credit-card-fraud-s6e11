"""Reproduce two fixed, credited public continuation submissions; never submit."""
from pathlib import Path
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata
from fraud_public_v6 import align_csv_predictions, export_submission
from fraud_rank_v6 import ZONES


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def U(values):
    return (rankdata(values, method="average") - .5) / len(values)


def main():
    pool = ROOT / "outputs/round6/public_inputs/neural_pool"
    refs = ROOT / "outputs/round6/references/rpc"
    out = ROOT / "outputs/round6/final"
    out.mkdir(parents=True, exist_ok=True)
    ag_path = pool / "goodpjw2008_v50/submission.csv"
    ac_path = pool / "goodpjw2008_v50/submission_step_ac.csv"
    reference_path = pool / "daoviet_v20/submission.csv"
    expected = {ag_path: "5a2c6e7bacb74249d4c1ffce8f17195e2ba7f767cc898eeb54776863b6969f6a",
                ac_path: "f3acc736909177529f34d3d314d0077d1eb0f31d392cdf2a0132fb4c377bd484",
                reference_path: "43a87a7ed5c1e752c2fe125c98e3ccdbc4904c59c3848b542de93d708d5bf2c8",
                ROOT / "data/test.csv": "10f516959020357b565abaaa4fd25baae97fc2f536d0805695bb7cc15c1660f0",
                ROOT / "data/sample_submission.csv": "13fc6ed8b73de5329884ec490f2a0b750cf29a7cda772b78cfa0cf486f6f35fa"}
    for path, digest in expected.items():
        if sha(path) != digest:
            raise ValueError("Pinned public input SHA-256 differs: " + str(path))
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    assert len(sample) == 299984 and np.array_equal(sample.id, test.id)
    ag = align_csv_predictions(ag_path, sample.id)
    ac = align_csv_predictions(ac_path, sample.id)
    reference = align_csv_predictions(reference_path, sample.id)
    risk = test.merchant_risk_score.to_numpy()
    masks = [z.base(test) & ((risk < z.published) if z.strict else (risk <= z.published)) for z in ZONES]
    zones = np.logical_or.reduce(masks)
    assert int(zones.sum()) == 16730
    left, right = logit(U(ag)), logit(U(ac))
    gap = left - right
    cap = float(np.quantile(np.abs(gap[~zones]), .99))
    clipped = np.clip(gap, -cap, cap)

    def continuation(alpha):
        ranks = U(left + alpha * clipped)
        ranks[zones] -= 2.0
        result = U(ranks)
        assert result[zones].max() < result[~zones].min()
        return result

    # Independently rebuild from AG/AC before trusting the downloaded v20 output.
    primary = continuation(1.28)
    mismatch = int(np.count_nonzero(rankdata(primary) != rankdata(reference)))
    if mismatch:
        raise ValueError(f"Primary independent rebuild differs from daoviet v20 at {mismatch} ranks")
    agreement = {"reference": str(reference_path), "reference_sha256": sha(reference_path),
                 "rows": len(primary), "rank_mismatch_rows": mismatch, "ranking_and_ties_exact": True,
                 "max_abs_probability_difference_before_safe_reencoding": float(np.max(np.abs(primary - reference)))}
    sources = [{"author": "goodpjw2008", "notebook_version": 50, "run_id": 373761556,
                "url": "https://www.kaggle.com/code/goodpjw2008/s6e11-board-model-realmlp-lb-0-95687?scriptVersionId=373761556",
                "inputs": [str(ag_path), str(ac_path)], "source_code": str(refs / "goodpjw2008.extracted.py")},
               {"author": "daoviet", "notebook_version": 20, "run_id": 374878420,
                "url": "https://www.kaggle.com/code/daoviet/s6e11-on-the-journey-to-your-first-top-100?scriptVersionId=374878420",
                "source_code": str(refs / "daoviet.extracted.py"),
                "upstream_credits": ["goodpjw2008", "wenimohamed", "areebbb", "malyshevdanil"]}]
    tracked = list(expected) + [Path(__file__), ROOT / "src/fraud_public_v6.py", ROOT / "src/fraud_rank_v6.py"]
    optional = [
        refs / "daoviet.extracted.py", refs / "goodpjw2008.extracted.py",
        refs / "daoviet.json", refs / "goodpjw2008.json",
        refs / "frontend_daoviet_license.json", refs / "frontend_good_license.json"]
    previous = json.loads((out / "recipe.json").read_text()) if (out / "recipe.json").exists() else {}
    provenance = {}
    for path in optional:
        relative = path.relative_to(ROOT).as_posix()
        saved = previous.get("source_provenance", {}).get(relative, {}).get("sha256")
        if saved is None:
            saved = next((value for key, value in previous.get("input_sha256", {}).items()
                          if key == relative or key.endswith("/" + relative)), None)
        present = path.exists()
        provenance[relative] = {"sha256": sha(path) if present else saved,
                                "locally_recomputed": present,
                                "status": "locally_recomputed" if present else "saved_not_locally_recomputed",
                                "note": "Optional attribution evidence; absent files are not claimed as locally verified."}
        if present:
            tracked.append(path)
    candidates = [{"name": "main", "filename": "submission_round6.csv", "alpha": 1.28,
                   "source_notebook_best_public_score": .95758,
                   "score_evidence": "Official Kaggle notebook bestPublicScore metadata; not our measured score or proof that this exact file earned it"},
                  {"name": "secondary", "filename": "submission_round6_alpha078.csv", "alpha": .78,
                   "source_historical_reported_public_score": .95740,
                   "score_evidence": "Daoviet v20 source markdown reports the historical v19 alpha=0.78 result; not independently submitted here"}]
    recipe = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "method": "credited_public_rank_continuation_reproduction",
              "sources": sources, "candidates": candidates, "U": "(average_rank(values)-0.5)/N",
              "L": "logit(U(values))", "gap": "L(AG)-L(AC)", "clip_quantile": .99,
              "cap_nonzone_abs_gap_quantile": cap, "raw_score": "L(AG)+alpha*clip(gap,-cap,cap)",
              "zone_enforcement": "r=U(raw_score); r[zones]-=2; result=U(r)",
              "zones_original_published_edges": [asdict(z) for z in ZONES], "test_zone_rows": int(zones.sum()),
              "safe_export": "Average ranks/(N+1), 15 decimal ASCII/CRLF; preserves complete ranking/ties and changes calibration",
              "primary_independent_reference_comparison": agreement,
              "input_sha256": {str(p): sha(p) for p in tracked},
              "source_provenance": provenance,
              "mandatory_pinned_csv_sha256_checks": {str(p): digest for p, digest in expected.items()},
              "external_predictions_used": True, "new_model_training_performed": False,
              "train_labels_used_in_this_build": False, "own_model_blended": False,
              "new_public_score": None, "new_cv_score": None, "automatic_submission_performed": False,
              "selection_note": "Exactly two published alpha values; no local alpha search, OOF optimization, or submission performed. Source choices and coefficients were informed by public leaderboard feedback; private performance is not established.",
              "zone_risk_note": "Published shapes were discovered using global training labels. Training regions with no observed fraud do not establish zero unseen/test fraud risk.",
              "license_status": "Public notebook outputs/source explicitly credited; precise source license evidence retained in references when available, no unsupported license assertion"}
    save(out / "recipe.json", recipe)
    validations = {}
    for spec in candidates:
        prediction = primary if spec["name"] == "main" else continuation(spec["alpha"])
        validation = export_submission(sample.id, prediction, out / spec["filename"], rank_encode=True)
        validation["alpha"] = spec["alpha"]
        validation["zone_rows"] = int(zones.sum())
        validation["zone_ranking_below_nonzone"] = True
        validation["new_public_score"] = None
        validation["new_cv_score"] = None
        validations[spec["name"]] = validation
        print(json.dumps({"candidate": spec["name"], "alpha": spec["alpha"], "csv": validation["csv"], "csv_sha256": validation["csv_sha256"], "rows": validation["rows"]}), flush=True)
    save(out / "validation.json", {"passed": True, "primary_independent_comparison": agreement, "candidates": validations})
    save(out / "result.json", {"method": recipe["method"], "primary": validations["main"], "secondary": validations["secondary"],
         "source_notebook_best_public_score": .95758, "secondary_source_historical_public_score": .95740,
         "source_score_evidence_note": "Source-only score evidence, not our measured results; primary exactly reproduces the downloaded daoviet-v20 ranking.",
         "new_public_score": None, "new_cv_score": None, "external_predictions_used": True,
         "new_model_training_performed": False, "own_model_blended": False, "automatic_submission_performed": False,
         "recipe_path": str(out / "recipe.json"), "recipe_sha256": sha(out / "recipe.json"), "sources": sources})


if __name__ == "__main__":
    main()
