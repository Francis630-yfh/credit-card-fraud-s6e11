"""Three predeclared published-region ranking controls on Round4 predictions."""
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
from scipy.special import expit, logit
from scipy.stats import rankdata
from fraud_pipeline import score_predictions
from fraud_rank_v6 import CANDIDATES, SOURCE_URL, fit_zones, zone_mask, apply_zones


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def mask_info(y, p, modified, mask):
    return {"rows": int(mask.sum()), "frauds": int(y[mask].sum()),
            "fraction": float(mask.mean()),
            "baseline_probability_mean": float(p[mask].mean()) if mask.any() else None,
            "baseline_probability_max": float(p[mask].max()) if mask.any() else None,
            "modified_probability_max": float(modified[mask].max()) if mask.any() else None,
            "max_affected_below_min_unaffected": bool(modified[mask].max() < modified[~mask].min())
                if mask.any() and (~mask).any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof", type=Path, default=ROOT / "outputs/round4/oof_round4.csv")
    parser.add_argument("--submission", type=Path, default=ROOT / "outputs/round4/submission_round4.csv")
    parser.add_argument("--output-root", type=Path, default=ROOT / "outputs/round6/rank_experiments")
    args = parser.parse_args()
    out = args.output_root
    out.mkdir(parents=True, exist_ok=True)
    if (out / "summary.json").exists():
        raise FileExistsError("Completed experiment already exists")
    reference = ROOT / "outputs/round3/references/kabartay_s6e11"
    paths = [Path(__file__), ROOT / "src/fraud_rank_v6.py", args.oof, args.submission,
             ROOT / "data/train.csv", ROOT / "data/test.csv", ROOT / "data/sample_submission.csv",
             reference / "src/zones.py", reference / "docs/DESIGN.md", reference / "LICENSE"]
    plan = {"declared_at_utc": datetime.now(timezone.utc).isoformat(), "candidates": CANDIDATES,
            "baseline_public": .95137, "baseline_public_source": "User report, not independently submitted here",
            "source_url": SOURCE_URL, "input_sha256": {str(p): digest(p) for p in paths},
            "selection_bias": "Published region shapes, velocity thresholds and caps were discovered globally using all competition training labels. Per-fold edge refitting cannot undo that discovery or earlier development selection; these reused OOF diagnostics are optimistic and are not independent validation. Exactly three predeclared candidates, no OOF threshold/weight sweep.",
            "prediction_formula": "Affected p multiplied by 1e-6, identical on OOF and test; no exact zeros. Public zones.py ties OOF affected scores below min while preserving test ordering; we additionally report its tied-score AUC/AP as a diagnostic.",
            "unseen_risk": "No fraud observed in a training region does not establish zero fraud probability on unseen/test rows."}
    write_json(out / "predeclared.json", plan)
    (out / "kabartay_LICENSE").write_bytes((reference / "LICENSE").read_bytes())
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    oof = pd.read_csv(args.oof)
    submission = pd.read_csv(args.submission)
    y = train.is_fraud.to_numpy(dtype="int8")
    assert len(train) == len(oof) == 699960 and len(test) == len(submission) == 299984
    assert np.array_equal(train.id, oof.id) and np.array_equal(y, oof.y_true)
    assert np.array_equal(test.id, submission.id) and np.array_equal(test.id, sample.id)
    assert submission.columns.tolist() == sample.columns.tolist() == ["id", "is_fraud"]
    fold = oof.fold.to_numpy(dtype="int8")
    assert set(np.unique(fold)) == set(range(5))
    p = oof.y_pred.to_numpy(dtype=float)
    pt = submission.is_fraud.to_numpy(dtype=float)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    assert np.isfinite(pt).all() and ((pt > 0) & (pt < 1)).all()
    baseline = score_predictions(y, p)
    fold_baselines = {int(k): score_predictions(y[fold == k], p[fold == k]) for k in np.unique(fold)}
    results = []
    for candidate in CANDIDATES:
        dest = out / candidate["name"]
        dest.mkdir(exist_ok=True)
        mask = np.zeros(len(train), dtype=bool)
        fitted_folds = []
        folds = []
        for k in np.unique(fold):
            fit, val = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            fitted = fit_zones(train.iloc[fit], y[fit], candidate["zones"], candidate["risk_margin"])
            assert all(s["fit_zone_frauds"] == 0 for s in fitted)
            mask[val], individual = zone_mask(train.iloc[val], fitted)
            pred = apply_zones(p[val], mask[val], candidate["factor"])
            metrics = score_predictions(y[val], pred)
            folds.append({"fold": int(k), "metrics": metrics,
                          "delta_auc": metrics["roc_auc"] - fold_baselines[int(k)]["roc_auc"],
                          "affected": mask_info(y[val], p[val], pred, mask[val]),
                          "individual_affected": {name: {"rows": int(z.sum()), "frauds": int(y[val][z].sum())} for name, z in individual.items()}})
            fitted_folds.append({"fold": int(k), "fit_rows": len(fit), "validation_rows": len(val), "fitted": fitted})
        modified = apply_zones(p, mask, candidate["factor"])
        fitted_full = fit_zones(train, y, candidate["zones"], candidate["risk_margin"])
        test_mask, test_individual = zone_mask(test, fitted_full)
        modified_test = apply_zones(pt, test_mask, candidate["factor"])
        metrics = score_predictions(y, modified)
        tied = p.copy()
        tied[mask] = p.min() - 1.0
        from sklearn.metrics import roc_auc_score, average_precision_score
        tied_metrics = {"roc_auc": float(roc_auc_score(y, tied)), "average_precision": float(average_precision_score(y, tied))}
        write_json(dest / "model.json", {"candidate": candidate, "fitted_folds": fitted_folds, "fitted_full": fitted_full})
        prediction = pd.DataFrame({"id": train.id, "y_true": y, "y_pred": modified, "fold": fold, "in_zone": mask})
        prediction.to_csv(dest / "oof_predictions.csv", index=False, float_format="%.17g")
        pd.DataFrame({"id": test.id, "is_fraud": modified_test}).to_csv(dest / "test_predictions.csv", index=False, float_format="%.17g")
        # Validate the actual serialized files with enough precision for tiny scores.
        read_oof = pd.read_csv(dest / "oof_predictions.csv", float_precision="round_trip")
        read_test = pd.read_csv(dest / "test_predictions.csv", float_precision="round_trip")
        assert np.array_equal(read_oof.id, train.id) and np.array_equal(read_test.id, sample.id)
        assert np.array_equal(read_oof.y_true, y) and np.array_equal(read_oof.fold, fold)
        assert np.array_equal(read_oof.y_pred, modified) and np.array_equal(read_test.is_fraud, modified_test)
        assert not read_oof.isnull().any().any() and not read_test.isnull().any().any()
        assert read_test.columns.tolist() == sample.columns.tolist()
        assert np.array_equal(modified[~mask], p[~mask]) and np.array_equal(modified_test[~test_mask], pt[~test_mask])
        result = {"candidate": candidate, "oof_metrics": metrics,
                  "delta_auc": metrics["roc_auc"] - baseline["roc_auc"],
                  "delta_average_precision": metrics["average_precision"] - baseline["average_precision"],
                  "affected_oof": mask_info(y, p, modified, mask), "folds": folds,
                  "folds_auc_improved": sum(s["delta_auc"] > 0 for s in folds),
                  "affected_test_rows": int(test_mask.sum()),
                  "individual_test_rows": {name: int(z.sum()) for name, z in test_individual.items()},
                  "test_zone_max_probability": float(modified_test[test_mask].max()),
                  "test_affected_below_all_unaffected": bool(modified_test[test_mask].max() < modified_test[~test_mask].min()),
                  "published_tied_oof_diagnostic": tied_metrics,
                  "selection_bias": plan["selection_bias"], "unseen_risk": plan["unseen_risk"],
                  "validation": {"passed": True, "test_rows": len(read_test), "oof_rows": len(read_oof),
                                 "nulls": 0, "probabilities_strictly_inside_0_1": True,
                                 "id_order_exact": True, "csv_roundtrip_exact": True,
                                 "outside_zone_predictions_unchanged": True},
                  "output_sha256": {f: digest(dest / f) for f in ("oof_predictions.csv", "test_predictions.csv", "model.json")}}
        write_json(dest / "metrics.json", result)
        results.append(result)
        print(json.dumps({"candidate": candidate["name"], "auc": metrics["roc_auc"], "gain": result["delta_auc"], "affected_oof": int(mask.sum()), "affected_frauds": int(y[mask].sum()), "affected_test": int(test_mask.sum())}), flush=True)
    transforms = {}
    for name, transformed in {"single_input_rank": rankdata(p, method="average") / (len(p) + 1),
                              "single_input_logit_temperature_1_25": expit(logit(p) * 1.25)}.items():
        scores = score_predictions(y, transformed)
        transforms[name] = {"metrics": scores, "delta_auc": scores["roc_auc"] - baseline["roc_auc"],
                            "delta_ap": scores["average_precision"] - baseline["average_precision"]}
        assert abs(transforms[name]["delta_auc"]) < 1e-14 and abs(transforms[name]["delta_ap"]) < 1e-14
    write_json(out / "summary.json", {"baseline_oof_metrics": baseline, "baseline_fold_metrics": fold_baselines,
               "candidate_results": results, "rank_extrapolation_diagnostic": transforms,
               "rank_extrapolation_note": "A single prediction stream's strictly increasing probability/rank/logit mapping preserves all pairwise order and ties, so AUC and AP cannot improve. Extrapolating toward another different rank stream requires that second input; neither model name nor a new temperature supplies new ordering information. Arbitrary nonmonotone transformations can alter AUC but have no evidence-based direction without further information.",
               "predeclared_sha256": digest(out / "predeclared.json"), "automatic_submission": False,
               "new_independent_validation": False})


if __name__ == "__main__":
    main()
