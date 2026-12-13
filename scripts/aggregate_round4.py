"""Validate and aggregate a frozen round-4 recipe, without retuning OOF weights."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round4"
os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.special import expit, logit
    from scipy.stats import rankdata
    from sklearn.model_selection import StratifiedKFold
    from fraud_pipeline import score_predictions
    from fraud_round4_reporting import make_round4_report

    path = OUT / "final_recipe.json"
    recipe_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    recipe = json.loads(path.read_text())
    for name, expected in recipe["input_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    labels = train.is_fraud.to_numpy(dtype="int8")
    splits = list(StratifiedKFold(recipe["folds"], shuffle=True, random_state=recipe["seed"]).split(train, labels))
    folds = np.empty(len(train), dtype="int8")
    for fold, (_, val) in enumerate(splits):
        folds[val] = fold
    cv_weight = recipe["test_aggregation"]["cv_mean"]
    full_weight = recipe["test_aggregation"]["full_fit"]
    assert abs(cv_weight + full_weight - 1) < 1e-12
    parts, testing, scores, fits = [], [], [], []
    weights = [s["weight"] for s in recipe["components"]]
    assert min(weights) > 0 and abs(sum(weights) - 1) < 1e-12
    anchor = None
    for spec in recipe["components"]:
        if spec["kind"] == "reference":
            frame = pd.read_csv(ROOT / spec["oof_path"])
            assert np.array_equal(frame.id, train.id)
            assert np.array_equal(frame.y_true, labels)
            assert np.array_equal(frame.fold, folds)
            test = pd.read_csv(ROOT / spec["submission_path"])
            assert np.array_equal(test.id, sample.id)
            oof, test_prediction = frame.y_pred.to_numpy(), test.is_fraud.to_numpy()
            anchor = oof
        else:
            directory = OUT / "cv" / spec["name"]
            oof = np.full(len(train), np.nan)
            test_parts = []
            for fold, (fit, val) in enumerate(splits):
                record = json.loads((directory / f"fold_{fold}/metrics.json").read_text())
                assert record["spec"] == spec and record["recipe_sha256"] == recipe_hash
                assert record["fit_info"]["rows"] == len(fit)
                frame = pd.read_csv(directory / f"fold_{fold}/validation_predictions.csv")
                assert np.array_equal(frame.id, train.iloc[val].id)
                assert np.array_equal(frame.y_true, labels[val])
                oof[val] = frame.y_pred.to_numpy()
                test = pd.read_csv(directory / f"fold_{fold}/test_predictions.csv")
                assert np.array_equal(test.id, sample.id)
                test_parts.append(test.is_fraud.to_numpy())
                fits.append({"component": spec["name"], "fold": fold, **record["fit_info"], "seconds": record["total_seconds"]})
            record = json.loads((directory / "full/metrics.json").read_text())
            assert record["spec"] == spec and record["recipe_sha256"] == recipe_hash
            assert record["fit_info"]["rows"] == len(train)
            test = pd.read_csv(directory / "full/test_predictions.csv")
            assert np.array_equal(test.id, sample.id)
            test_prediction = cv_weight * np.mean(test_parts, axis=0) + full_weight * test.is_fraud.to_numpy()
            fits.append({"component": spec["name"], "fold": "full", **record["fit_info"], "seconds": record["total_seconds"]})
        for p in (oof, test_prediction):
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        parts.append(oof)
        testing.append(test_prediction)
        scores.append({"name": spec["name"], **score_predictions(labels, oof)})
    assert anchor is not None
    def combine(predictions):
        if recipe["aggregation_space"] == "logit":
            return expit(sum(w * logit(np.clip(p, 1e-7, 1-1e-7)) for w, p in zip(weights, predictions)))
        if recipe["aggregation_space"] == "probability":
            return sum(w * p for w, p in zip(weights, predictions))
        raise ValueError("Unknown aggregation space")
    oof, probabilities = combine(parts), combine(testing)
    metrics, baseline = score_predictions(labels, oof), score_predictions(labels, anchor)
    fold_metrics = []
    for fold, (_, val) in enumerate(splits):
        current = score_predictions(labels[val], oof[val])
        old = score_predictions(labels[val], anchor[val])
        fold_metrics.append({"fold": fold, **current, "baseline_roc_auc": old["roc_auc"], "auc_gain": current["roc_auc"]-old["roc_auc"]})
    pd.DataFrame({"id": train.id, "y_true": labels, "y_pred": oof, "fold": folds}).to_csv(OUT / "oof_round4.csv", index=False)
    submission = sample.copy()
    submission.is_fraud = probabilities
    submission_path = OUT / "submission_round4.csv"
    temporary = submission_path.with_suffix(".csv.part")
    submission.to_csv(temporary, index=False, float_format="%.15f", lineterminator="\r\n", encoding="ascii")
    reread = pd.read_csv(temporary, float_precision="round_trip")
    assert list(reread.columns) == list(sample.columns) and len(reread) == len(sample)
    assert np.array_equal(reread.id, sample.id) and reread.id.is_unique
    assert not reread.isna().any().any() and np.isfinite(reread.is_fraud).all()
    assert reread.is_fraud.between(0, 1).all()
    assert np.array_equal(rankdata(probabilities), rankdata(reread.is_fraud.to_numpy()))
    temporary.replace(submission_path)
    csv_sha = hashlib.sha256(submission_path.read_bytes()).hexdigest()
    checksum = OUT / "submission_round4.sha256"
    checksum.write_text(csv_sha + "  " + submission_path.name + "\n", encoding="ascii")
    zip_path = OUT / "submission_round4_safe.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.write(submission_path, submission_path.name)
        z.write(checksum, checksum.name)
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        assert z.read(submission_path.name) == submission_path.read_bytes()
    validation = {"rows": len(reread), "columns": list(reread.columns), "sample_ids_and_order_match": True,
                  "null_count": 0, "finite_in_0_1": True, "rank_preserved_by_serialization": True,
                  "csv_bytes": submission_path.stat().st_size, "csv_sha256": csv_sha,
                  "zip_bytes": zip_path.stat().st_size, "zip_crc_and_contents_verified": True,
                  "max_serialization_error": float(np.max(np.abs(probabilities-reread.is_fraud.to_numpy()))),
                  "recipe_sha256": recipe_hash}
    (OUT / "validation.json").write_text(json.dumps(validation, indent=2))
    comparison = pd.read_csv(OUT / "development_comparison.csv").astype(object)
    comparison = comparison.where(pd.notna(comparison), None).to_dict(orient="records")
    result = {"target": .956, "baseline_public_score": .95131, "new_public_score": None,
              "public_source": "User reported round-3 score, not independently logged in; round-4 not submitted",
              "baseline_cv_metrics": baseline, "new_cv_metrics": {**metrics, "fold_metrics": fold_metrics},
              "cv_gain": metrics["roc_auc"]-baseline["roc_auc"],
              "chosen_for_submission": metrics["roc_auc"] > baseline["roc_auc"],
              "local_cv_target_reached": metrics["roc_auc"] >= .956,
              "train_rows": len(train), "test_rows": len(sample), "recipe": recipe,
              "component_cv_metrics": scores, "fits": fits, "development_comparison": comparison,
              "submission_path": str(submission_path), "submission_sha256": csv_sha,
              "source_references": recipe["source_references"],
              "validation_note": "Same five folds as round 3; weights fixed before round-4 CV. Reused development selected candidates. New OOF is post-selection diagnostic, not a new independent test or Public score. No OOF-driven weight retuning."}
    (OUT / "round4_result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar([str(i) for i in range(len(splits))], [m["auc_gain"] for m in fold_metrics])
    ax.axhline(0, color="black", linewidth=.8)
    ax.set(xlabel="Fixed validation fold", ylabel="ROC-AUC difference vs round 3", title="Frozen round-4 blend: paired fold comparison")
    fig.tight_layout(); fig.savefig(figures / "01_paired_fold_auc.png", dpi=150); plt.close(fig)
    report = make_round4_report(OUT, result)
    print(json.dumps({"metrics": metrics, "baseline": baseline, "gain": result["cv_gain"],
                      "folds": fold_metrics, "submission": str(submission_path), "report": report,
                      "new_public_score": None, "validation": validation}, indent=2), flush=True)


if __name__ == "__main__":
    main()
