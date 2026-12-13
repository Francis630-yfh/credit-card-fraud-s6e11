"""Aggregate the predeclared third-round component predictions and evidence."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/round3"
os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from scipy.special import expit, logit
    from sklearn.metrics import roc_curve, precision_recall_curve
    from sklearn.model_selection import StratifiedKFold
    from fraud_pipeline import score_predictions
    from fraud_round3_reporting import make_round3_report
    recipe_path = OUT / "final_recipe.json"
    recipe = json.loads(recipe_path.read_text())
    recipe_hash = hashlib.sha256(recipe_path.read_bytes()).hexdigest()
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    labels = train.is_fraud.to_numpy(dtype=np.int8)
    weights = [component["weight"] for component in recipe["components"]]
    assert abs(sum(weights) - 1) < 1e-12 and min(weights) > 0
    cv_test_weight, full_weight = recipe["test_aggregation"]["cv_mean"], recipe["test_aggregation"]["full_fit"]
    assert abs(cv_test_weight + full_weight - 1) < 1e-12
    splits = list(StratifiedKFold(recipe["folds"], shuffle=True, random_state=recipe["seed"]).split(train, labels))
    all_oof, all_test, fits, component_scores = [], [], [], []
    folds = np.empty(len(train), dtype=np.int8)
    for spec in recipe["components"]:
        model_dir = OUT / "cv" / spec["name"]
        oof = np.full(len(train), np.nan)
        test_parts = []
        for fold, (fit_indices, val_indices) in enumerate(splits):
            record = json.loads((model_dir / f"fold_{fold}/metrics.json").read_text())
            assert record["spec"] == spec and record["recipe_sha256"] == recipe_hash
            frame = pd.read_csv(model_dir / f"fold_{fold}/validation_predictions.csv")
            assert np.array_equal(frame.id, train.iloc[val_indices].id)
            assert np.array_equal(frame.y_true, labels[val_indices])
            assert record["fit_info"]["rows"] == len(fit_indices)
            oof[val_indices] = frame.y_pred.to_numpy()
            folds[val_indices] = fold
            testing = pd.read_csv(model_dir / f"fold_{fold}/test_predictions.csv")
            pd.testing.assert_series_equal(testing.id, sample.id)
            test_parts.append(testing.is_fraud.to_numpy())
            fits.append({"component": spec["name"], "fold": fold, **record["fit_info"], "seconds": record["total_seconds"]})
        assert np.isfinite(oof).all()
        full_record = json.loads((model_dir / "full/metrics.json").read_text())
        assert full_record["spec"] == spec and full_record["recipe_sha256"] == recipe_hash
        full_test = pd.read_csv(model_dir / "full/test_predictions.csv")
        pd.testing.assert_series_equal(full_test.id, sample.id)
        assert full_record["fit_info"]["rows"] == len(train)
        fits.append({"component": spec["name"], "fold": "full", **full_record["fit_info"], "seconds": full_record["total_seconds"]})
        all_oof.append(oof)
        all_test.append(cv_test_weight * np.mean(test_parts, axis=0) + full_weight * full_test.is_fraud.to_numpy())
        component_scores.append({"name": spec["name"], **score_predictions(labels, oof)})
    def combine(parts):
        if len(parts) == 1:
            return parts[0]
        if recipe["aggregation_space"] == "logit":
            return expit(sum(w * logit(np.clip(p, 1e-7, 1-1e-7)) for w, p in zip(weights, parts)))
        return sum(w * p for w, p in zip(weights, parts))
    oof, predictions = combine(all_oof), combine(all_test)
    assert np.isfinite(predictions).all() and ((predictions >= 0) & (predictions <= 1)).all()
    oof_frame = pd.DataFrame({"id": train.id, "y_true": labels, "y_pred": oof, "fold": folds})
    oof_frame.to_csv(OUT / "oof_round3.csv", index=False)
    submission = sample.copy()
    submission.is_fraud = predictions
    submission_path = OUT / "submission_round3.csv"
    submission.to_csv(submission_path, index=False)
    metrics = score_predictions(labels, oof)
    fold_metrics = [score_predictions(labels[val], oof[val]) for _, val in splits]
    previous = json.loads((ROOT / "outputs/optimization/optimized_model_result.json").read_text())["new_cv_metrics"]
    comparison = pd.read_csv(OUT / "development_comparison.csv")
    comparison = comparison.astype(object).where(pd.notna(comparison), None)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    baseline = pd.read_csv(ROOT / "outputs/optimization/oof_optimized.csv")
    pd.testing.assert_series_equal(baseline.id, train.id)
    for label, p in [("Previous EBM: 3 folds", baseline.y_pred.to_numpy()), ("Round 3: 5 folds", oof)]:
        fpr, tpr, _ = roc_curve(labels, p)
        precision, recall, _ = precision_recall_curve(labels, p)
        axes[0].plot(fpr, tpr, label=f"{label}: {score_predictions(labels, p)['roc_auc']:.6f}")
        axes[1].plot(recall, precision, label=label)
    axes[0].set(title="Post-selection OOF ROC (different training sizes)", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="OOF precision-recall", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend()
    fig.tight_layout(); fig.savefig(figures / "01_round3_oof.png", dpi=150); plt.close(fig)
    single = comparison[comparison.type == "single"].sort_values("roc_auc").tail(14)
    fig, axis = plt.subplots(figsize=(11, 7))
    axis.barh(single.name, single.roc_auc)
    axis.set(title="Same reused development split: measured candidates", xlabel="Selection ROC-AUC")
    fig.tight_layout(); fig.savefig(figures / "02_round3_development.png", dpi=150); plt.close(fig)
    result = {"target": .95, "baseline_public_score": .94830, "previous_lgb_public_score": .94763,
              "historical_public_source": "User messages; tied to their respective old CSVs, not independently verified",
              "new_public_score": None, "baseline_cv_metrics": previous,
              "new_cv_metrics": {**metrics, "fold_metrics": fold_metrics}, "component_cv_metrics": component_scores,
              "recipe": recipe, "train_rows": len(train), "test_rows": len(sample), "fits": fits,
              "development_comparison": comparison.to_dict(orient="records"),
              "submission_path": str(submission_path), "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
              "local_cv_target_reached": metrics["roc_auc"] >= .95,
              "source_references": recipe["source_references"],
              "validation_note": "Development reused for selection; old outer already seen. New five-fold OOF is a post-selection diagnostic. Previous EBM used three folds, so its OOF also differs in training size. OOF excludes full-fit branch and is not the new Public score."}
    (OUT / "round3_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    report = make_round3_report(OUT, result)
    print(json.dumps({"metrics": metrics, "component_metrics": component_scores,
                      "fold_metrics": fold_metrics, "submission": str(submission_path),
                      "report": report, "new_public_score": None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
