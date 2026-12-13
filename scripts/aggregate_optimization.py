"""Validate frozen EBM fold outputs and create the optimized submission."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/optimization"
os.environ["MPLCONFIGDIR"] = str(OUTPUT / ".mplconfig")
sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]


def paired_auc(labels, new, old):
    """Paired placement-based standard error; OOF training dependencies remain."""
    import numpy as np
    from scipy.stats import rankdata
    positive = np.asarray(labels) == 1
    m, n = int(positive.sum()), int((~positive).sum())
    placements = []
    for values in (new, old):
        ranks = rankdata(values, method="average")
        v_pos = (ranks[positive] - rankdata(np.asarray(values)[positive], method="average")) / n
        v_neg = 1 - (ranks[~positive] - rankdata(np.asarray(values)[~positive], method="average")) / m
        placements.append((v_pos, v_neg))
    pos_difference = placements[0][0] - placements[1][0]
    neg_difference = placements[0][1] - placements[1][1]
    delta = float(pos_difference.mean())
    standard_error = float(np.sqrt(np.var(pos_difference, ddof=1) / m + np.var(neg_difference, ddof=1) / n))
    return {"auc_difference": delta, "standard_error": standard_error,
            "approximate_95pct_interval": [delta - 1.96 * standard_error, delta + 1.96 * standard_error],
            "limitation": "Paired OOF placement approximation after model selection; fold training sets overlap and these are not independent external test scores."}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    from sklearn.metrics import roc_curve, precision_recall_curve
    from fraud_pipeline import score_predictions

    recipe = json.loads((OUTPUT / "final_recipe.json").read_text())
    candidate = recipe["candidate"]
    model_dir = OUTPUT / "cv" / candidate
    expected = [model_dir / f"fold_{i}" / "metrics.json" for i in range(recipe["folds"])] + [model_dir / "full/metrics.json"]
    while not all(path.is_file() for path in expected):
        print("Waiting for frozen training jobs:", [path.parent.name for path in expected if not path.is_file()], flush=True)
        time.sleep(15)
    sample = pd.read_csv(ROOT / "data/sample_submission.csv")
    train = pd.read_csv(ROOT / "data/train.csv", usecols=["id", "is_fraud"])
    spec_path = OUTPUT / "cv_specs" / (candidate + ".json")
    spec_sha = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    oof_parts, fold_test, fold_metrics, fit_records = [], [], [], []
    for fold in range(recipe["folds"]):
        directory = model_dir / f"fold_{fold}"
        record = json.loads((directory / "metrics.json").read_text())
        assert record["frozen_spec_sha256"] == spec_sha
        assert record["spec"]["params"] == recipe["params"]
        prediction = pd.read_csv(directory / "validation_predictions.csv")
        assert prediction["id"].is_unique
        prediction["fold"] = fold
        oof_parts.append(prediction)
        test = pd.read_csv(directory / "test_predictions.csv")
        pd.testing.assert_series_equal(test["id"], sample["id"])
        fold_test.append(test["is_fraud"].to_numpy())
        fold_metrics.append(record["cv_metrics"])
        fit_records.append({"fold": fold, **record["fit_info"], "total_seconds": record["total_seconds"]})
    assert sum(len(part) for part in oof_parts) == len(train)
    assert pd.concat(oof_parts)["id"].is_unique
    oof = pd.concat(oof_parts).set_index("id").reindex(train["id"]).reset_index()
    assert len(oof) == len(train) and oof["id"].is_unique and oof.notna().all().all()
    assert np.array_equal(oof["y_true"].to_numpy(), train["is_fraud"].to_numpy())
    oof.to_csv(OUTPUT / "oof_optimized.csv", index=False)
    cv_metrics = score_predictions(oof["y_true"], oof["y_pred"])
    full = pd.read_csv(model_dir / "full/test_predictions.csv")
    full_record = json.loads((model_dir / "full/metrics.json").read_text())
    assert full_record["frozen_spec_sha256"] == spec_sha
    assert full_record["spec"]["params"] == recipe["params"]
    fit_records.append({"fold": "full", **full_record["fit_info"], "total_seconds": full_record["total_seconds"]})
    pd.testing.assert_series_equal(full["id"], sample["id"])
    probabilities = (recipe["test_aggregation"]["cv_mean"] * np.mean(fold_test, axis=0)
                     + recipe["test_aggregation"]["full_fit"] * full["is_fraud"].to_numpy())
    assert np.isfinite(probabilities).all() and ((probabilities >= 0) & (probabilities <= 1)).all()
    submission = sample.copy()
    submission["is_fraud"] = probabilities
    submission_path = OUTPUT / "submission_optimized.csv"
    submission.to_csv(submission_path, index=False)
    baseline_metrics = json.loads((ROOT / "outputs/server_run/final_model/metrics.json").read_text())["cv_metrics"]
    baseline_oof = pd.read_csv(ROOT / "outputs/server_run/final_model/oof_predictions.csv").set_index("id").reindex(train["id"])
    assert np.array_equal(baseline_oof["y_true"].to_numpy(), oof["y_true"].to_numpy())
    paired = paired_auc(oof["y_true"].to_numpy(), oof["y_pred"].to_numpy(), baseline_oof["y_pred"].to_numpy())
    figures = OUTPUT / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, prediction, metrics in [("Previous LightGBM", baseline_oof["y_pred"].to_numpy(), baseline_metrics),
                                       ("Optimized EBM", oof["y_pred"].to_numpy(), cv_metrics)]:
        fpr, tpr, _ = roc_curve(oof["y_true"], prediction)
        precision, recall, _ = precision_recall_curve(oof["y_true"], prediction)
        axes[0].plot(fpr, tpr, label=f"{name}: {metrics['roc_auc']:.6f}")
        axes[1].plot(recall, precision, label=f"{name}: {metrics['average_precision']:.6f}")
    axes[0].set(title="OOF ROC after development selection", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="OOF precision-recall", xlabel="Recall", ylabel="Precision")
    for axis in axes:
        axis.legend()
    fig.tight_layout(); fig.savefig(figures / "01_optimized_oof.png", dpi=150); plt.close(fig)
    comparison = pd.read_csv(OUTPUT / "optimization_comparison.csv")
    comparison = comparison.astype(object).where(pd.notna(comparison), None)
    auc_column = "roc_auc" if "roc_auc" in comparison else "selection_roc_auc"
    name_column = "candidate" if "candidate" in comparison else "name"
    selected_comparison = comparison[comparison["type"] == "single"].sort_values(auc_column).tail(12)
    fig, axis = plt.subplots(figsize=(11, 6))
    axis.barh(selected_comparison[name_column], selected_comparison[auc_column])
    axis.set(title="Development comparison (reused for model selection)", xlabel="Selection ROC-AUC")
    fig.tight_layout(); fig.savefig(figures / "02_development_comparison.png", dpi=150); plt.close(fig)
    result = {"baseline_public_score": 0.94763, "baseline_public_source": "User reported for previous CSV",
              "optimized_public_score": None, "target": .96, "baseline_cv_metrics": baseline_metrics,
              "new_cv_metrics": {**cv_metrics, "fold_metrics": fold_metrics}, "paired_oof_comparison": paired,
              "recipe": recipe, "train_rows": len(train), "test_rows": len(sample),
              "feature_count": 24, "fits": fit_records,
              "development_comparison": comparison.to_dict(orient="records"),
              "submission_path": str(submission_path),
              "submission_sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
              "selected_justification": "Best development family; fixed blends gained less than 0.0001 and were rejected.",
              "validation_note": recipe["evaluation_note"]}
    (OUTPUT / "optimized_model_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    from fraud_optimization_reporting import make_optimization_report
    report = make_optimization_report(OUTPUT, result)
    print(json.dumps({"cv_metrics": cv_metrics, "paired": paired, "submission": str(submission_path),
                      "report": report, "new_public_score": None}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
