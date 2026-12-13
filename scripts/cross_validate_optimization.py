"""Train one frozen optimization component on one CV fold or all labels.

Component selection must be based on development predictions before running
this script. These OOF scores are diagnostics after model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--fold", required=True, help="0..folds-1, or full")
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import StratifiedKFold
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import TrainConfig, _load_data, score_predictions
    from fraud_boosting import fit_boosting, predict_boosting

    base = ROOT / "outputs/optimization"
    spec_path = base / "cv_specs" / (args.candidate + ".json")
    if not spec_path.is_file():
        raise FileNotFoundError("Freeze a component's development-only specification first.")
    spec = json.loads(spec_path.read_text())
    output = base / "cv" / args.candidate / ("full" if args.fold == "full" else "fold_" + args.fold)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        print("Reusing completed fold", output, flush=True)
        return
    started = time.perf_counter()
    train, test, sample = _load_data(TrainConfig(ROOT / "data", output))
    labels = train["is_fraud"].to_numpy(dtype=np.int8)
    if args.fold == "full":
        fit_indices, validation_indices = np.arange(len(train)), None
    else:
        fold = int(args.fold)
        splits = list(StratifiedKFold(args.folds, shuffle=True, random_state=42).split(train, labels))
        fit_indices, validation_indices = splits[fold]
    print("FROZEN REAL COMPONENT", args.candidate, args.fold, "fit", len(fit_indices), flush=True)
    kind, params = spec["kind"], spec["params"]
    with threadpool_limits(limits=args.n_jobs):
        if kind == "sparse_additive":
            from fraud_sparse_additive import build_sparse_model
            model = build_sparse_model(**params)
            model.fit(train.iloc[fit_indices], labels[fit_indices])
            fit_info = {"training_rows": len(fit_indices)}
            predict = lambda frame: model.predict_proba(frame)[:, 1]
        elif kind == "spline_additive_logistic":
            from fraud_additive import build_additive_model
            accepted = {key: value for key, value in params.items() if key in {"n_knots", "C", "interactions", "seed", "max_iter"}}
            model = build_additive_model(**accepted)
            model.fit(train.iloc[fit_indices], labels[fit_indices])
            fit_info = {"training_rows": len(fit_indices)}
            predict = lambda frame: model.predict_proba(frame)[:, 1]
        else:
            model, fit_info = fit_boosting(kind, train.iloc[fit_indices], labels[fit_indices], params, args.n_jobs)
            predict = lambda frame: predict_boosting(kind, model, frame)
        metrics = None
        if validation_indices is not None:
            probabilities = np.asarray(predict(train.iloc[validation_indices]), dtype=float)
            metrics = score_predictions(labels[validation_indices], probabilities)
            pd.DataFrame({"id": train.iloc[validation_indices]["id"].to_numpy(),
                          "y_true": labels[validation_indices], "y_pred": probabilities}).to_csv(output / "validation_predictions.csv", index=False)
        test_prediction = np.asarray(predict(test), dtype=float)
    if not np.isfinite(test_prediction).all() or not ((test_prediction >= 0) & (test_prediction <= 1)).all():
        raise ValueError("Invalid test probabilities")
    mapping = pd.Series(test_prediction, index=test["id"])
    prediction_file = sample.copy()
    prediction_file["is_fraud"] = prediction_file["id"].map(mapping)
    prediction_file.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(model, output / "model.joblib", compress=3)
    record = {"candidate": args.candidate, "fold": args.fold, "folds": args.folds,
              "frozen_spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
              "cv_metrics": metrics, "fit_info": fit_info, "spec": spec,
              "total_seconds": time.perf_counter() - started,
              "paths": {"test_predictions": str(output / "test_predictions.csv"),
                        "model": str(output / "model.joblib")}}
    (output / "metrics.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
