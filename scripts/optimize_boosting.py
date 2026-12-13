"""Fit one new model using only the unchanged development selection split."""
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
    parser.add_argument("--kind", choices=["xgboost", "lightgbm", "rich_lightgbm", "rich_xgboost", "ebm"], required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--params", type=json.loads, default={})
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[name] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = "/tmp/fraud-mpl"
    sys.path.insert(0, str(ROOT / "src"))
    if Path("/tmp/fraud-competition-deps").is_dir():
        sys.path.insert(0, "/tmp/fraud-competition-deps")
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import TrainConfig, _load_data, score_predictions
    from fraud_boosting import fit_boosting, predict_boosting

    output = ROOT / "outputs/optimization/experiments" / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Completed candidate already exists; use a new name.")
    started = time.perf_counter()
    train, test, _ = _load_data(TrainConfig(ROOT / "data", output))
    labels = train["is_fraud"].to_numpy(dtype=np.int8)
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fit_ids, selection_ids = train_test_split(development, test_size=.2, stratify=labels[development], random_state=43)
    print("REAL MODEL", args.candidate, "fit", len(fit_ids), "selection", len(selection_ids), flush=True)
    with threadpool_limits(limits=args.n_jobs):
        model, fit_info = fit_boosting(args.kind, train.iloc[fit_ids], labels[fit_ids], args.params, args.n_jobs)
        prediction = predict_boosting(args.kind, model, train.iloc[selection_ids])
        test_prediction = predict_boosting(args.kind, model, test)
    pd.DataFrame({"id": train.iloc[selection_ids]["id"].to_numpy(), "y_true": labels[selection_ids], "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test["id"], "is_fraud": test_prediction}).to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(model, output / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "model": args.kind, "kind": args.kind,
              "selection_metrics": score_predictions(labels[selection_ids], prediction),
              "holdout_metrics": None, "config": {"model_params": args.params, "n_jobs": args.n_jobs,
              "seed": 42, "holdout_size": .2, "validation_size": .2, "feature_transform": None},
              "selection_id_hash": hashlib.sha256(train.iloc[selection_ids]["id"].to_numpy().tobytes()).hexdigest(),
              "fit_info": fit_info, "total_seconds": time.perf_counter() - started,
              "paths": {"selection_predictions": str(output / "selection_predictions.csv"),
                        "test_predictions": str(output / "test_predictions.csv"), "model": str(output / "model.joblib")}}
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
