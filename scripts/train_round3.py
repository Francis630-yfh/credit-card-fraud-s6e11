"""Controlled third-round candidate fit, without rescoring the old outer split."""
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
    parser.add_argument("--kind", choices=["ebm", "lightgbm", "xgboost", "catboost"], required=True)
    parser.add_argument("--params", type=json.loads, required=True)
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for key in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[key] = str(args.n_jobs)
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import TrainConfig, _load_data, score_predictions
    from fraud_boosting import fit_boosting, predict_boosting
    output = ROOT / "outputs/round3/experiments" / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").is_file():
        raise FileExistsError("Completed candidate exists; choose a new name")
    train, test, sample = _load_data(TrainConfig(ROOT / "data", output))
    y = train.is_fraud.to_numpy(dtype=np.int8)
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=y, random_state=42)
    fit, selection = train_test_split(development, test_size=.2, stratify=y[development], random_state=43)
    start = time.perf_counter()
    print("REAL candidate", args.candidate, "fit", len(fit), "selection", len(selection), flush=True)
    with threadpool_limits(limits=args.n_jobs):
        model, info = fit_boosting(args.kind, train.iloc[fit], y[fit], args.params, args.n_jobs)
        p = predict_boosting(args.kind, model, train.iloc[selection])
        pt = predict_boosting(args.kind, model, test)
    pd.DataFrame({"id": train.iloc[selection].id, "y_true": y[selection], "y_pred": p}).to_csv(output / "selection_predictions.csv", index=False)
    submission = sample.copy()
    mapping = pd.Series(pt, index=test.id)
    submission.is_fraud = submission.id.map(mapping)
    assert submission.notna().all().all()
    submission.to_csv(output / "test_predictions.csv", index=False)
    joblib.dump(model, output / "model.joblib", compress=3)
    record = {"candidate": args.candidate, "kind": args.kind, "params": args.params,
              "selection_metrics": score_predictions(y[selection], p), "holdout_metrics": None,
              "fit_info": info, "seconds": time.perf_counter() - start,
              "selection_id_hash": hashlib.sha256(train.iloc[selection].id.to_numpy().tobytes()).hexdigest(),
              "evaluation_note": "Repeated development diagnostic for selection; no old outer evaluation"}
    (output / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    print(json.dumps(record, indent=2), flush=True)


if __name__ == "__main__":
    main()
