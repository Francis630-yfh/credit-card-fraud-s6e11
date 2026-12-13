"""Run a stronger CPU residual neural candidate on the fixed selection split."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--params", default="{}")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "round3")
    args = parser.parse_args()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(args.n_jobs)
    sys.path[:0] = [str(ROOT / "src"), "/tmp/fraud-competition-deps"]
    import joblib
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from fraud_neural_v2 import NeuralV2Config, fit_model
    from fraud_pipeline import TrainConfig, _load_data, score_predictions

    started = time.perf_counter()
    output = args.output_dir / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Candidate already completed; use a new name")
    train, test, _ = _load_data(TrainConfig(data_dir=ROOT / "data", output_dir=output))
    labels = train["is_fraud"].to_numpy(dtype=np.int8)
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fitting, selection = train_test_split(development, test_size=.2, stratify=labels[development], random_state=43)
    config = NeuralV2Config(**{**json.loads(args.params), "n_jobs": args.n_jobs})
    print(f"{args.candidate}: fit={len(fitting)}, selection={len(selection)}; outer not evaluated", flush=True)
    fitted = fit_model(train.iloc[fitting], labels[fitting], config)
    prediction = fitted.predict_proba(train.iloc[selection])
    scores = score_predictions(labels[selection], prediction)
    pd.DataFrame({"id": train.iloc[selection]["id"].to_numpy(), "y_true": labels[selection],
                  "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": fitted.predict_proba(test)}).to_csv(
        output / "test_predictions.csv", index=False)
    joblib.dump(fitted, output / "model.joblib", compress=3)
    result = {"candidate": args.candidate, "model": "pytorch_residual_spline_mlp",
        "seed": 42, "train_rows": len(train), "test_rows": len(test), "fit_rows": len(fitting),
        "selection_metrics": scores, "holdout_metrics": None, "cv_metrics": None,
        "params": asdict(config), "config": {**asdict(config), "holdout_size": .2, "validation_size": .2,
            "evaluate_holdout": False, "outer_seed": 42, "selection_seed": 43,
            "training_rows": len(fitting), "selection_rows": len(selection),
            "loss": "Unweighted BCEWithLogitsLoss; additive base frozen; no resampling", "device": "cpu"},
        "fits": [fitted.fit_info], "actual_epochs": fitted.fit_info["actual_epochs"],
        "selection_id_sha256": hashlib.sha256(train.iloc[selection]["id"].to_numpy(dtype=np.int64).tobytes()).hexdigest(),
        "total_seconds": round(time.perf_counter() - started, 3),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "paths": {"metrics": str(output / "metrics.json"), "selection_predictions": str(output / "selection_predictions.csv"),
                  "test_predictions": str(output / "test_predictions.csv"), "model": str(output / "model.joblib")}}
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"candidate": args.candidate, "selection_metrics": scores,
        "actual_epochs": result["actual_epochs"], "seconds": result["total_seconds"]}), flush=True)


if __name__ == "__main__":
    main()
