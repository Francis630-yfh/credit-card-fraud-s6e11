"""Train one CPU neural candidate on the fixed development selection split."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "optimization" / "experiments")
    parser.add_argument("--candidate", default="neural_quantile_64_32")
    parser.add_argument("--numeric-transform", choices=("quantile", "signed_log"), default="quantile")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4096)
    args = parser.parse_args(argv)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.model_selection import train_test_split
    from fraud_neural import NeuralConfig, fit_model, predict_model
    from fraud_pipeline import TrainConfig, _load_data, score_predictions
    output = args.output_dir / args.candidate
    output.mkdir(parents=True, exist_ok=True)
    if (output / "metrics.json").exists():
        raise FileExistsError("Candidate already completed; use a different candidate name")
    started = time.perf_counter()
    train, test, _ = _load_data(TrainConfig(data_dir=args.data_dir, output_dir=output))
    labels = train["is_fraud"].to_numpy(dtype=np.int8)
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fitting, selection = train_test_split(development, test_size=.2, stratify=labels[development], random_state=43)
    print(f"{args.candidate}: fit={len(fitting)}, selection={len(selection)}; outer is not evaluated", flush=True)
    config = NeuralConfig(numeric_transform=args.numeric_transform, max_epochs=args.epochs,
                          n_jobs=args.n_jobs, batch_size=args.batch_size)
    fitted = fit_model(train.iloc[fitting], labels[fitting], config)
    prediction = predict_model(fitted, train.iloc[selection])
    selection_metrics = score_predictions(labels[selection], prediction)
    pd.DataFrame({"id": train.iloc[selection]["id"].to_numpy(), "y_true": labels[selection],
                  "y_pred": prediction}).to_csv(output / "selection_predictions.csv", index=False)
    pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": predict_model(fitted, test)}).to_csv(output / "test_predictions.csv", index=False)
    result = {"candidate": args.candidate, "model": "pytorch_mlp", "features": "raw_preprocessed",
        "seed": 42, "train_rows": len(train), "test_rows": len(test), "feature_count": len(fitted.preprocessor.columns_),
        "selection_metrics": selection_metrics, "holdout_metrics": None, "cv_metrics": None,
        "config": {**asdict(config), "holdout_size": .2, "validation_size": .2,
                   "evaluate_holdout": False, "outer_seed": 42, "selection_seed": 43,
                   "training_rows": len(fitting), "selection_rows": len(selection),
                   "loss": "BCEWithLogitsLoss without class reweighting/resampling", "device": "cpu"},
        "fits": [fitted.fit_info], "total_seconds": round(time.perf_counter() - started, 3),
        "versions": {"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "paths": {"metrics": str(output / "metrics.json"), "selection_predictions": str(output / "selection_predictions.csv"),
                  "test_predictions": str(output / "test_predictions.csv")}}
    (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"candidate": args.candidate, "selection_metrics": selection_metrics,
                      "best_epoch": fitted.fit_info["best_epoch"], "seconds": result["total_seconds"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
