"""Evaluate one shallow CatBoost candidate on the existing selection split.

Only the development training partition is fitted. The previously reported
outer holdout is never predicted or scored. Test predictions belong to this
development model and are saved for matched-model blending experiments.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, choices=(3, 4), default=4)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--l2-leaf-reg", type=float, default=10.0)
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--features", choices=("raw", "engineered"), default="raw")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.n_jobs < 1 or args.iterations < 1 or args.learning_rate <= 0 or args.l2_leaf_reg < 0:
        parser.error("Thread count/iterations/learning-rate must be positive and l2-leaf-reg non-negative.")
    output = (args.output_dir or ROOT / "outputs" / "optimization" / "experiments" / f"catboost_depth{args.depth}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / "metrics.json"
    if metrics_path.exists():
        raise FileExistsError(f"Refusing to overwrite a completed experiment: {metrics_path}")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    os.environ["MPLCONFIGDIR"] = str(output / ".mplconfig")
    os.environ["MPLBACKEND"] = "Agg"
    sys.path.insert(0, str(ROOT / "src"))
    dependencies = Path("/tmp/fraud-competition-deps")
    if dependencies.is_dir():
        sys.path.append(str(dependencies))

    import numpy as np
    import pandas as pd
    import catboost
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_features import add_features
    from fraud_pipeline import (TrainConfig, _check_probabilities, _fit_model,
                                _load_data, _write_predictions, score_predictions)

    started = time.perf_counter()
    params = {
        "depth": args.depth, "iterations": args.iterations,
        "learning_rate": args.learning_rate, "l2_leaf_reg": args.l2_leaf_reg,
        "grow_policy": "SymmetricTree", "loss_function": "Logloss", "eval_metric": "AUC",
    }
    config = TrainConfig(
        data_dir=args.data_dir.resolve(), output_dir=output, model="catboost",
        n_jobs=args.n_jobs, seed=args.seed, quick=False, evaluate_holdout=False,
        folds=0, feature_transform=add_features if args.features == "engineered" else None,
        model_params=params,
    )
    train, test, sample = _load_data(config)
    labels = train[config.target].to_numpy(dtype=np.int8)
    # Match fraud_pipeline's frozen seed-42 development/selection allocation.
    # Discard excluded indices immediately; no outer features are fitted/scored.
    development, _ = train_test_split(
        np.arange(len(train)), test_size=config.holdout_size, stratify=labels,
        random_state=config.seed,
    )
    fit_idx, selection_idx = train_test_split(
        development, test_size=config.validation_size, stratify=labels[development],
        random_state=config.seed + 1,
    )
    print(json.dumps({"candidate": output.name, "training_rows": len(fit_idx),
                      "selection_rows": len(selection_idx), "model_params": params}), flush=True)
    with threadpool_limits(limits=args.n_jobs):
        model, fit_info = _fit_model(train.iloc[fit_idx], labels[fit_idx], config)
        selection_predictions = model.predict_proba(train.iloc[selection_idx])
        test_predictions = model.predict_proba(test)
    metrics = score_predictions(labels[selection_idx], selection_predictions)
    selection_path = output / "selection_predictions.csv"
    _write_predictions(selection_path, train.iloc[selection_idx], labels[selection_idx], selection_predictions, config)
    mapping = pd.Series(test_predictions, index=test[config.id_column])
    predicted_test = sample.copy()
    predicted_test[config.target] = predicted_test[config.id_column].map(mapping)
    _check_probabilities(predicted_test[config.target], len(sample))
    test_path = output / "test_predictions.csv"
    predicted_test.to_csv(test_path, index=False)
    saved_test = pd.read_csv(test_path, dtype={config.id_column: sample[config.id_column].dtype})
    if list(saved_test.columns) != list(sample.columns) or not saved_test[config.id_column].equals(sample[config.id_column]):
        raise ValueError("Saved test predictions do not match sample submission IDs/order/columns.")
    _check_probabilities(saved_test[config.target], len(sample))
    result = {
        "model": "catboost", "candidate": output.name, "features": args.features,
        "seed": args.seed, "train_rows": len(train), "test_rows": len(test),
        "feature_count": len(model.preprocessor.columns_), "selection_metrics": metrics,
        "holdout_metrics": None, "cv_metrics": None,
        "fits": [{"split": "selection", **fit_info}],
        "config": {"folds": 0, "quick": False, "n_jobs": args.n_jobs,
                   "holdout_size": config.holdout_size, "validation_size": config.validation_size,
                   "evaluate_holdout": False, "model_params": params,
                   "feature_transform": getattr(config.feature_transform, "__name__", None)},
        "paths": {"metrics": str(metrics_path), "selection_predictions": str(selection_path),
                  "test_predictions": str(test_path)},
        "data_fingerprint": {name: file_hash(config.data_dir / name)
                             for name in ("train.csv", "test.csv", "sample_submission.csv")},
        "versions": {"catboost": catboost.__version__, "pandas": pd.__version__, "numpy": np.__version__},
        "total_seconds": round(time.perf_counter() - started, 3),
        "prediction_scope": "development training model only; selection for model choice; test probabilities for matched-model blending; no outer scoring",
    }
    del model
    metrics_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
