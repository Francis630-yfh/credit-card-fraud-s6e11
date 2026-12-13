"""Bounded exact-value/spline experiments on selection data; outer is unused."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "optimization")
    parser.add_argument("--n-jobs", type=int, default=8)
    parser.add_argument("--only-first", action="store_true")
    args = parser.parse_args(argv)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(args.n_jobs)
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd
    import scipy
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_pipeline import TrainConfig, _load_data, score_predictions
    from fraud_sparse_additive import build_sparse_model

    train, test, _ = _load_data(TrainConfig(data_dir=args.data_dir, output_dir=args.output_dir))
    labels = train["is_fraud"].to_numpy(dtype=np.int8)
    development, _ = train_test_split(np.arange(len(train)), test_size=.2, stratify=labels, random_state=42)
    fitting, selection = train_test_split(development, test_size=.2, stratify=labels[development], random_state=43)
    fit_frame, selection_frame = train.iloc[fitting], train.iloc[selection]
    fit_y, selection_y = labels[fitting], labels[selection]
    train_rows, test_rows = len(train), len(test)
    del train, labels, development
    split = {"seed": 42, "selection_split_seed": 43, "holdout_size": .2, "validation_size": .2,
             "training_rows": len(fitting), "selection_rows": len(selection), "outer_evaluated": False,
             "fit_row_id_sha256": hashlib.sha256(np.asarray(fit_frame["id"], dtype="<i8").tobytes()).hexdigest(),
             "selection_row_id_sha256": hashlib.sha256(np.asarray(selection_frame["id"], dtype="<i8").tobytes()).hexdigest()}
    preprocessing_started = time.perf_counter()
    prepare = build_sparse_model().named_steps["features"]
    print(f"Sparse preprocessing: fit={len(fitting)}, selection={len(selection)}; outer unused", flush=True)
    with threadpool_limits(limits=args.n_jobs):
        fit_matrix = prepare.fit_transform(fit_frame)
        selection_matrix = prepare.transform(selection_frame)
        test_matrix = prepare.transform(test)
    preparation_seconds = round(time.perf_counter() - preprocessing_started, 3)
    print(f"CSR shape={fit_matrix.shape}, nnz={fit_matrix.nnz}, preparation={preparation_seconds:.1f}s", flush=True)
    for C in ([.03] if args.only_first else [.03, .3]):
        name = "sparse_exact_spline_c003" if C == .03 else "sparse_exact_spline_c03"
        output = args.output_dir / "experiments" / name
        output.mkdir(parents=True, exist_ok=True)
        if (output / "metrics.json").exists():
            print(f"Skip completed {name}", flush=True)
            continue
        started = time.perf_counter()
        model = build_sparse_model(C=C)
        classifier = model.named_steps["classifier"]
        print(f"Starting {name}: lbfgs, C={C}, max_iter=300", flush=True)
        with threadpool_limits(limits=args.n_jobs), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            classifier.fit(fit_matrix, fit_y)
            selection_probability = classifier.predict_proba(selection_matrix)[:, 1]
            test_probability = classifier.predict_proba(test_matrix)[:, 1]
        warning_records = [str(item.message) for item in caught]
        for values in (selection_probability, test_probability):
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError("Invalid sparse-model probability")
        pd.DataFrame({"id": selection_frame["id"].to_numpy(), "y_true": selection_y,
                      "y_pred": selection_probability}).to_csv(output / "selection_predictions.csv", index=False)
        pd.DataFrame({"id": test["id"].to_numpy(), "is_fraud": test_probability}).to_csv(output / "test_predictions.csv", index=False)
        result = {"candidate": name, "model": "sparse_exact_spline_logistic", "features": "spline_plus_exact_value_ohe",
            "seed": 42, "train_rows": train_rows, "test_rows": test_rows, "feature_count": 24,
            "basis_features": int(fit_matrix.shape[1]), "matrix_nnz": int(fit_matrix.nnz),
            "params": {"C": C, "n_knots": 8, "min_frequency": 5, "seed": 42, "max_iter": 300, "tol": 1e-5},
            "config": {"evaluate_holdout": False, "holdout_size": .2, "validation_size": .2,
                       "n_jobs": args.n_jobs, "feature_transform": "SparseAdditiveFeatures", "solver": "lbfgs",
                       "penalty": "l2", "exact_value_columns": 24, "continuous_spline_columns": 8,
                       "exact_value_rounding": None, "unknown_categories": "ignore",
                       "spline_scaling": "StandardScaler(with_mean=False), training-fold fit"},
            "split": split, "holdout_metrics": None, "cv_metrics": None,
            "selection_metrics": score_predictions(selection_y, selection_probability),
            "solver_iterations": classifier.n_iter_.tolist(), "warnings": warning_records,
            "preprocessing_seconds": preparation_seconds,
            "fit_predict_seconds": round(time.perf_counter() - started, 3),
            "total_seconds": round(preparation_seconds + time.perf_counter() - started, 3),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "scipy": scipy.__version__},
            "paths": {"metrics": str(output / "metrics.json"), "selection_predictions": str(output / "selection_predictions.csv"),
                      "test_predictions": str(output / "test_predictions.csv")}}
        (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"candidate": name, "metrics": result["selection_metrics"], "solver_iterations": result["solver_iterations"],
                          "seconds": result["fit_predict_seconds"], "warnings": warning_records}, ensure_ascii=False), flush=True)
        # Bound this branch: do not start a second long optimization.
        if result["fit_predict_seconds"] > 300:
            print("First fit exceeded five minutes; stopping the bounded sparse experiment.", flush=True)
            break


if __name__ == "__main__":
    main()
