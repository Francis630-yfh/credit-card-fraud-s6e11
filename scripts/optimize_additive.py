"""Bounded selection-only additive-model experiment; never evaluate outer data."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path


def id_hash(ids):
    import numpy as np
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs/optimization")
    parser.add_argument("--n-jobs", type=int, default=8)
    args = parser.parse_args()
    for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[variable] = str(args.n_jobs)
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import roc_auc_score, average_precision_score, log_loss
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from fraud_additive import build_additive_model, ADDITIVE_FEATURE_DESCRIPTIONS

    train = pd.read_csv(Path(args.data_dir) / "train.csv")
    test = pd.read_csv(Path(args.data_dir) / "test.csv")
    train_rows = len(train)
    y = train.is_fraud.to_numpy(dtype=np.int8)
    development, unused_outer = train_test_split(np.arange(len(train)), test_size=.2, stratify=y, random_state=42)
    fit_indices, selection_indices = train_test_split(development, test_size=.2, stratify=y[development], random_state=43)
    # No outer rows or labels are passed to any model, transform, or scorer.
    fit_frame, selection_frame = train.iloc[fit_indices], train.iloc[selection_indices]
    fit_y, selection_y = y[fit_indices], y[selection_indices]
    del train, development, unused_outer, y
    split_record = {
        "seed": 42, "selection_split_seed": 43, "holdout_size": .2, "validation_size": .2,
        "training_rows": len(fit_indices), "selection_rows": len(selection_indices),
        "fit_row_id_sha256": id_hash(fit_frame.id), "selection_row_id_sha256": id_hash(selection_frame.id),
        "row_id_hash_method": "sha256 of ordered little-endian int64 id bytes",
        "outer_evaluated": False,
    }
    candidates = [
        ("additive_k5_c01", {"n_knots": 5, "C": .1, "interactions": False}),
        ("additive_k8_c01", {"n_knots": 8, "C": .1, "interactions": False}),
        ("additive_k8_c1", {"n_knots": 8, "C": 1., "interactions": False}),
        ("additive_k8_c01_interactions", {"n_knots": 8, "C": .1, "interactions": True}),
    ]
    for name, params in candidates:
        output = Path(args.output_dir) / "experiments" / name
        output.mkdir(parents=True, exist_ok=True)
        if (output / "metrics.json").exists():
            print(f"Skipping completed candidate {name}", flush=True)
            continue
        started = time.perf_counter()
        print(f"Starting {name}, fit={len(fit_indices):,}, selection={len(selection_indices):,}", flush=True)
        model = build_additive_model(**params, seed=42)
        with threadpool_limits(limits=args.n_jobs), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(fit_frame, fit_y)
            probability = model.predict_proba(selection_frame)[:, 1]
            test_probability = model.predict_proba(test)[:, 1]
        for predictions in (probability, test_probability):
            if not np.isfinite(predictions).all() or ((predictions < 0) | (predictions > 1)).any():
                raise ValueError("Invalid predicted probabilities")
        pd.DataFrame({"id": selection_frame.id.to_numpy(), "y_true": selection_y,
                      "y_pred": probability}).to_csv(output / "selection_predictions.csv", index=False)
        pd.DataFrame({"id": test.id.to_numpy(), "is_fraud": test_probability}).to_csv(output / "test_predictions.csv", index=False)
        names = model.named_steps["prepare"].get_feature_names_out()
        coefficient = model.named_steps["classifier"].coef_[0]
        pd.DataFrame({"basis_or_category": names, "standardized_log_odds_coefficient": coefficient}).to_csv(output / "coefficients.csv", index=False)
        result = {
            "candidate": name, "model": "spline_additive_logistic", "features": "additive",
            "seed": 42, "train_rows": train_rows, "test_rows": len(test),
            "params": {**params, "degree": 3, "knots": "quantile", "max_iter": 750, "tol": 1e-7},
            "config": {"evaluate_holdout": False, "holdout_size": .2, "validation_size": .2,
                       "n_jobs": args.n_jobs, "feature_transform": "AdditiveFeatureFrame"},
            "split": split_record, "holdout_metrics": None, "cv_metrics": None,
            "selection_metrics": {"roc_auc": float(roc_auc_score(selection_y, probability)),
                "average_precision": float(average_precision_score(selection_y, probability)),
                "log_loss": float(log_loss(selection_y, probability)), "rows": len(selection_y),
                "positive_rate": float(selection_y.mean())},
            "basis_features": len(names), "solver_iterations": model.named_steps["classifier"].n_iter_.tolist(),
            "warnings": [str(w.message) for w in caught],
            "feature_descriptions": ADDITIVE_FEATURE_DESCRIPTIONS,
            "total_seconds": round(time.perf_counter() - started, 3),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
            "paths": {"selection_predictions": str(output / "selection_predictions.csv"),
                      "test_predictions": str(output / "test_predictions.csv")},
        }
        (output / "metrics.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(json.dumps({"candidate": name, "metrics": result["selection_metrics"],
                          "seconds": result["total_seconds"], "warnings": result["warnings"]}, ensure_ascii=False), flush=True)
        del model


if __name__ == "__main__":
    main()
