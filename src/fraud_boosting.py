"""Additional independently trained models for the second optimization round."""
from __future__ import annotations

import numpy as np
import pandas as pd

from fraud_pipeline import TrainConfig, _fit_model


def ebm_frame(frame):
    result = frame.drop(columns=["id", "is_fraud"], errors="ignore").copy()
    for column in result:
        if pd.api.types.is_bool_dtype(result[column]):
            result[column] = result[column].astype("int8")
        elif pd.api.types.is_numeric_dtype(result[column]):
            result[column] = result[column].astype("float64").replace([np.inf, -np.inf], np.nan)
        else:
            result[column] = result[column].astype("string").fillna("__MISSING__").astype(object)
    return result


def fit_boosting(kind, frame, labels, params, n_jobs=8, seed=42):
    if kind == "ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        defaults = dict(interactions=0, outer_bags=4, inner_bags=0,
                        max_bins=256, max_rounds=1800, learning_rate=.03,
                        min_samples_leaf=20, reg_lambda=2.0,
                        early_stopping_rounds=100, n_jobs=n_jobs, random_state=seed)
        model = ExplainableBoostingClassifier(**{**defaults, **params})
        model.fit(ebm_frame(frame), labels)
        return model, {"training_rows": len(frame), "best_iteration": None,
                       "breakpoint_iteration": np.asarray(model.best_iteration_).tolist()}
    feature_transform = None
    if kind.startswith("rich_"):
        from fraud_rich_features import add_rich_features
        feature_transform = add_rich_features
        kind = kind.removeprefix("rich_")
    config = TrainConfig(data_dir="data", output_dir="unused", model=kind,
                         model_params=params, n_jobs=n_jobs, seed=seed,
                         evaluate_holdout=False, feature_transform=feature_transform)
    return _fit_model(frame, np.asarray(labels), config)


def predict_boosting(kind, model, frame):
    if kind == "ebm":
        return np.asarray(model.predict_proba(ebm_frame(frame))[:, 1], dtype=float)
    return np.asarray(model.predict_proba(frame), dtype=float)
