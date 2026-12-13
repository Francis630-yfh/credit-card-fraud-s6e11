"""A fixed-budget additive EBM correcting a fitted digit GLM's log odds.

The initial score is a GLM margin computed from internally cross-fitted target
features. GLM coefficients themselves use all fit labels; these margins are not
independent validation predictions. EBM has no internal holdout or early stop.
At inference its init_score receives the GLM logit exactly once.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from fraud_digit import NUMERIC, FLAGS


def numeric_frame(features, columns):
    result = features.loc[:, list(columns)].astype("float64")
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("EBM input contains a non-finite number")
    if {"id", "is_fraud"} & set(result.columns):
        raise ValueError("ID/target entered EBM features")
    return result


@dataclass
class FittedEBMOffset:
    base: object
    estimator: object
    columns: tuple[str, ...]

    def _features_and_offset(self, frame):
        features = self.base.transform_features(frame)
        with threadpool_limits(limits=self.base.n_jobs):
            offset = self.base.logistic_.decision_function(
                self.base.scaler_.transform(self.base._design(features)))
        return numeric_frame(features, self.columns), offset

    def decision_function(self, frame):
        features, offset = self._features_and_offset(frame)
        # interpret includes init_score in the returned margin. No second add.
        return self.estimator.decision_function(features, init_score=offset)

    def predict_proba(self, frame):
        features, offset = self._features_and_offset(frame)
        return self.estimator.predict_proba(features, init_score=offset)


def fit_ebm_offset(base, labels, params=None, n_jobs=8):
    from interpret.glassbox import ExplainableBoostingClassifier
    target_columns = [c for c in base.te_columns_ if c.startswith("te_m20_")]
    if not target_columns:
        raise ValueError("Fixed EBM design requires m20 target-encoding columns")
    columns = tuple([*NUMERIC, *FLAGS, *target_columns])
    features = numeric_frame(base.training_features_, columns)
    labels = np.asarray(labels, dtype="int8")
    if len(features) != len(labels) or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Matching binary fit labels required")
    offset = np.array(base.training_logits_, dtype="float64", copy=True)
    if len(offset) != len(labels) or not np.isfinite(offset).all():
        raise ValueError("Missing or invalid cached GLM training margins")
    fixed = dict(interactions=0, max_bins=128, max_rounds=1000,
                 learning_rate=.01, outer_bags=1, inner_bags=0,
                 min_samples_leaf=100, validation_size=0,
                 early_stopping_rounds=0, n_jobs=n_jobs, random_state=42)
    fixed.update(params or {})
    if fixed["validation_size"] != 0 or fixed["early_stopping_rounds"] != 0:
        raise ValueError("This experiment uses no internal validation or stopping")
    estimator = ExplainableBoostingClassifier(**fixed)
    estimator.fit(features, labels, init_score=offset)
    if estimator.link_ != "logit":
        raise ValueError("GLM margin offset requires the binary logit link")
    return FittedEBMOffset(base, estimator, columns)
