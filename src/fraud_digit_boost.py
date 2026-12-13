"""Shallow residual trees starting from a fold-fitted digit GLM's log odds.

Method reference: kabartay/playground-series-s6e11 (MIT). Every fitted object
here uses this run's labels and raw data; no public prediction is imported.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.special import expit


@dataclass
class FittedDigitBoost:
    base: object
    booster: object
    used_iterations: int

    def decision_function(self, frame):
        features = self.base.transform_features(frame)
        return (self.base.decision_function(frame)
                + self.booster.predict(features, num_iteration=self.used_iterations, raw_score=True))

    def predict_proba(self, frame):
        p = expit(self.decision_function(frame))
        return np.column_stack([1 - p, p])


def fit_digit_boost(frame, y, base_params, boost_params=None, iterations=1200, n_jobs=8, base=None):
    import lightgbm as lgb
    from fraud_digit import DigitGLM
    if base is None:
        base = DigitGLM(**{**base_params, "n_jobs": n_jobs}).fit(frame, y)
    features = base.training_features_
    if "id" in features or "is_fraud" in features:
        raise ValueError("ID or target entered digit features")
    params = dict(objective="binary", learning_rate=.03, num_leaves=4,
                  min_data_in_leaf=100, feature_fraction=.5,
                  bagging_fraction=.8, bagging_freq=1, lambda_l2=1.,
                  num_threads=n_jobs, seed=42, deterministic=True,
                  force_col_wise=True, verbosity=-1)
    params.update(boost_params or {})
    data = lgb.Dataset(features, label=np.asarray(y), init_score=base.training_logits_,
                       categorical_feature="auto", free_raw_data=True)
    booster = lgb.train(params, data, num_boost_round=iterations)
    return FittedDigitBoost(base, booster, iterations)
