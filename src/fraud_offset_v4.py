"""Alternative gradient boosters on independently cross-fitted digit GLM features."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.special import expit


@dataclass
class FittedOffsetBoost:
    base: object
    kind: str
    estimator: object
    used_iterations: int

    def decision_function(self, frame):
        features = self.base.transform_features(frame)
        offset = self.base.logistic_.decision_function(self.base.scaler_.transform(self.base._design(features)))
        if self.kind == "xgboost":
            return self.estimator.predict(features, output_margin=True, base_margin=offset,
                                          iteration_range=(0, self.used_iterations))
        if self.kind == "catboost":
            return offset + self.estimator.predict(features, prediction_type="RawFormulaVal", ntree_end=self.used_iterations)
        raise ValueError(self.kind)

    def predict_proba(self, frame):
        probability = expit(self.decision_function(frame))
        return np.column_stack([1 - probability, probability])


def fit_offset_v4(frame, labels, base, kind, params, iterations=1200, n_jobs=8):
    features = base.training_features_
    offset = base.training_logits_
    assert len(features) == len(labels) and "id" not in features and "is_fraud" not in features
    if kind == "xgboost":
        from xgboost import XGBClassifier
        defaults = dict(n_estimators=iterations, max_depth=3, learning_rate=.025,
                        min_child_weight=15, reg_lambda=10., reg_alpha=.1,
                        subsample=.9, colsample_bytree=.75, tree_method="hist",
                        objective="binary:logistic", enable_categorical=True,
                        max_cat_to_onehot=1, eval_metric="auc", n_jobs=n_jobs,
                        random_state=42)
        estimator = XGBClassifier(**{**defaults, **params, "n_estimators": iterations})
        estimator.fit(features, labels, base_margin=offset, verbose=False)
    elif kind == "catboost":
        from catboost import CatBoostClassifier, Pool
        categorical = [column for column in features if str(features[column].dtype) == "category"]
        defaults = dict(iterations=iterations, depth=3, learning_rate=.025,
                        l2_leaf_reg=10., loss_function="Logloss", random_seed=42,
                        thread_count=n_jobs, verbose=False, allow_writing_files=False,
                        task_type="CPU", bootstrap_type="Bernoulli", subsample=.9,
                        rsm=.75)
        estimator = CatBoostClassifier(**{**defaults, **params, "iterations": iterations})
        estimator.fit(Pool(features, label=labels, baseline=offset, cat_features=categorical))
    else:
        raise ValueError(kind)
    return FittedOffsetBoost(base, kind, estimator, iterations)
