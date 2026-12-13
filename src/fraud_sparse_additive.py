"""Training-fold spline effects plus sparse exact-value categorical effects.

Exact values are represented as strings without rounding.  Rare-category
grouping and spline knots are fitted on the supplied training fold only.
"""
from __future__ import annotations

import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from fraud_additive import AdditiveFeatureFrame, CONTINUOUS_COLUMNS, DISCRETE_COLUMNS


class SparseAdditiveFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, n_knots=8, min_frequency=5):
        self.n_knots = n_knots
        self.min_frequency = min_frequency

    def _exact(self, frame):
        required = list(CONTINUOUS_COLUMNS + DISCRETE_COLUMNS)
        missing = sorted(set(required) - set(frame.columns))
        if missing:
            raise ValueError(f"Missing official S6E11 fields: {missing}")
        # Only explicit official source columns are retained; id/target excluded.
        result = frame.loc[:, required].astype("string").fillna("__MISSING__")
        return result.astype(str)

    def fit(self, frame, y=None):
        self.row_features_ = AdditiveFeatureFrame(interactions=False)
        smooth_frame = self.row_features_.fit_transform(frame).loc[:, list(CONTINUOUS_COLUMNS)]
        self.smooth_ = Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("spline", SplineTransformer(n_knots=self.n_knots, degree=3, knots="quantile",
                include_bias=False, extrapolation="constant", sparse_output=True)),
            ("scale", StandardScaler(with_mean=False)),
        ])
        self.smooth_.fit(smooth_frame)
        self.exact_ = OneHotEncoder(handle_unknown="ignore", min_frequency=self.min_frequency,
                                   sparse_output=True, dtype=np.float64)
        self.exact_.fit(self._exact(frame))
        self.smooth_feature_count_ = self.smooth_.transform(smooth_frame.head(1)).shape[1]
        self.exact_feature_count_ = self.exact_.transform(self._exact(frame.head(1))).shape[1]
        self.n_output_features_ = self.smooth_feature_count_ + self.exact_feature_count_
        return self

    def transform(self, frame):
        smooth_frame = self.row_features_.transform(frame).loc[:, list(CONTINUOUS_COLUMNS)]
        smooth_values = self.smooth_.transform(smooth_frame)
        exact_values = self.exact_.transform(self._exact(frame))
        result = sparse.hstack([smooth_values, exact_values], format="csr", dtype=np.float64)
        if not np.isfinite(result.data).all():
            raise ValueError("Sparse additive features contain non-finite values")
        return result


def build_sparse_model(C=.03, n_knots=8, min_frequency=5, seed=42, max_iter=300, tol=1e-5):
    """Return an unfitted sklearn pipeline for independent train-fold CV fits."""
    return Pipeline([
        ("features", SparseAdditiveFeatures(n_knots=n_knots, min_frequency=min_frequency)),
        ("classifier", LogisticRegression(C=C, penalty="l2", solver="lbfgs", max_iter=max_iter,
                                          tol=tol, random_state=seed)),
    ])
