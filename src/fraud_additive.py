"""Interpretable nonlinear additive fraud classifier with fold-local fitting.

The log odds are a sum of univariate cubic spline effects, category effects,
and, optionally, three explicit row-wise financial/risk interactions. No target
statistics, identifiers, outside data, or aggregate encodings are used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler


CONTINUOUS_COLUMNS = (
    "amount_usd", "hours_since_last_txn", "distance_from_home_km", "card_age_months",
    "customer_age", "account_balance_usd", "velocity_score", "merchant_risk_score",
)
DISCRETE_COLUMNS = (
    "txn_count_last_24h", "cvv_retry_count", "time_of_day_hour", "day_of_week", "prior_disputes",
    "merchant_category", "card_type", "auth_method", "channel", "device_type",
    "is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
    "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
)
RISK_FLAGS = DISCRETE_COLUMNS[-6:]
ADDITIVE_FEATURE_DESCRIPTIONS = {
    "continuous": "Cubic B-splines with training-fold quantile knots; one additive effect per continuous field.",
    "log_inputs": ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"],
    "categorical": "One-hot effects for original low-cardinality categories, integer counts, hour, weekday and booleans.",
    "amount_balance_exposure": "log1p(amount_usd / account_balance_usd); zero balance becomes missing.",
    "amount_merchant_exposure": "log1p(amount_usd) * merchant_risk_score / 100; within-row interaction.",
    "risk_flags_count": "Count of six supplied Boolean indicators; not a fraud probability or equal-weight risk claim.",
}


class AdditiveFeatureFrame(BaseEstimator, TransformerMixin):
    """Stateless row features; ignore id and is_fraud even if supplied."""

    def __init__(self, interactions=False):
        self.interactions = interactions

    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        required = list(CONTINUOUS_COLUMNS + DISCRETE_COLUMNS)
        missing = sorted(set(required) - set(X.columns))
        if missing:
            raise ValueError(f"Missing official S6E11 features: {missing}")
        result = X.loc[:, required].copy()
        for column in CONTINUOUS_COLUMNS:
            result[column] = pd.to_numeric(result[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        amount = result["amount_usd"]
        balance = result["account_balance_usd"]
        if self.interactions:
            ratio = amount / balance.where(balance.gt(0))
            result["amount_balance_exposure"] = np.log1p(ratio.where(ratio.ge(0)))
            result["amount_merchant_exposure"] = np.log1p(amount.where(amount.ge(0))) * result["merchant_risk_score"] / 100
            flags = pd.DataFrame({c: pd.to_numeric(X[c], errors="coerce") for c in RISK_FLAGS}, index=X.index)
            flags = flags.where(flags.isin([0, 1]))
            result["risk_flags_count"] = flags.sum(axis=1, min_count=len(RISK_FLAGS)).astype("string").fillna("__MISSING__")
        for column in ADDITIVE_FEATURE_DESCRIPTIONS["log_inputs"]:
            values = result[column]
            result[column] = np.log1p(values.where(values.ge(0)))
        for column in DISCRETE_COLUMNS:
            result[column] = result[column].astype("string").fillna("__MISSING__").astype(str)
        return result.replace([np.inf, -np.inf], np.nan)


def build_additive_model(n_knots=8, C=0.1, interactions=False, seed=42, max_iter=750):
    """Return an unfitted sklearn Pipeline; fit only on the desired training fold.

    Standard sklearn ``fit(X, y)`` / ``predict_proba(X)[:, 1]`` interfaces permit
    independent CV and probability blending without access to selection labels.
    Numeric outputs are dense; all learned components remain inside the pipeline.
    """
    continuous = list(CONTINUOUS_COLUMNS)
    discrete = list(DISCRETE_COLUMNS)
    if interactions:
        continuous += ["amount_balance_exposure", "amount_merchant_exposure"]
        discrete += ["risk_flags_count"]
    smooth = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("spline", SplineTransformer(n_knots=n_knots, degree=3, knots="quantile",
                                    include_bias=False, extrapolation="constant")),
    ])
    prepare = ColumnTransformer([
        ("smooth", smooth, continuous),
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64), discrete),
    ], sparse_threshold=0)
    return Pipeline([
        ("row_features", AdditiveFeatureFrame(interactions=interactions)),
        ("prepare", prepare),
        ("scale", StandardScaler()),
        ("classifier", LogisticRegression(C=C, solver="lbfgs", max_iter=max_iter,
                                           tol=1e-7, random_state=seed)),
    ])
