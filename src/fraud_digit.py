"""Fold-local digit keys, cross-fitted target encodings and an additive fraud model.

The feature hypothesis was informed by the public MIT-licensed project
https://github.com/kabartay/playground-series-s6e11 at commit
7e7e6be6a4c9d82e51b32d3dbe2f73a0d1a6ce9b. Its source and licence are retained in
outputs/round3/references/kabartay_s6e11. This implementation learns every
vocabulary, quantile edge and frequency from its own fit rows. It does not use
the original dataset, public predictions or validation labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer, StandardScaler, TargetEncoder
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

NUMERIC = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km", "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count", "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score", "prior_disputes"]
CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
FLAGS = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
RAW = NUMERIC + CATEGORICAL + FLAGS
DIGIT_COLUMNS = ["merchant_risk_score", "velocity_score", "hours_since_last_txn", "amount_usd", "distance_from_home_km", "account_balance_usd"]
CONTINUOUS = ["amount_usd", "hours_since_last_txn", "distance_from_home_km", "account_balance_usd"]
JOINTS = [("category_risk", "merchant_category", "merchant_risk_score"), ("foreign_ip", "is_foreign_transaction", "ip_country_mismatch"), ("category_amount", "merchant_category", "q:amount_usd"), ("txn_velocity", "txn_count_last_24h", "q:velocity_score"), ("category_age", "merchant_category", "customer_age"), ("amount_risk", "q:amount_usd", "q:merchant_risk_score"), ("hours_velocity", "q:hours_since_last_txn", "q:velocity_score"), ("age_risk", "customer_age", "q:merchant_risk_score")]


def _frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(RAW) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing model columns: {sorted(missing)}")
    out = frame[RAW].reset_index(drop=True).copy()
    for col in NUMERIC:
        out[col] = pd.to_numeric(out[col], errors="raise").astype("float64")
        if not np.isfinite(out[col].to_numpy()).all():
            raise ValueError(f"Non-finite model values in {col}")
    for col in FLAGS:
        values = out[col].astype(str).str.lower().map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0})
        if values.isna().any():
            raise ValueError(f"Invalid flag values in {col}")
        out[col] = values.astype("int8")
    for col in CATEGORICAL:
        out[col] = out[col].astype(str).fillna("__missing__")
    return out


class DigitKeyTransformer(TransformerMixin, BaseEstimator):
    """Deterministic numeric keys with a vocabulary fitted on training rows only."""

    def __init__(self, full_keys: bool = True, joint: bool = False):
        self.full_keys = full_keys
        self.joint = joint

    def _keys(self, data: pd.DataFrame) -> dict[str, np.ndarray]:
        keys = {f"exact_{c}": data[c].to_numpy() for c in RAW}
        for col in CONTINUOUS:
            x = data[col].to_numpy()
            keys[f"round_{col}"] = np.rint(x).astype("int64")
            keys[f"round10_{col}"] = np.rint(x / 10).astype("int64")
        for col in ("merchant_risk_score", "velocity_score"):
            keys[f"round_{col}"] = np.rint(data[col].to_numpy()).astype("int64")
        for col in DIGIT_COLUMNS:
            x = data[col].to_numpy()
            keys[f"end_{col}"] = np.rint(x * 100).astype("int64") % 100
            if self.full_keys:
                text = data[col].astype(str)
                significant = text.str.replace(".", "", regex=False).str.lstrip("0-")
                keys[f"floor_{col}"] = np.floor(x).astype("int64")
                keys[f"tens_{col}"] = np.floor(x / 10).astype("int64")
                keys[f"tenths_{col}"] = np.floor(x * 10 + 1e-6).astype("int64")
                keys[f"lead1_{col}"] = significant.str[:1].to_numpy()
                keys[f"lead2_{col}"] = significant.str[:2].to_numpy()
                keys[f"length_{col}"] = text.str.len().to_numpy()
        if self.joint:
            def part(col):
                if col.startswith("q:"):
                    raw = col[2:]
                    return pd.Series(np.searchsorted(self.quantile_edges_[raw], data[raw].to_numpy(), side="right")).astype(str)
                return data[col].astype(str)
            for name, a, b in JOINTS:
                keys[f"joint_{name}"] = (part(a) + "|" + part(b)).to_numpy()
        return keys

    def fit(self, X: pd.DataFrame, y=None):
        data = _frame(X)
        quantile_columns = {c[2:] for _, a, b in JOINTS for c in (a, b) if c.startswith("q:")}
        self.quantile_edges_ = {c: np.unique(np.quantile(data[c], np.arange(1, 10) / 10)) for c in quantile_columns}
        keys = self._keys(data)
        self.vocabularies_, self.counts_ = {}, {}
        for name, values in keys.items():
            codes, uniques = pd.factorize(values, sort=False)
            if name.startswith("exact_") and len(uniques) > len(data) // 2:
                continue
            self.vocabularies_[name] = pd.Index(uniques)
            self.counts_[name] = np.bincount(codes, minlength=len(uniques))
        self.feature_names_out_ = np.asarray(list(self.vocabularies_), dtype=object)
        self.n_features_in_ = len(RAW)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "vocabularies_")
        keys = self._keys(_frame(X))
        return pd.DataFrame({name: vocab.get_indexer(keys[name]).astype("int32") for name, vocab in self.vocabularies_.items()})

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "feature_names_out_")
        return self.feature_names_out_.copy()

    def log_counts(self, keys: pd.DataFrame) -> pd.DataFrame:
        result = {}
        for name in self.feature_names_out_:
            code = keys[name].to_numpy()
            values = np.zeros(len(code), dtype="float32")
            known = code >= 0
            values[known] = np.log1p(self.counts_[name][code[known]])
            result[f"count_{name}"] = values
        return pd.DataFrame(result)


class DigitGLM(ClassifierMixin, BaseEstimator):
    """Cross-fitted digit target encodings followed by regularised logistic splines."""

    def __init__(self, full_keys=True, smooths=(20.0,), splines=8, C=0.01, joint=False, key_counts=False, te_cv=5, random_state=42, n_jobs=8, max_iter=2000):
        self.full_keys = full_keys
        self.smooths = smooths
        self.splines = splines
        self.C = C
        self.joint = joint
        self.key_counts = key_counts
        self.te_cv = te_cv
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.max_iter = max_iter

    def _base_features(self, data, keys):
        raw = data.copy()
        for col in CATEGORICAL:
            raw[col] = pd.Categorical(raw[col], categories=self.category_levels_[col])
        for col in DIGIT_COLUMNS:
            cents = np.rint(data[col].to_numpy() * 100).astype("int64")
            raw[f"digit1_{col}"] = ((cents // 10) % 10).astype("int8")
            raw[f"digit2_{col}"] = (cents % 10).astype("int8")
        if self.key_counts:
            raw = pd.concat([raw, self.key_transformer_.log_counts(keys)], axis=1)
        return raw

    def _design(self, features):
        rates = np.clip(features[self.te_columns_].to_numpy(dtype="float64"), 1e-5, 1 - 1e-5)
        parts = [np.log(rates / (1 - rates)), self.one_hot_.transform(features[CATEGORICAL].astype(str)), features[FLAGS].to_numpy(dtype="float64")]
        if self.count_columns_:
            parts.append(features[self.count_columns_].to_numpy(dtype="float64"))
        if self.splines:
            parts.append(self.spline_.transform(self.quantile_.transform(features[NUMERIC].to_numpy(dtype="float64"))))
        return np.hstack(parts)

    def fit(self, X: pd.DataFrame, y):
        data = _frame(X)
        labels = np.asarray(y, dtype="int8")
        if len(data) != len(labels) or set(np.unique(labels)) != {0, 1}:
            raise ValueError("DigitGLM requires matching rows and binary 0/1 labels")
        self.classes_ = np.asarray([0, 1], dtype="int8")
        self.n_features_in_ = len(RAW)
        self.category_levels_ = {col: sorted(data[col].unique()) for col in CATEGORICAL}
        self.key_transformer_ = DigitKeyTransformer(self.full_keys, self.joint).fit(data)
        keys = self.key_transformer_.transform(data)
        self.target_encoders_, self.te_columns_ = [], []
        blocks = [self._base_features(data, keys)]
        for smooth in self.smooths:
            encoder = TargetEncoder(target_type="binary", smooth=float(smooth), cv=self.te_cv, shuffle=True, random_state=self.random_state)
            # fit_transform performs inner cross-fitting; fit(...).transform(...) is not equivalent.
            rates = encoder.fit_transform(keys, labels).astype("float32")
            names = [f"te_m{float(smooth):g}_{col}" for col in keys.columns]
            self.target_encoders_.append(encoder)
            self.te_columns_.extend(names)
            blocks.append(pd.DataFrame(rates, columns=names))
        features = pd.concat(blocks, axis=1)
        self.tree_columns_ = list(features.columns)
        self.count_columns_ = [col for col in features if col.startswith("count_")]
        self.one_hot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype="float64").fit(data[CATEGORICAL])
        if self.splines:
            self.quantile_ = QuantileTransformer(n_quantiles=min(1000, len(data)), subsample=min(200_000, len(data)), random_state=self.random_state)
            quantiles = self.quantile_.fit_transform(data[NUMERIC].to_numpy(dtype="float64"))
            self.spline_ = SplineTransformer(n_knots=self.splines, degree=3).fit(quantiles)
        design = self._design(features)
        self.scaler_ = StandardScaler().fit(design)
        self.logistic_ = LogisticRegression(C=self.C, solver="lbfgs", tol=1e-4, max_iter=self.max_iter)
        with threadpool_limits(limits=self.n_jobs):
            self.logistic_.fit(self.scaler_.transform(design), labels)
            self.training_logits_ = self.logistic_.decision_function(self.scaler_.transform(design))
        self.training_features_ = features
        self.fit_info_ = {"rows": len(data), "keys": len(keys.columns), "target_encoded_features": len(self.te_columns_), "design_features": design.shape[1], "solver_iterations": int(self.logistic_.n_iter_[0]), "inner_crossfit_folds": self.te_cv, "vocabulary_and_edges_fit_rows_only": True, "external_data_used": False}
        return self

    def transform_features(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "logistic_")
        data = _frame(X)
        keys = self.key_transformer_.transform(data)
        blocks = [self._base_features(data, keys)]
        offset = 0
        for encoder in self.target_encoders_:
            names = self.te_columns_[offset:offset + keys.shape[1]]
            offset += keys.shape[1]
            blocks.append(pd.DataFrame(encoder.transform(keys).astype("float32"), columns=names))
        features = pd.concat(blocks, axis=1)
        return features[self.tree_columns_]

    def restore_training_cache(self, X: pd.DataFrame, y):
        """Recreate the deterministic cross-fitted cache without refitting the GLM.

        This is useful for continuing with an offset booster after loading an
        inference-only checkpoint. X and y must be precisely the original fit
        rows in their original order; validation rows are not accepted here.
        """
        data = _frame(X)
        labels = np.asarray(y, dtype="int8")
        if len(data) != self.fit_info_["rows"]:
            raise ValueError("Training cache requires the original number of fit rows")
        keys = self.key_transformer_.transform(data)
        blocks = [self._base_features(data, keys)]
        offset = 0
        for encoder in self.target_encoders_:
            names = self.te_columns_[offset:offset + keys.shape[1]]
            offset += keys.shape[1]
            rates = encoder.fit_transform(keys, labels).astype("float32")
            blocks.append(pd.DataFrame(rates, columns=names))
        self.training_features_ = pd.concat(blocks, axis=1)[self.tree_columns_]
        with threadpool_limits(limits=self.n_jobs):
            self.training_logits_ = self.logistic_.decision_function(self.scaler_.transform(self._design(self.training_features_)))
        return self

    def decision_function(self, X: pd.DataFrame):
        with threadpool_limits(limits=self.n_jobs):
            return self.logistic_.decision_function(self.scaler_.transform(self._design(self.transform_features(X))))

    def predict_proba(self, X: pd.DataFrame):
        from scipy.special import expit
        positive = expit(self.decision_function(X))
        return np.column_stack([1 - positive, positive])

    def predict(self, X: pd.DataFrame):
        return (self.decision_function(X) >= 0).astype("int8")
