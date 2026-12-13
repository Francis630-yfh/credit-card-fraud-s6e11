"""Fit-only neighbouring-distinct-value frequencies plus a cross-fitted GLM.

The neighbour_freq feature definition follows src/feats3.py in the MIT project
reading-the-generators-handwriting-machine-learning-research-JaceE.Roman.
Copyright (c) 2026 Jace Roman. Retained source/license are in
outputs/round5/references/new_repositories/
z5rcnws7bz-eng__reading-the-generators-handwriting-machine-learning-research-JaceE.Roman.

Neighbour statistics never read y. Training own-value counts exclude the row
itself. Validation and test counts use the fit reference unchanged. Supervised
encodings remain the inherited strict inner-cross-fitted target encodings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fraud_digit import _frame
from fraud_encoding_v4 import EncodingV4GLM

DECIMAL_PRECISION = {
    "amount_usd": 2,
    "account_balance_usd": 2,
    "hours_since_last_txn": 2,
    "distance_from_home_km": 2,
    "velocity_score": 1,
    "merchant_risk_score": 1,
}


class NeighborFrequency:
    def __init__(self, ks=(1, 5)):
        self.ks = ks

    def _ticks(self, frame, column):
        values = frame[column].to_numpy(dtype="float64")
        if not np.isfinite(values).all():
            raise ValueError("Non-finite neighbour reference/query value")
        return np.rint(values * (10 ** DECIMAL_PRECISION[column])).astype("int64")

    def fit(self, frame):
        if len(frame) < 2:
            raise ValueError("At least two fit rows are required")
        self.n_fit_ = len(frame)
        self.references_ = {}
        for column in DECIMAL_PRECISION:
            distinct, counts = np.unique(self._ticks(frame, column), return_counts=True)
            prefix = np.r_[0, np.cumsum(counts)]
            self.references_[column] = (distinct, counts, prefix)
        return self

    def transform(self, frame, remove_self=False):
        features = {}
        own_adjustment = 1 if remove_self else 0
        denominator = self.n_fit_ - own_adjustment
        for column in DECIMAL_PRECISION:
            query = self._ticks(frame, column)
            distinct, _, prefix = self.references_[column]
            lo = np.searchsorted(distinct, query, side="left")
            hi = np.searchsorted(distinct, query, side="right")
            own = prefix[hi] - prefix[lo] - own_adjustment
            if np.any(own < 0):
                raise ValueError("Self-removal requires queries drawn from the original fit rows")
            features[f"nf_{column}_own"] = own / denominator
            for k in self.ks:
                left, right = np.maximum(lo - k, 0), np.minimum(hi + k, len(distinct))
                neighbour = (prefix[lo] - prefix[left] + prefix[right] - prefix[hi]) / np.maximum((lo - left) + (right - hi), 1)
                features[f"nf_{column}_nb{k}"] = neighbour / denominator
                features[f"nf_{column}_sp{k}"] = np.log((own + 1) / (neighbour + 1))
            full_span = float(distinct[-1] - distinct[0] + 1)
            features[f"nf_{column}_gp"] = np.where(lo > 0, query - distinct[np.maximum(lo - 1, 0)], full_span).astype("float64")
            features[f"nf_{column}_gn"] = np.where(hi < len(distinct), distinct[np.minimum(hi, len(distinct) - 1)] - query, full_span).astype("float64")
        result = pd.DataFrame(features)
        if not np.isfinite(result.to_numpy()).all():
            raise ValueError("Invalid neighbour feature")
        return result


class NeighborDigitGLM(EncodingV4GLM):
    def __init__(self, ks=(1, 5), mode="scale", smooths=(5., 20., 100.), splines=8,
                 C=.01, key_counts=True, te_cv=3, random_state=42, n_jobs=8,
                 max_iter=1000):
        super().__init__(mode=mode, smooths=smooths, splines=splines, C=C,
                         key_counts=key_counts, te_cv=te_cv,
                         random_state=random_state, n_jobs=n_jobs,
                         max_iter=max_iter)
        self.ks = ks

    def _make_training_features(self, data, keys, labels):
        base = super()._make_training_features(data, keys, labels)
        neighbour = self.neighbor_.transform(data, remove_self=True)
        self.neighbor_columns_ = list(neighbour.columns)
        return pd.concat([base, neighbour], axis=1)

    def _design(self, features):
        base = super()._design(features)
        extra = []
        for column in self.neighbor_columns_:
            values = features[column].to_numpy(dtype="float64")
            if column.endswith("_own") or any(column.endswith(f"_nb{k}") for k in self.ks):
                # A fixed fit-count pseudofrequency handles unseen/unique values.
                values = np.log(values + 1.0 / self.neighbor_.n_fit_)
            elif column.endswith(("_gp", "_gn")):
                values = np.log1p(values)
            extra.append(values)
        return np.column_stack([base, *extra])

    def fit(self, X, y):
        if self.mode != "scale":
            raise ValueError("The initial neighbour ablation fixes the scale representation")
        self.neighbor_ = NeighborFrequency(self.ks).fit(_frame(X))
        super().fit(X, y)
        self.fit_info_.update(
            neighbor_features=len(self.neighbor_columns_),
            neighbor_ks=list(self.ks),
            neighbor_decimal_precision=DECIMAL_PRECISION.copy(),
            neighbor_reference_rows=self.neighbor_.n_fit_,
            neighbor_statistics_use_target=False,
            neighbor_statistics_fit_rows_only=True,
            training_own_count_subtracts_self=True,
            validation_test_own_count_subtracts_self=False,
            neighbor_features_in_glm_design=True,
            neighbor_glm_transforms="log(frequency+1/n_fit), log1p(gap_in_decimal_ticks), original log-ratio",
        )
        return self

    def transform_features(self, X):
        data = _frame(X)
        keys = self.key_transformer_.transform(data)
        blocks = [self._base_features(data, keys)]
        for encoder, names in zip(self.target_encoders_, self.encoder_columns_):
            blocks.append(pd.DataFrame(encoder.transform(keys).astype("float32"), columns=names))
        blocks.append(self.neighbor_.transform(data, remove_self=False))
        return pd.concat(blocks, axis=1)[self.tree_columns_]
