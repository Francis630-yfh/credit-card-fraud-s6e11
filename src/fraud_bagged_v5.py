"""Average repeated, strictly cross-fitted target rates before fitting one GLM.

Method reference: MIT-licensed rafaelbsdev/kaggle-slayer, _encode_fold and
target_encode_bags. Retained source/license: outputs/round4/references/
slayer_source (Copyright 2026 Rafael Augusto Belo Silva).

This bags the *training encodings*, not the final predictive model. Training
rates average inner OOF encodings over independently shuffled fold partitions.
Inference uses the same smoothed posterior definition on all fit rows. Every
bag's full-fit posterior table is identical, so one table exactly represents
their average. Rates are averaged before the inherited logit/design transform.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import TargetEncoder

from fraud_encoding_v4 import EncodingV4GLM, SharedDecimalEncoder


def _average_crossfit(make_encoder, data, labels, bags):
    """Online mean of OOF rate arrays; retain one equivalent full-fit mapping."""
    mean = None
    m2_total = 0.0
    retained = None
    for bag in range(bags):
        encoder = make_encoder(bag)
        rates = np.asarray(encoder.fit_transform(data, labels), dtype="float64")
        if not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any():
            raise ValueError("Invalid cross-fitted rate")
        if mean is None:
            mean = rates.copy()
            retained = encoder
        else:
            delta = rates - mean
            mean += delta / (bag + 1)
            # Sum per-cell Welford M2 without retaining a second wide matrix.
            m2_total += float(np.sum(delta * (rates - mean), dtype="float64"))
            if hasattr(encoder, "encodings_"):
                if any(not np.array_equal(a, b) for a, b in zip(retained.encodings_, encoder.encodings_)):
                    raise ValueError("Full-fit target posterior unexpectedly depends on bag seed")
                if retained.target_mean_ != encoder.target_mean_:
                    raise ValueError("Full-fit prior unexpectedly depends on bag seed")
    cells = int(mean.size)
    variance = m2_total / ((bags - 1) * cells) if bags > 1 else 0.0
    diagnostics = {
        "bags": int(bags),
        "encoded_cells": cells,
        "mean_conditional_split_variance_per_cell": float(variance),
        "estimated_variance_of_bag_average_per_cell": float(variance / bags),
        "variance_note": "Variation across shuffled inner splits conditional on these fit rows; not a validation uncertainty or generalisation estimate.",
    }
    return mean.astype("float32"), retained, diagnostics


class BaggedDigitGLM(EncodingV4GLM):
    def __init__(self, bags=4, mode="scale", smooths=(5., 20., 100.), splines=8,
                 C=.01, key_counts=True, te_cv=3, random_state=42, n_jobs=8,
                 max_iter=1000):
        super().__init__(mode=mode, smooths=smooths, splines=splines, C=C,
                         key_counts=key_counts, te_cv=te_cv,
                         random_state=random_state, n_jobs=n_jobs,
                         max_iter=max_iter)
        self.bags = bags

    def _make_training_features(self, data, keys, labels):
        if not isinstance(self.bags, int) or self.bags < 1:
            raise ValueError("bags must be a positive integer")
        if self.mode not in ("scale", "shared", "shared_tokens"):
            raise ValueError("Bagged encodings currently support scale/shared/shared_tokens")
        self.target_encoders_, self.te_columns_, self.encoder_columns_ = [], [], []
        self.bag_variance_ = {}
        blocks = [self._base_features(data, keys)]
        for smooth in self.smooths:
            def make_encoder(bag):
                return TargetEncoder(target_type="binary", smooth=float(smooth),
                                     cv=self.te_cv, shuffle=True,
                                     random_state=self.random_state + bag)
            rates, encoder, diagnostics = _average_crossfit(make_encoder, keys, labels, self.bags)
            names = [f"te_m{float(smooth):g}_{column}" for column in keys.columns]
            self.target_encoders_.append(encoder)
            self.encoder_columns_.append(names)
            self.te_columns_.extend(names)
            self.bag_variance_[f"smooth_{float(smooth):g}"] = diagnostics
            blocks.append(pd.DataFrame(rates, columns=names))
        if self.mode in ("shared", "shared_tokens"):
            def make_shared(bag):
                return SharedDecimalEncoder(self.te_cv, self.random_state + bag,
                                            full_tokens=self.mode == "shared_tokens")
            rates, encoder, diagnostics = _average_crossfit(make_shared, data, labels, self.bags)
            self.shared_encoder_ = encoder
            self.shared_columns_ = list(encoder.feature_names_)
            self.te_columns_.extend(self.shared_columns_)
            self.bag_variance_["shared_rates"] = diagnostics
            blocks.append(pd.DataFrame(rates, columns=self.shared_columns_))
        return pd.concat(blocks, axis=1)

    def fit(self, X, y):
        super().fit(X, y)
        self.fit_info_.update(
            encoding_bags=self.bags,
            encoding_seeds=[self.random_state + b for b in range(self.bags)],
            rate_average_before_logit=True,
            final_glm_count=1,
            training_estimator="Mean of bag-specific inner-OOF smoothed posterior rates; no row sees its own label",
            inference_estimator="Full-fit smoothed posterior rates; equal to average of identical full-fit tables from all bags",
            training_inference_full_tables_equivalent=True,
            crossfit_rate_variance_diagnostics=self.bag_variance_,
        )
        return self
