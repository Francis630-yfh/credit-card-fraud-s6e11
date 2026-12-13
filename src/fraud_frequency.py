"""Unsupervised exact-support frequencies estimated inside each training fold."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class FrequencyFeatures:
    counts: dict[str, pd.Series]
    n_rows: int

    @classmethod
    def fit(cls, frame: pd.DataFrame) -> 'FrequencyFeatures':
        columns = [c for c in frame if c not in {'id','is_fraud'}
                   and pd.api.types.is_numeric_dtype(frame[c]) and frame[c].nunique() > 128]
        return cls({c:frame[c].value_counts(dropna=False) for c in columns}, len(frame))

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for column, counts in self.counts.items():
            frequency = frame[column].map(counts).fillna(0).astype(float) / self.n_rows
            # Natural-log frequency with a one-per-fold pseudocount. This is monotone
            # in observed frequency and has no target information.
            result[column+'__log_frequency'] = np.log1p(frequency * 1_000_000)
        return result


@dataclass
class FrequencyEBM:
    features: FrequencyFeatures
    model: object

    def predict_proba(self, frame: pd.DataFrame):
        from fraud_boosting import predict_boosting
        return predict_boosting('ebm', self.model, self.features.transform(frame))


def fit_frequency_ebm(frame, labels, params, n_jobs=8, seed=42):
    from fraud_boosting import fit_boosting
    features = FrequencyFeatures.fit(frame)
    model, info = fit_boosting('ebm', features.transform(frame), labels, params, n_jobs=n_jobs, seed=seed)
    info['frequency_columns'] = list(features.counts)
    info['frequency_fit_rows'] = len(frame)
    info['frequency_note'] = 'Feature counts fitted on model training rows only; no labels or test rows used.'
    return FrequencyEBM(features,model), info
