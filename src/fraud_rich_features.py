"""Small row-wise transaction-price hypotheses for an explicit ablation."""
import numpy as np
import pandas as pd
from fraud_features import add_features


def add_rich_features(frame):
    result = add_features(frame)
    for source, stem in (("amount_usd", "amount"), ("account_balance_usd", "balance")):
        if source not in frame:
            continue
        value = pd.to_numeric(frame[source], errors="coerce").replace([np.inf, -np.inf], np.nan)
        # Currency cents and round amounts may encode transaction/pricing habits.
        # They are hypotheses to validate, never label or cross-row statistics.
        cents = pd.Series(np.rint(value * 100) % 100, index=frame.index).astype("Int64")
        result[stem + "_currency_cents"] = cents.astype("string").fillna("missing")
        result[stem + "_last_cent_digit"] = (cents % 10).astype("string").fillna("missing")
        result[stem + "_whole_dollars"] = cents.eq(0).fillna(False).astype("int8")
    if {"amount_usd", "merchant_risk_score"}.issubset(frame):
        amount = pd.to_numeric(frame["amount_usd"], errors="coerce")
        result["amount_merchant_risk_interaction"] = np.log1p(amount.clip(lower=0)) * frame["merchant_risk_score"] / 100
    if "time_of_day_hour" in frame:
        hour = pd.to_numeric(frame["time_of_day_hour"], errors="coerce")
        result["late_night_transaction"] = ((hour >= 22) | (hour <= 5)).astype("int8")
    return result
