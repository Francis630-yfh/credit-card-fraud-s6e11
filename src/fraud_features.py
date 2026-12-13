"""Conservative row-wise features; no target, group, train, or test statistics.

Only explicit column-name aliases are used. Unknown schemas receive an unchanged
copy. These hypotheses require validation on the competition's actual data.
"""

import numpy as np
import pandas as pd


FEATURE_DESCRIPTIONS = {
    "feat_amount_signed_log1p": "交易金额（优先 amount_usd）的 sign(x) × log(1 + abs(x))；保留负值符号。",
    "feat_balance_signed_log1p": "账户余额（优先 account_balance_usd）的 sign(x) × log(1 + abs(x))；保留负值符号。",
    "feat_amount_to_balance": "同一行交易金额 / 账户余额；零余额或非有限输入产生缺失值。",
    "feat_distance_log1p": "非负距离的 log(1 + x)；负距离和非有限输入产生缺失值。",
    "feat_distance_from_home_log1p": "距住所非负距离（distance_from_home_km 或 distance_from_home）的 log(1 + x)。",
    "feat_distance_from_last_transaction_log1p": "距上一笔交易非负距离的 log(1 + x)。",
    "feat_hours_since_last_txn_log1p": "hours_since_last_txn 的非负 log(1 + x)；负值和非有限输入产生缺失值。",
    "feat_risk_flags_count": "is_foreign_transaction、is_new_merchant、used_vpn、ip_country_mismatch、billing_shipping_mismatch、is_ai_generated_scam_attempt 六个标志的真值个数（0–6）；这是标志计数，不是欺诈概率，不表示各标志风险相等。仅六列齐全时生成，任一值缺失或非0/1则为缺失。",
    "feat_transaction_month": "交易月份（1–12）；有时区的时间统一为 UTC 后提取。",
    "feat_transaction_dayofweek": "交易星期（周一=0，周日=6）。",
    "feat_transaction_dayofmonth": "交易日（1–31）。",
    "feat_transaction_hour": "交易小时（0–23）；有时区的时间统一为 UTC 后提取。",
    "feat_transaction_hour_sin": "time_of_day_hour（0–23）或交易时间提取小时的 sin(2π × hour / 24)。",
    "feat_transaction_hour_cos": "time_of_day_hour（0–23）或交易时间提取小时的 cos(2π × hour / 24)。",
    "feat_transaction_weekday_sin": "day_of_week（0–6）或交易时间提取星期的 sin(2π × weekday / 7)，不额外推断原星期编码的起始日。",
    "feat_transaction_weekday_cos": "day_of_week（0–6）或交易时间提取星期的 cos(2π × weekday / 7)。",
}


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a small whitelist of interpretable row-wise features.

    ``id`` and ``is_fraud`` are never read. Original columns, values, and index
    remain intact. Derived non-finite values become NaN, and an existing column
    is never overwritten. ``attrs['derived_feature_sources']`` records sources;
    ``attrs['derived_feature_descriptions']`` records their formulas and meaning.
    Numeric timestamps are deliberately not assigned an inferred epoch unit.
    """
    if not frame.columns.is_unique:
        raise ValueError("Feature input must have unique column names.")
    result = frame.copy(deep=True)
    columns = {
        str(name).strip().lower().replace(" ", "_").replace("-", "_"): name
        for name in frame.columns
    }
    sources = {}

    def find(*aliases):
        return next((columns[a] for a in aliases if a in columns), None)

    def numeric(name):
        return pd.to_numeric(frame[name], errors="coerce").astype(float).replace(
            [np.inf, -np.inf], np.nan
        )

    def put(name, values, source):
        if name not in result.columns:
            result[name] = pd.Series(values, index=frame.index).astype(float).replace(
                [np.inf, -np.inf], np.nan
            )
            sources[name] = source

    amount_col = find("amount_usd", "transaction_amount", "amount", "amt")
    balance_col = find("account_balance_usd", "account_balance", "balance")
    for source, stem in ((amount_col, "amount"), (balance_col, "balance")):
        if source is not None:
            values = numeric(source)
            put(f"feat_{stem}_signed_log1p", np.sign(values) * np.log1p(values.abs()), [source])
    if amount_col is not None and balance_col is not None:
        amount, balance = numeric(amount_col), numeric(balance_col)
        put("feat_amount_to_balance", amount / balance.where(balance.ne(0)), [amount_col, balance_col])

    for stem, aliases in (
        ("distance", ("distance",)),
        ("distance_from_home", ("distance_from_home_km", "distance_from_home")),
        ("distance_from_last_transaction", ("distance_from_last_transaction",)),
    ):
        source = find(*aliases)
        if source is not None:
            values = numeric(source)
            put(f"feat_{stem}_log1p", np.log1p(values.where(values.ge(0))), [source])

    interval_col = find("hours_since_last_txn")
    if interval_col is not None:
        values = numeric(interval_col)
        put("feat_hours_since_last_txn_log1p", np.log1p(values.where(values.ge(0))), [interval_col])

    # These are explicit existing clock fields, not inferred timestamps or IDs.
    for alias, stem, period in (
        ("time_of_day_hour", "hour", 24), ("day_of_week", "weekday", 7),
    ):
        source = find(alias)
        if source is not None:
            values = numeric(source)
            values = values.where(values.ge(0) & values.lt(period))
            for suffix, function in (("sin", np.sin), ("cos", np.cos)):
                put(f"feat_transaction_{stem}_{suffix}", function(2 * np.pi * values / period), [source])

    risk_aliases = (
        "is_foreign_transaction", "is_new_merchant", "used_vpn",
        "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
    )
    risk_sources = [find(alias) for alias in risk_aliases]
    if all(source is not None for source in risk_sources):
        flags = {}
        for source in risk_sources:
            values = numeric(source)
            flags[source] = values.where(values.isin([0, 1]))
        count = pd.DataFrame(flags, index=frame.index).sum(axis=1, min_count=len(risk_sources))
        put("feat_risk_flags_count", count, risk_sources)

    date_col = find(
        "transaction_datetime", "transaction_timestamp", "trans_date_trans_time",
        "transaction_date", "transaction_time", "datetime", "timestamp",
    )
    if date_col is not None:
        original = frame[date_col]
        if pd.api.types.is_datetime64_any_dtype(original.dtype):
            dates = pd.to_datetime(original, errors="coerce", utc=True)
            has_clock = pd.Series(True, index=frame.index)
        elif pd.api.types.is_object_dtype(original.dtype) or pd.api.types.is_string_dtype(original.dtype):
            strings = original.astype("string")
            # Explicit ISO-like date prefix only: names or arbitrary IDs do not parse.
            matches = strings.str.match(r"^\d{4}[-/]\d{2}[-/]\d{2}(?:$|[ T])", na=False)
            safe = strings.where(matches).str.replace("/", "-", regex=False)
            if int(pd.__version__.split(".")[0]) >= 2:
                dates = pd.to_datetime(safe, errors="coerce", utc=True, format="mixed")
            else:
                dates = pd.to_datetime(safe, errors="coerce", utc=True)
            has_clock = strings.str.contains(r"[ T]\d{2}:\d{2}", regex=True, na=False)
        else:
            dates = None
        if dates is not None:
            weekday = dates.dt.dayofweek
            hour = dates.dt.hour.where(has_clock)
            calendar = {
                "month": dates.dt.month,
                "dayofweek": weekday,
                "dayofmonth": dates.dt.day,
                "hour": hour,
                "hour_sin": np.sin(2 * np.pi * hour / 24),
                "hour_cos": np.cos(2 * np.pi * hour / 24),
                "weekday_sin": np.sin(2 * np.pi * weekday / 7),
                "weekday_cos": np.cos(2 * np.pi * weekday / 7),
            }
            for suffix, values in calendar.items():
                put(f"feat_transaction_{suffix}", values, [date_col])

    result.attrs["derived_feature_sources"] = sources
    result.attrs["derived_feature_descriptions"] = {
        name: {"source_columns": source, "description": FEATURE_DESCRIPTIONS[name]}
        for name, source in sources.items()
    }
    return result
