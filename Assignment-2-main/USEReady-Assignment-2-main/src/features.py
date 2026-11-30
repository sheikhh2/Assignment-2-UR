"""Feature engineering
"""
import numpy as np
import pandas as pd

from data_preprocessing import SENSORS

STEPS_PER_DAY = 96
WINTER_MONTHS = (11, 12, 1, 2)  # Nov-Feb: the winter tariff period seen in Jan, Feb and Nov


def _time_features(t: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=t.index)
    f["minute_of_day"] = t.dt.hour * 60 + t.dt.minute
    f["day_of_week"] = t.dt.day_of_week
    f["is_weekend"] = (f["day_of_week"] >= 5).astype(int)
    f["is_winter"] = t.dt.month.isin(WINTER_MONTHS).astype(int)
    return f


def _row_features(df: pd.DataFrame) -> pd.DataFrame:
    f = df[SENSORS].copy()
    f["Apparent_kVAh"] = np.sqrt(df["Usage_kWh"] ** 2 + df["Lag_kVarh"] ** 2)
    f["Reactive_ratio"] = df["Lag_kVarh"] / (df["Usage_kWh"] + 1.0)
    f["n_missing_sensors"] = df[SENSORS].isna().sum(axis=1)
    return f


def _usage_clean(df):
    """Usage with short gaps bridged using *past* values only (no look-ahead)."""
    return df["Usage_kWh"].ffill(limit=4)


def _causal_context(df: pd.DataFrame) -> pd.DataFrame:
    u = _usage_clean(df)
    date = df["Date_Time"].dt.normalize()
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 4):
        f[f"usage_lag{k}"] = u.shift(k)
    for w in (4, 12, 32):
        f[f"usage_med_past{w}"] = u.rolling(w, min_periods=2).median()
        f[f"usage_mean_past{w}"] = u.rolling(w, min_periods=2).mean()
    f["usage_max_past12"] = u.rolling(12, min_periods=2).max()
    f["usage_today_max_so_far"] = u.groupby(date).cummax()
    f["usage_today_mean_so_far"] = u.groupby(date).transform(lambda s: s.expanding().mean())
    f["usage_yesterday_same_time"] = u.shift(STEPS_PER_DAY)
    f["usage_lastweek_same_time"] = u.shift(7 * STEPS_PER_DAY)
    daily_mean = u.groupby(date).transform("mean")
    day_tbl = daily_mean.groupby(date).first()
    prev = day_tbl.shift(1)
    f["prev_day_mean_usage"] = date.map(prev)
    f["prev_day_active"] = (f["prev_day_mean_usage"] > 20).astype(float).where(f["prev_day_mean_usage"].notna())
    return f


def _future_context(df: pd.DataFrame) -> pd.DataFrame:
    u = df["Usage_kWh"].interpolate(limit=4, limit_direction="both")
    date = df["Date_Time"].dt.normalize()
    mod = df["Date_Time"].dt.hour * 60 + df["Date_Time"].dt.minute
    f = pd.DataFrame(index=df.index)
    for k in (1, 2, 3, 4):
        f[f"usage_lead{k}"] = u.shift(-k)
    for w in (9, 33):
        f[f"usage_med_centered{w}"] = u.rolling(w, center=True, min_periods=3).median()
    working_hours = u.where((mod >= 9 * 60 + 15) & (mod <= 17 * 60))
    f["day_core_median"] = working_hours.groupby(date).transform("median")
    f["day_core_mean"] = working_hours.groupby(date).transform("mean")
    f["day_mean_usage"] = u.groupby(date).transform("mean")
    f["day_max_usage"] = u.groupby(date).transform("max")
    return f


def build_features(df: pd.DataFrame, mode: str = "causal") -> pd.DataFrame:
    """Return the model matrix for ``mode`` in {'time', 'row', 'causal', 'context'}.

    time    : calendar features only (schedule baseline)
    row     : calendar + current sensor readings
    causal  : row + past context
    context : causal + same-day future context
    """
    parts = [_time_features(df["Date_Time"])]
    if mode in ("row", "causal", "context"):
        parts.append(_row_features(df))
    if mode in ("causal", "context"):
        parts.append(_causal_context(df))
    if mode == "context":
        parts.append(_future_context(df))
    return pd.concat(parts, axis=1)
