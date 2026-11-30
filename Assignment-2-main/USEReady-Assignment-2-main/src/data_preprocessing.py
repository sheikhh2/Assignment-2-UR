"""Loading and cleaning of the power-system load data.
"""
import numpy as np
import pandas as pd

TARGET = "Load_Type"
CLASSES = ["Light_Load", "Medium_Load", "Maximum_Load"]
SENSORS = ["Usage_kWh", "Lag_kVarh", "Lead_kVarh", "CO2", "Lag_PF", "Lead_PF"]
RENAME = {
    "Date_Time": "Date_Time",
    "Lagging_Current_Reactive.Power_kVarh": "Lag_kVarh",
    "Leading_Current_Reactive_Power_kVarh": "Lead_kVarh",
    "CO2(tCO2)": "CO2",
    "Lagging_Current_Power_Factor": "Lag_PF",
    "Leading_Current_Power_Factor": "Lead_PF",
}
FREQ = "15min"


def load_raw(path) -> pd.DataFrame:
    """Read the CSV, normalise column names, sort and drop duplicated timestamps."""
    df = pd.read_csv(path).rename(columns=RENAME)
    df["Date_Time"] = pd.to_datetime(df["Date_Time"], format="%d-%m-%Y %H:%M")
    df = df.sort_values("Date_Time").drop_duplicates("Date_Time", keep="first")
    return df.reset_index(drop=True)


def sanitise(df: pd.DataFrame, drop_noisy: bool = True) -> pd.DataFrame:
    """Turn impossible / noise-altered sensor readings into NaN (never invents values).

    * power factor outside [0, 100] -> NaN
    * negative readings            -> NaN
    * ``drop_noisy``: readings with more than 2 decimals (altered values) -> NaN
    * ``NSM`` is dropped: it is exactly derivable from ``Date_Time`` (done in features).
    """
    df = df.copy()
    for c in ["Lag_PF", "Lead_PF"]:
        df.loc[(df[c] < 0) | (df[c] > 100), c] = np.nan
    for c in SENSORS:
        df.loc[df[c] < 0, c] = np.nan
        if drop_noisy:
            off_grid = (df[c] * 100 - (df[c] * 100).round()).abs() > 1e-3
            df.loc[off_grid, c] = np.nan
    return df.drop(columns=["NSM"], errors="ignore")


def to_regular_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Re-index to a complete 15-minute grid so that row shifts equal time shifts."""
    idx = pd.date_range(df["Date_Time"].min(), df["Date_Time"].max(), freq=FREQ)
    out = df.set_index("Date_Time").reindex(idx)
    out.index.name = "Date_Time"
    return out.reset_index()


def last_month_split(df: pd.DataFrame):
    """Hold out the most recent calendar month as the test set (assignment requirement)."""
    period = df["Date_Time"].dt.to_period("M")
    last = period.max()
    return df[period < last].copy(), df[period == last].copy(), last
