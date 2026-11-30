import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from data_preprocessing import load_raw, sanitise, to_regular_grid  # noqa: E402
from features import build_features  # noqa: E402

RAW = load_raw(ROOT / "data" / "load_data.csv")


def test_no_duplicate_timestamps_and_full_grid():
    grid = to_regular_grid(sanitise(RAW))
    assert grid["Date_Time"].is_unique
    assert (grid["Date_Time"].diff().dropna() == pd.Timedelta("15min")).all()


def test_sanitise_removes_impossible_values():
    c = sanitise(RAW)
    assert c[["Lag_PF", "Lead_PF"]].max().max() <= 100
    assert "NSM" not in c.columns
    # every surviving reading is on the 2-decimal meter grid
    for col in ["Usage_kWh", "CO2", "Lag_PF"]:
        s = c[col].dropna() * 100
        assert ((s - s.round()).abs() < 1e-3).all()


def test_causal_features_do_not_look_into_the_future():
    """Features of row i computed on the whole year == computed on data truncated at row i."""
    clean = to_regular_grid(sanitise(RAW))
    full = build_features(clean, "causal")
    for i in (800, 5000, 20000, 34000):
        part = build_features(clean.iloc[: i + 1].reset_index(drop=True), "causal")
        a, b = full.iloc[i], part.iloc[i]
        assert np.allclose(a.values.astype(float), b.values.astype(float), equal_nan=True), (i, a[a != b])
