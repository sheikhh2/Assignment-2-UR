"""Predict Load_Type for every row of a CSV in the original format.
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_preprocessing import load_raw, sanitise, to_regular_grid
from features import build_features

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "load_type_model.joblib"


def predict_frame(raw: pd.DataFrame, artifact=None) -> pd.DataFrame:
    artifact = artifact or joblib.load(MODEL_PATH)
    clean = to_regular_grid(sanitise(raw))
    X = build_features(clean, "causal")[artifact["feature_columns"]]
    proba = artifact["model"].predict_proba(X)
    out = clean[["Date_Time"]].copy()
    out["Predicted_Load_Type"] = artifact["model"].predict(X)
    out["Confidence"] = proba.max(axis=1).round(4)
    keep = set(raw["Date_Time"])  # drop the grid rows that were not in the input
    return out[out["Date_Time"].isin(keep)].reset_index(drop=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("input_csv")
    ap.add_argument("output_csv")
    ap.add_argument("--since", help="only write predictions from this date on (YYYY-MM-DD)")
    a = ap.parse_args()
    res = predict_frame(load_raw(a.input_csv))
    if a.since:
        res = res[res["Date_Time"] >= pd.Timestamp(a.since)]
    res.to_csv(a.output_csv, index=False)
    print(res["Predicted_Load_Type"].value_counts().to_string())
    print("wrote", a.output_csv)
