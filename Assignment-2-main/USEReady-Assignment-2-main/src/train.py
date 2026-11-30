"""Train, select and evaluate the load-type model.

    python src/train.py


"""
import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_preprocessing import CLASSES, TARGET, last_month_split, load_raw, sanitise, to_regular_grid
from features import build_features

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
DATA, OUT, MODELS = ROOT / "data" / "load_data.csv", ROOT / "outputs", ROOT / "models"
CV_MONTHS = (9, 10, 11)
SEED = 42


def hgb(**kw):
    p = dict(max_iter=300, learning_rate=0.06, max_leaf_nodes=31, random_state=SEED)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def candidate_models():
    """name -> (feature mode, estimator factory)"""
    return {
        "Majority class": ("time", lambda: DummyClassifier(strategy="most_frequent")),
        "Schedule only (HGB, calendar features)": ("time", lambda: hgb()),
        "Row only (HGB, calendar + current sensors)": ("row", lambda: hgb()),
        "Causal LogisticRegression": ("causal", lambda: make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))),
        "Causal RandomForest": ("causal", lambda: make_pipeline(
            SimpleImputer(strategy="median"), RandomForestClassifier(300, min_samples_leaf=2, n_jobs=-1, random_state=SEED))),
        "Causal HGB (lr .06, 31 leaves)": ("causal", lambda: hgb()),
        "Causal HGB (lr .03, 15 leaves)": ("causal", lambda: hgb(learning_rate=0.03, max_leaf_nodes=15, max_iter=500)),
        "Causal HGB (balanced classes)": ("causal", lambda: hgb(class_weight="balanced")),
        "Context HGB (uses same-day future; upper bound)": ("context", lambda: hgb()),
    }


def original_baseline(raw, test_month_mask):
    """Re-creates the first-attempt model (RandomForest on raw columns incl. raw month/day) for comparison."""
    d = raw.copy()
    t = d["Date_Time"]
    d["Month"], d["Day"], d["DayOfWeek"] = t.dt.month, t.dt.day, t.dt.day_of_week
    d["Hour"], d["Minute"], d["IsWeekend"] = t.dt.hour, t.dt.minute, (t.dt.day_of_week >= 5).astype(int)
    cols = ["Usage_kWh", "Lag_kVarh", "Lead_kVarh", "CO2", "Lag_PF", "Lead_PF", "NSM",
            "Month", "Day", "DayOfWeek", "Hour", "Minute", "IsWeekend"]
    m = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
        150, max_depth=15, min_samples_split=5, class_weight="balanced", random_state=42, n_jobs=-1))
    m.fit(d.loc[~test_month_mask, cols], d.loc[~test_month_mask, TARGET])
    return m.predict(d.loc[test_month_mask, cols]), d.loc[test_month_mask, TARGET]


def scores(y, p):
    return dict(accuracy=accuracy_score(y, p),
                precision_macro=classification_report(y, p, output_dict=True, zero_division=0)["macro avg"]["precision"],
                recall_macro=classification_report(y, p, output_dict=True, zero_division=0)["macro avg"]["recall"],
                f1_macro=f1_score(y, p, average="macro"), f1_weighted=f1_score(y, p, average="weighted"))


def main():
    OUT.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    raw = load_raw(DATA)
    clean = to_regular_grid(sanitise(raw))
    month = clean["Date_Time"].dt.month
    labelled = clean[TARGET].notna()
    feats = {m: build_features(clean, m) for m in ("time", "row", "causal", "context")}

    # ---------------- walk-forward CV ----------------
    rows = []
    for name, (mode, make) in candidate_models().items():
        X = feats[mode]
        for te in CV_MONTHS:
            tr, ts = (month < te) & labelled, (month == te) & labelled
            mdl = make().fit(X[tr], clean.loc[tr, TARGET])
            s = scores(clean.loc[ts, TARGET], mdl.predict(X[ts]))
            rows.append(dict(model=name, fold=f"month {te}", **s))
    cv = pd.DataFrame(rows)
    cv_summary = cv.groupby("model")[["accuracy", "f1_macro"]].mean().sort_values("f1_macro", ascending=False)
    cv.to_csv(OUT / "cv_results.csv", index=False)
    print("\nWalk-forward CV (mean of Sep/Oct/Nov):\n", cv_summary.round(4))

    # ---------------- model selection (causal models only; context is retrospective) -------------
    eligible = [n for n in cv_summary.index if n.startswith("Causal")]
    best = eligible[0]
    print("\nSelected model:", best)

    # ---------------- final test on the last month ----------------
    train_df, test_df, last = last_month_split(clean.dropna(subset=[TARGET]))
    tr_idx, ts_idx = train_df.index, test_df.index
    final_rows, preds = [], {}
    for name, (mode, make) in candidate_models().items():
        X = feats[mode]
        mdl = make().fit(X.loc[tr_idx], clean.loc[tr_idx, TARGET])
        p = mdl.predict(X.loc[ts_idx])
        preds[name] = p
        final_rows.append(dict(model=name, **scores(clean.loc[ts_idx, TARGET], p)))
        if name == best:
            best_model, best_pred = mdl, p
    p_old, y_old = original_baseline(raw, raw["Date_Time"].dt.to_period("M") == last)
    final_rows.append(dict(model="First attempt (RF, raw columns incl. month/day)", **scores(y_old, p_old)))
    final = pd.DataFrame(final_rows).set_index("model").sort_values("f1_macro", ascending=False)
    final.to_csv(OUT / "test_comparison.csv")
    print(f"\nTest month {last} comparison:\n", final.round(4))

    y_test = clean.loc[ts_idx, TARGET]
    rep = pd.DataFrame(classification_report(y_test, best_pred, labels=CLASSES, output_dict=True, zero_division=0)).T
    rep.to_csv(OUT / "classification_report.csv")
    print(f"\nFINAL MODEL ({best}) on {last}:\n", classification_report(y_test, best_pred, labels=CLASSES, digits=4))

    cm = confusion_matrix(y_test, best_pred, labels=CLASSES)
    plt.figure(figsize=(6.5, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion matrix - test month {last}")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.tight_layout()
    plt.savefig(OUT / "confusion_matrix.png", dpi=200); plt.close()

    pred_df = test_df[["Date_Time"]].copy()
    pred_df["Actual_Load_Type"] = y_test.values
    pred_df["Predicted_Load_Type"] = best_pred
    pred_df["Correct"] = pred_df["Actual_Load_Type"] == pred_df["Predicted_Load_Type"]
    pred_df.to_csv(OUT / "predictions.csv", index=False)
    pred_df[~pred_df["Correct"]].to_csv(OUT / "errors.csv", index=False)

    # ---------------- permutation importance (report only) ----------------
    X = feats["causal"]
    imp = permutation_importance(best_model, X.loc[ts_idx], y_test, scoring="f1_macro",
                                 n_repeats=5, random_state=SEED, n_jobs=1)
    imp_df = pd.Series(imp.importances_mean, index=X.columns).sort_values(ascending=False)
    imp_df.to_csv(OUT / "feature_importance.csv", header=["f1_drop_when_shuffled"])
    top = imp_df.head(12)[::-1]
    plt.figure(figsize=(8, 5))
    plt.barh(top.index, top.values, color="#2b6cb0")
    plt.xlabel("Drop in macro-F1 when feature is shuffled"); plt.title("Permutation importance (test month)")
    plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=200); plt.close()

    # ---------------- persist final model (retrained on ALL labelled data for deployment) ----------------
    deploy = candidate_models()[best][1]().fit(feats["causal"][labelled], clean.loc[labelled, TARGET])
    joblib.dump({"model": deploy, "feature_columns": list(feats["causal"].columns), "classes": list(deploy.classes_),
                 "name": best}, MODELS / "load_type_model.joblib")

    metrics = {"test_month": str(last), "selected_model": best, "train_rows": int(len(tr_idx)), "test_rows": int(len(ts_idx)),
               **scores(y_test, best_pred),
               "errors": int((~pred_df["Correct"]).sum()),
               "per_class": {c: {k: float(v) for k, v in rep.loc[c].items()} for c in CLASSES}}
    json.dump(metrics, open(OUT / "metrics.json", "w"), indent=2)
    print("\nSaved outputs to", OUT)


if __name__ == "__main__":
    main()
