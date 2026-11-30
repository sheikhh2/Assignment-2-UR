# Power System Load-Type Prediction

Predict `Load_Type` (`Light_Load`, `Medium_Load`, `Maximum_Load`) for each 15-minute reading of an industrial
plant. The last month (December 2018) is the test set; earlier months are used for training and model selection.

## Result (test month = December 2018, 2,976 readings)
| Metric | Final model | First attempt (RF on raw columns) |
|---|---|---|
| Accuracy | **0.9970** | ~0.92 |
| Precision / Recall / F1 (macro) | **0.9960 / 0.9971 / 0.9965** | ~0.89 / 0.92 / 0.90 |

Per class F1: Light 0.9974, Medium 0.9979, Maximum 0.9943. Only 9 of 2,976 readings are wrong (two Saturdays).
Full report: `outputs/classification_report.csv`, `outputs/metrics.json`, `outputs/test_comparison.csv`.

## Approach
1. **Data audit** – the file has 3-5 % missing values per column, ~10 % noise-altered readings (genuine meter values
   have 2 decimals), impossible values (power factor up to 300 %, `NSM` > 86,400 s) and `NSM` that contradicts the
   timestamp. `Date_Time` is clean and is the trusted source of time features.
2. **EDA insight** – across all 365 days there are only three daily label patterns (Mar-Oct working day, Nov-Feb
   working day, off day = all Light). The label is a seasonal, working-day-dependent time-of-use schedule.
3. **Cleaning** (`src/data_preprocessing.py`) – impossible/noise-altered readings become NaN (nothing invented),
   `NSM` dropped (derivable), 15-minute grid enforced.
4. **Features** (`src/features.py`) – calendar (minute of day, weekday, `is_winter`), current sensors, and *causal* history
   (lags, rolling medians, yesterday/last-week same time, running day statistics). The raw month number is excluded:
   it breaks on November, which follows the winter schedule but is numerically next to October.
5. **Model** – `HistGradientBoostingClassifier` (native NaN support), chosen by walk-forward CV on Sep/Oct/Nov against
   9 alternatives (majority, schedule-only, row-only, logistic regression, random forest, 3 boosting variants, an
   upper-bound model using same-day future data). Test month is evaluated once.
6. **Checks** – `tests/test_pipeline.py` verifies the cleaning and proves the causal features use no future data.

## Run
```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python src/train.py                       # trains, selects, evaluates; writes models/ and outputs/
python src/predict.py data/load_data.csv outputs/preds.csv --since 2018-12-01
pytest tests                              # data-cleaning and no-leakage tests
jupyter notebook notebooks/load_prediction_analysis.ipynb
```
`models/load_type_model.joblib` is retrained on all labelled data for deployment (the reported test numbers come from
the model trained on Jan-Nov only).

## Outputs
`outputs/`: `metrics.json`, `classification_report.csv`, `cv_results.csv`, `test_comparison.csv`, `confusion_matrix.png`,
`feature_importance.png/.csv`, `predictions.csv` (December), `errors.csv`, `train_log.txt`.

## Caveats
* One year of data: the winter pattern is learned from Jan, Feb and Nov only; holidays are inferred from consumption.
* Predictions need the preceding readings (ideally a week); a single isolated row cannot be classified well.
* A context model that also reads later readings of the same day scores 0.999, but it is not real-time, so it is reported
  only as an upper bound.
* The brief says the date is "taken on the first of the month"; the file actually contains every 15 minutes of 2018.
