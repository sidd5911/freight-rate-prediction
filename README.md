
# Freight Rate Prediction

Predicts the `posted_rate` of truckload freight loads. The model is trained on
labeled loads from Jan–Oct 2025 and predicts 12,000 unseen loads from Nov–Dec 2025.
It also produces a fixed December 2025 price chart (Lexington → Fort Wayne, Dry Van).

## Results (time-based validation, mean of 3 folds)

| Model | MAE ($) | MAPE |
|---|---|---|
| Baseline (median $/mile by equipment and distance) | 158.67 | 6.96% |
| Ridge regression | 160.68 | 6.68% |
| **Final ensemble (2 gradient boosting models)** | **109.45** | **4.64%** |

RMSE stays around $630 for all models because a small number of extreme,
unpredictable rates in the holdout data dominate squared error.

## Project structure

```
freight-rate-prediction/
├── README.md
├── requirements.txt
├── score.py                       # provided scorer
├── validation_predictions.csv     # final predictions (load_id, predicted_rate)
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv  # filled by predict.py
├── src/
│   ├── common.py                  # cleaning + feature engineering + metrics
│   ├── models.py                  # final model (ensemble)
│   ├── validate.py                # time-based validation
│   └── predict.py                 # final fit + predictions
└── outputs/
    └── validation_results.csv
```

## How to run

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# Mac / Linux:  source .venv/bin/activate
pip install -r requirements.txt

python src/validate.py      # validation results -> outputs/validation_results.csv
python src/predict.py       # writes validation_predictions.csv and fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

The scorer validates both files and creates `scorer_results/candidate_december.png`.

## Approach

### Data split and validation
The training data covers Jan–Oct 2025 and the loads to predict are Nov–Dec 2025,
so a random split would leak future information. Validation is time-based and
rolling: each fold trains only on the past and tests on the following two months.

| Fold | Train | Test |
|---|---|---|
| 1 | up to 30 Apr | May–Jun |
| 2 | up to 30 Jun | Jul–Aug |
| 3 | up to 31 Aug | Sep–Oct |

### Data-quality issues and fixes
- **Negative weights** (292 rows, sign errors): converted to absolute value.
- **Missing weight** (300 rows): filled with the median weight for that equipment type.
- **Missing market_index** (374 rows): filled with the average for that date.
- **Impossible distances** (about 1% of rows, over 1.5x the straight-line distance): replaced with 1.18x the straight-line distance (the typical ratio).
- **Extreme rate outliers** (about 1.4% of rows): removed from training only, using out-of-fold residuals (6 robust standard deviations). Holdout data is never filtered.
- **Unseen cities:** 8 cities in the validation set never appear in training, so city names are not used as features. Coordinates and distance features are used instead.

### Key findings
- Distance and equipment type are the main drivers of rate.
- `market_index` behaves as a daily series (large day-to-day changes, tiny noise within a day), so smoothed daily values are used rather than the noisy per-row value.
- The relationship between market signals and rate shifts over time, so a single model with market features was unstable across folds.

### Features
Log distance, straight-line (haversine) distance, route ratio, equipment, weight,
pickup and delivery coordinates, direction (lat/lon deltas), weekday, and
daily-smoothed market index and quote signal.

### Model
Ensemble of two scikit-learn `HistGradientBoostingRegressor` models predicting
log(rate):
1. Lane/load features only (robust to market shifts).
2. Same features plus daily market features (captures market-level moves).

Predictions are averaged. Recent loads get higher training weight (60-day half-life).
The ensemble was the most stable model across all three time folds.

### December chart
The December input file has no `market_index` or `quote_signal`, so the daily
averages for each December date from `validation.csv` are used. All other inputs
are fixed: Lexington → Fort Wayne, 360 miles, Dry Van, 32,000 lb.

## Output files
- `validation_predictions.csv`: columns `load_id,predicted_rate` (12,000 rows)
- `data/december_chart_inputs.csv`: December predictions (31 rows)
- `scorer_results/candidate_december.png`: December chart
