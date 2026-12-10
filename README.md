# Freight Rate Prediction

Predicts `posted_rate` for truckload freight. Train on Jan–Oct 2025, predict Nov–Dec 2025.

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/validate.py      # time-based validation -> outputs/validation_results.csv
python src/predict.py       # writes validation_predictions.csv + fills data/december_chart_inputs.csv
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```
Chart: `scorer_results/candidate_december.png`

## Approach
* **Split:** time-based. `validation.csv` is Nov–Dec and train is Jan–Oct, so random K-fold would leak the future.
  Rolling-origin folds (train→next 2 months): →May-Jun, →Jul-Aug, →Sep-Oct.
* **Data quality fixes:** negative weights (sign errors) → abs; missing weight → median by equipment;
  missing market_index → that day's mean; ~1% impossible road distances (>1.5× straight-line) → 1.18× straight-line;
  ~1.4% extreme-label rows dropped from training only (6 robust-sigma out-of-fold residual rule).
* **Features:** log distance, haversine, route ratio, equipment, weight, lat/lon, direction, weekday,
  daily-smoothed market index / quote signal. No city-name features (8 cities in Nov–Dec never appear in training).
* **Model:** log(rate) target; ensemble of 2 HistGradientBoosting models (with / without market features),
  recency weights (60-day half-life).
* **December chart:** inputs lack market_index/quote_signal, so the daily averages for each December date from `validation.csv` are used.
