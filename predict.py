"""Fit on ALL labeled data, predict validation.csv + December chart rows.  Run: python src/predict.py"""
from __future__ import annotations
import numpy as np
import pandas as pd
from common import *
from models import *


def main():
    raw, val = load_train(), load_validation()
    daily = build_daily_market(raw, val)
    cl = Cleaner(daily).fit(raw)
    tr = cl.transform(raw)
    Xtr, y = make_features(tr), np.log(tr[TARGET])
    model = RateModel().fit(Xtr, y, tr["date"])
    print(f"trained on {int(model.keep_.sum())}/{len(tr)} rows (label outliers removed: {int((~model.keep_).sum())})")

    # ---- 1) validation.csv -> validation_predictions.csv
    v = cl.transform(val)
    pred = model.predict(make_features(v))
    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    out = template[["load_id"]].merge(pd.DataFrame({"load_id": val.load_id, "predicted_rate": pred.round(2)}), on="load_id", how="left")
    assert out.predicted_rate.notna().all() and len(out) == 12000
    out.to_csv(ROOT / "validation_predictions.csv", index=False)
    print("wrote validation_predictions.csv", out.predicted_rate.describe().round(1).to_dict())

    # ---- 2) December chart rows (market_index / quote_signal are NOT given -> use the daily values
    #         observed in validation.csv for each December date)
    dec = pd.read_csv(DATA / "december_chart_inputs.csv", parse_dates=["date"])
    coords = pd.concat([raw[["pickup", "pickup_lat", "pickup_lon"]].rename(columns=lambda c: c.replace("pickup", "city")),
                        raw[["delivery", "delivery_lat", "delivery_lon"]].rename(columns=lambda c: c.replace("delivery", "city"))]
                       ).drop_duplicates("city").set_index("city")
    d = dec.copy()
    for side in ["pickup", "delivery"]:
        d[f"{side}_lat"] = d[side].map(coords["city_lat"]); d[f"{side}_lon"] = d[side].map(coords["city_lon"])
    assert d[["pickup_lat", "delivery_lat"]].notna().all().all()
    d["market_index"] = d["date"].map(daily["market_index"]); d["quote_signal"] = d["date"].map(daily["quote_signal"])
    d = cl.transform(d)
    dec["predicted_rate"] = model.predict(make_features(d)).round(2)
    dec["date"] = dec["date"].dt.strftime("%Y-%m-%d")
    dec.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print(dec[["date", "predicted_rate"]].describe().round(1).to_string())


if __name__ == "__main__":
    main()
