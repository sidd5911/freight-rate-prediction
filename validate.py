"""Time-based (rolling-origin) validation. Run:  python src/validate.py"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *
from models import *

# Always train on the past, validate on the next 2 months (the real task is Jan-Oct -> Nov-Dec).
FOLDS = [("2025-04-30", "2025-05-01", "2025-06-30"),
         ("2025-06-30", "2025-07-01", "2025-08-31"),
         ("2025-08-31", "2025-09-01", "2025-10-31")]


def baseline(tr, te):
    """Median rate-per-mile by equipment x distance bucket."""
    def key(d):
        return d["equipment"] + "_" + pd.cut(d["distance"], [0, 300, 600, 1000, 1500, 2200, 5000]).astype(str)
    rpm = (tr[TARGET] / tr["distance"]).groupby(key(tr)).median()
    return (te["distance"] * key(te).map(rpm).fillna(rpm.median())).values


def main():
    raw, val = load_train(), load_validation()
    daily = build_daily_market(raw, val)
    rows = []
    for tr_end, a, b in FOLDS:
        tr_raw, te_raw = raw[raw.date <= tr_end], raw[(raw.date >= a) & (raw.date <= b)]
        cl = Cleaner(daily).fit(tr_raw)
        tr, te = cl.transform(tr_raw), cl.transform(te_raw)
        Xtr, Xte = make_features(tr), make_features(te)
        y = np.log(tr[TARGET])
        P = {"baseline (median $/mile)": baseline(tr, te)}
        rd = make_pipeline(StandardScaler(), Ridge(1.0)).fit(Xtr[BASE], y)
        P["ridge"] = np.exp(rd.predict(Xte[BASE]))
        rm = RateModel().fit(Xtr, y, tr["date"])
        for n, m in rm.models_.items():
            P[f"gbm {n}"] = np.exp(m.predict(Xte[FEATURE_SETS[n]]))
        P["FINAL ensemble"] = rm.predict(Xte)
        for n, p in P.items():
            rows.append({"test_period": f"{a}..{b}", "model": n, **metrics(te[TARGET], p)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "validation_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(res.round(2).to_string(index=False))
    print("\nMean over 3 folds:\n", res.groupby("model")[["MAE", "RMSE", "MAPE_%", "WAPE_%", "R2"]].mean().round(2))


if __name__ == "__main__":
    main()
