"""Shared cleaning + feature engineering for the freight-rate project."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
TARGET = "posted_rate"
EQUIP = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}


def load_train() -> pd.DataFrame:
    return pd.read_csv(DATA / "train_test.csv", parse_dates=["date"])


def load_validation() -> pd.DataFrame:
    return pd.read_csv(DATA / "validation.csv", parse_dates=["date"])


def haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


class Cleaner:
    """Fitted on training rows only; applied to any frame (train, holdout, validation)."""

    def __init__(self, daily_market: pd.DataFrame):
        # daily_market: per-date mean market_index / quote_signal built from *features only*
        # (no labels), so using it for later dates does not leak the target.
        self.daily = daily_market

    def fit(self, df: pd.DataFrame) -> "Cleaner":
        d = df.copy()
        d["weight"] = d["weight"].abs()
        self.weight_median = d.groupby("equipment")["weight"].median().to_dict()
        self.weight_global = float(d["weight"].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        # 1) negative weights are sign errors (|min| == max == 47,500) -> abs
        d["weight_was_negative"] = (d["weight"] < 0).astype(int)
        d["weight"] = d["weight"].abs()
        # 2) missing weight -> median of that equipment type
        d["weight_missing"] = d["weight"].isna().astype(int)
        d["weight"] = d["weight"].fillna(d["equipment"].map(self.weight_median)).fillna(self.weight_global)
        # 3) missing market_index -> mean of that day's other loads (index is a daily series)
        d["market_missing"] = d["market_index"].isna().astype(int)
        daily_mi = d["date"].map(self.daily["market_index"])
        d["market_index"] = d["market_index"].fillna(daily_mi)
        # 4) the index is really a DAILY series (between-day std 0.17 vs within-day 0.025) and the
        #    per-row wobble has no relation to rate, so also expose smoothed daily versions
        d["market_daily"] = d["date"].map(self.daily["market_index"])
        d["market_7d"] = d["date"].map(self.daily["market_index"].rolling(7, center=True, min_periods=1).mean())
        d["market_30d"] = d["date"].map(self.daily["market_index"].rolling(30, center=True, min_periods=1).mean())
        d["quote_daily"] = d["date"].map(self.daily["quote_signal"].rolling(7, center=True, min_periods=1).mean())
        return d


def build_daily_market(*frames: pd.DataFrame) -> pd.DataFrame:
    allf = pd.concat([f[["date", "market_index", "quote_signal"]] for f in frames])
    daily = allf.groupby("date")[["market_index", "quote_signal"]].mean()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    return daily.reindex(full).interpolate(limit_direction="both")


def make_features(d: pd.DataFrame, fix_distance: bool = True) -> pd.DataFrame:
    X = pd.DataFrame(index=d.index)
    hav = haversine(d.pickup_lat, d.pickup_lon, d.delivery_lat, d.delivery_lon)
    dist = d["distance"].copy()
    if fix_distance:
        # a few rows have road distance >1.5x the straight line (typical ratio is ~1.18) -> data error
        bad = dist / hav > 1.5
        dist = dist.where(~bad, hav * 1.18)
        X["distance_fixed"] = bad.astype(int)
    X["distance"] = dist
    X["log_distance"] = np.log(dist)
    X["haversine"] = hav
    X["route_ratio"] = dist / hav
    X["equipment"] = d["equipment"].map(EQUIP)
    X["weight"] = d["weight"]
    X["weight_missing"] = d["weight_missing"]
    X["market_index"] = d["market_index"]
    X["quote_signal"] = d["quote_signal"]
    X["market_daily"] = d["market_daily"]
    X["market_7d"] = d["market_7d"]
    X["market_30d"] = d["market_30d"]
    X["quote_daily"] = d["quote_daily"]
    for c in ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]:
        X[c] = d[c]
    X["dlat"] = d.delivery_lat - d.pickup_lat
    X["dlon"] = d.delivery_lon - d.pickup_lon
    X["dow"] = d["date"].dt.dayofweek
    X["dom"] = d["date"].dt.day
    return X


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = y_pred - y_true
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAPE_%": float(np.mean(np.abs(err) / y_true) * 100),
        "WAPE_%": float(np.sum(np.abs(err)) / np.sum(y_true) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y_true - y_true.mean()) ** 2)),
    }
