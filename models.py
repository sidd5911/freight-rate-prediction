"""Final model definition: ensemble of two gradient-boosting models + recency weights."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import KFold
from common import *

BASE = ["distance", "log_distance", "haversine", "route_ratio", "equipment", "weight", "weight_missing",
        "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon", "dlat", "dlon", "distance_fixed", "dow"]
FEATURE_SETS = {
    "A_lane_only": BASE,                                           # robust to market regime shifts
    "B_with_market": BASE + ["market_daily", "quote_daily"],       # captures market-level moves
}
HALF_LIFE_DAYS = 60


def gbm(seed=0):
    return HistGradientBoostingRegressor(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, random_state=seed)


def outlier_mask(X, y, k=6.0):
    """True = keep. Drops rows whose out-of-fold log residual is > k robust sigmas (bad labels)."""
    oof = np.zeros(len(y))
    for a, b in KFold(5, shuffle=True, random_state=0).split(X):
        oof[b] = gbm().fit(X.iloc[a][BASE], y.iloc[a]).predict(X.iloc[b][BASE])
    r = y.values - oof
    mad = np.median(np.abs(r - np.median(r))) * 1.4826
    return np.abs(r - np.median(r)) < k * mad


class RateModel:
    def fit(self, X: pd.DataFrame, y_log: pd.Series, dates: pd.Series):
        self.keep_ = outlier_mask(X, y_log, k=6.0)
        age = (dates.max() - dates).dt.days.values
        w = 0.5 ** (age / HALF_LIFE_DAYS)
        self.models_ = {n: gbm().fit(X[self.keep_][f], y_log[self.keep_], sample_weight=w[self.keep_])
                        for n, f in FEATURE_SETS.items()}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [m.predict(X[FEATURE_SETS[n]]) for n, m in self.models_.items()]
        return np.exp(np.mean(preds, axis=0))
