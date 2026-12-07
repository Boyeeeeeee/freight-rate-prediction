"""Two-stage freight rate model.

Stage 1 is LightGBM on the load features (distance, equipment, weight,
coordinates). It's trained on rate per mile relative to that day's average, so
it learns how loads differ from each other without picking up the overall
market level.

Stage 2 is a linear fit on the leftover: the relative market_index features,
the position in the month, the quarter-end ramp, and one level per month.

To predict, both stages are added to a market level. For future months that
level is unknown, so it's the average of the monthly levels seen in training.
Backtests (src/validate.py) showed this was the safest choice.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.features import LOAD_FEATURES, MARKET_FEATURES, target

LGBM_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.07,
    num_leaves=31,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.9,
    random_state=42,
    verbose=-1,
)


class FreightRateModel:
    def __init__(self, **lgbm_overrides):
        self.load_model = lgb.LGBMRegressor(**{**LGBM_PARAMS, **lgbm_overrides})
        self.market_coef: pd.Series | None = None
        self.month_levels: pd.Series | None = None

    def fit(self, df: pd.DataFrame) -> "FreightRateModel":
        y = target(df)
        day_level = y.groupby(df["date"]).transform("mean")

        # Stage 1: differences between loads, with the daily market level taken out.
        self.load_model.fit(df[LOAD_FEATURES], y - day_level)
        leftover = y - self.load_model.predict(df[LOAD_FEATURES])

        # Stage 2: market and calendar effects, plus one level per month.
        months = df["date"].dt.to_period("M")
        month_dummies = pd.get_dummies(months).astype(float)
        X = np.column_stack([df[MARKET_FEATURES].to_numpy(), month_dummies.to_numpy()])
        coef, *_ = np.linalg.lstsq(X, leftover.to_numpy(), rcond=None)

        n = len(MARKET_FEATURES)
        self.market_coef = pd.Series(coef[:n], index=MARKET_FEATURES)
        self.month_levels = pd.Series(coef[n:], index=month_dummies.columns)
        return self

    @property
    def future_level(self) -> float:
        return float(self.month_levels.mean())

    def predict_log_rpm(self, df: pd.DataFrame, level: float | None = None) -> np.ndarray:
        level = self.future_level if level is None else level
        load_part = self.load_model.predict(df[LOAD_FEATURES])
        market_part = df[MARKET_FEATURES].to_numpy() @ self.market_coef.to_numpy()
        return load_part + market_part + level

    def predict(self, df: pd.DataFrame, level: float | None = None) -> np.ndarray:
        """Predicted posted rate in dollars."""
        return np.exp(self.predict_log_rpm(df, level)) * df["distance"].to_numpy()
