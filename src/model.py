"""Freight rate model.

The core is a two-stage model (TwoStageModel):

  Stage 1 is LightGBM on the load features (distance, equipment, weight,
  coordinates, and optionally the pickup and delivery city). It learns how
  loads differ from each other, not the overall market level.

  Stage 2 is a linear fit for the market and calendar effects: market_index
  relative to its day and month, position in the month, the quarter-end
  ramp, and one level per month.

The two stages are fitted in turn twice (backfitting). The first pass of stage
1 only has the daily average to remove. The second pass sees the stage 2
effects taken out properly, so it isn't trying to explain market noise.

For future months the market level is unknown, so it's the average of the
monthly levels seen in training. Backtests (src/validate.py) showed this was
the safest choice.

The final model (RateModel) is two of these. Knowing the actual pickup and
delivery city helps on lanes between cities we've seen, but it can't help (and
in testing it hurt) for cities that never appear in training. So loads between
two known cities go to the model with city names, and loads touching a new city
go to the model that only uses coordinates.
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
BACKFIT_ROUNDS = 2
CITY_FEATURES = ["pickup_city", "delivery_city"]


class TwoStageModel:
    def __init__(self, use_city_names: bool = False, backfit_rounds: int = BACKFIT_ROUNDS, **lgbm_overrides):
        self.use_city_names = use_city_names
        self.backfit_rounds = backfit_rounds
        self.load_model = lgb.LGBMRegressor(**{**LGBM_PARAMS, **lgbm_overrides})
        self.cities: list[str] = []
        self.market_coef: pd.Series | None = None
        self.month_levels: pd.Series | None = None

    # -- features ------------------------------------------------------------

    def _load_features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = df[LOAD_FEATURES].copy()
        if self.use_city_names:
            # Fixed category list from training, so codes mean the same city at predict time.
            X["pickup_city"] = pd.Categorical(df["pickup"], categories=self.cities)
            X["delivery_city"] = pd.Categorical(df["delivery"], categories=self.cities)
        return X

    # -- fit / predict ---------------------------------------------------------

    def fit(self, df: pd.DataFrame) -> "TwoStageModel":
        self.cities = sorted(set(df["pickup"]) | set(df["delivery"]))
        X_load = self._load_features(df)
        y = target(df)

        month_dummies = pd.get_dummies(df["date"].dt.to_period("M")).astype(float)
        X_market = np.column_stack([df[MARKET_FEATURES].to_numpy(), month_dummies.to_numpy()])

        # First pass: take out each day's average. Later passes: take out stage 2's fit.
        market_part = y.groupby(df["date"]).transform("mean").to_numpy()
        for _ in range(self.backfit_rounds):
            self.load_model.fit(X_load, y - market_part)
            leftover = y.to_numpy() - self.load_model.predict(X_load)
            coef, *_ = np.linalg.lstsq(X_market, leftover, rcond=None)
            market_part = X_market @ coef

        n = len(MARKET_FEATURES)
        self.market_coef = pd.Series(coef[:n], index=MARKET_FEATURES)
        self.month_levels = pd.Series(coef[n:], index=month_dummies.columns)
        return self

    @property
    def future_level(self) -> float:
        return float(self.month_levels.mean())

    def predict_log_rpm(self, df: pd.DataFrame, level: float | None = None) -> np.ndarray:
        level = self.future_level if level is None else level
        load_part = self.load_model.predict(self._load_features(df))
        market_part = df[MARKET_FEATURES].to_numpy() @ self.market_coef.to_numpy()
        return load_part + market_part + level

    def predict(self, df: pd.DataFrame, level: float | None = None) -> np.ndarray:
        """Predicted posted rate in dollars."""
        return np.exp(self.predict_log_rpm(df, level)) * df["distance"].to_numpy()


class RateModel:
    """Final model: city names where both cities are known, coordinates otherwise."""

    def __init__(self, **kwargs):
        self.with_cities = TwoStageModel(use_city_names=True, **kwargs)
        self.coords_only = TwoStageModel(use_city_names=False, **kwargs)

    def fit(self, df: pd.DataFrame) -> "RateModel":
        self.with_cities.fit(df)
        self.coords_only.fit(df)
        return self

    def known_route(self, df: pd.DataFrame) -> np.ndarray:
        known = set(self.with_cities.cities)
        return (df["pickup"].isin(known) & df["delivery"].isin(known)).to_numpy()

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        known = self.known_route(df)
        predicted = np.empty(len(df))
        if known.any():
            predicted[known] = self.with_cities.predict(df.loc[known])
        if (~known).any():
            predicted[~known] = self.coords_only.predict(df.loc[~known])
        return predicted
