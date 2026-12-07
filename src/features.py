"""Feature building, shared by validation, training and prediction.

The target is log(rate per mile). Most of what drives it is the load itself
(distance, equipment, weight, where it goes) plus a daily market effect. The
market features are relative on purpose: market_index compared with the same
day, and the day compared with its month. The raw level of market_index drifted
away from rates after July, so it isn't used directly.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Features the gradient boosted model sees (the load itself, no time or market).
LOAD_FEATURES = [
    "log_distance",
    "equipment",
    "weight",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]

# Features the small linear layer sees (market and calendar effects).
MARKET_FEATURES = [
    "mi_vs_day",         # this load's market_index relative to the day's average
    "day_mi_vs_month",   # the day's average market_index relative to its month
    "month_position",    # -0.5 on the 1st, +0.5 on the last day of the month
    "quarter_end_ramp",  # month_position, but only in Mar, Jun, Sep and Dec
]

EQUIPMENT_TYPES = ["Dry Van", "Flatbed", "Reefer"]
QUARTER_END_MONTHS = [3, 6, 9, 12]


def target(df: pd.DataFrame) -> pd.Series:
    """log(rate per mile), the quantity the model learns."""
    return np.log(df["posted_rate"] / df["distance"])


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to a cleaned frame (needs market_index with no gaps).

    Daily and monthly averages come from the frame itself, so pass a whole file
    (all of train or all of validation) rather than a handful of rows.
    """
    df = df.copy()
    df["log_distance"] = np.log(df["distance"])
    df["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT_TYPES)

    log_mi = np.log(df["market_index"])
    day_mean = log_mi.groupby(df["date"]).transform("mean")
    daily = log_mi.groupby(df["date"]).mean()
    month_mean = daily.groupby(daily.index.to_period("M")).mean()
    df["mi_vs_day"] = log_mi - day_mean
    df["day_mi_vs_month"] = day_mean - df["date"].dt.to_period("M").map(month_mean).to_numpy()

    days_in_month = df["date"].dt.days_in_month
    df["month_position"] = (df["date"].dt.day - 1) / (days_in_month - 1) - 0.5
    is_quarter_end = df["date"].dt.month.isin(QUARTER_END_MONTHS)
    df["quarter_end_ramp"] = df["month_position"] * is_quarter_end
    return df
