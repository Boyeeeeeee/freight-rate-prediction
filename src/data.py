"""Loading and cleaning for the freight rate data.

Every cleaning rule here was chosen after looking at the raw files (see
reports/data_notes.md). Feature fixes are applied to both the training data and
the validation data. Rows are only ever dropped from the labelled training data.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# A load whose rate per mile is more than RATE_OUTLIER_FACTOR times above or
# below the typical rate for its lane is treated as a bad label. Clean loads sit
# within roughly +/-12% of their lane, and the bad ones are 2-5x off, so the
# exact cut-off hardly matters.
RATE_OUTLIER_FACTOR = 1.6


def load_raw(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / name, parse_dates=["date"])


def load_train() -> pd.DataFrame:
    return load_raw("train_test.csv")


def load_validation() -> pd.DataFrame:
    return load_raw("validation.csv")


def fix_weight(df: pd.DataFrame, fill_values: dict[str, float]) -> pd.DataFrame:
    """Flip negative weights and fill missing ones with the equipment median.

    The negative weights have the same spread as the positive ones once the sign
    is dropped, so they look like a sign error, not a separate kind of load.
    """
    df = df.copy()
    df["weight_was_negative"] = (df["weight"] < 0).astype(int)
    df["weight_missing"] = df["weight"].isna().astype(int)
    df["weight"] = df["weight"].abs()
    df["weight"] = df["weight"].fillna(df["equipment"].map(fill_values))
    return df


def fix_market_index(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing market_index with the mean for that pickup date.

    market_index varies from load to load, but its daily average tracks the
    daily rate level closely. Loads on the same day are the best guide to a
    missing value. Validation rows are filled from other validation rows on the
    same day, which only uses features and never labels.
    """
    df = df.copy()
    df["market_index_missing"] = df["market_index"].isna().astype(int)
    daily_mean = df.groupby("date")["market_index"].transform("mean")
    df["market_index"] = df["market_index"].fillna(daily_mean)
    df["market_index"] = df["market_index"].fillna(df["market_index"].mean())
    return df


def flag_rate_outliers(df: pd.DataFrame) -> pd.Series:
    """Return True for loads whose rate per mile is far from their lane's norm.

    Comparing against the lane (same pickup and delivery) controls for distance
    and geography. Equipment shifts the rate by about 10-15%, which is well
    inside the tolerance, so it doesn't need its own group.
    """
    rate_per_mile = df["posted_rate"] / df["distance"]
    lane_median = rate_per_mile.groupby([df["pickup"], df["delivery"]]).transform("median")
    ratio = rate_per_mile / lane_median
    return (ratio > RATE_OUTLIER_FACTOR) | (ratio < 1 / RATE_OUTLIER_FACTOR)


def clean_train(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Clean the labelled data. Returns the cleaned frame and the weight fill
    values, which have to be reused on validation."""
    positive = df.loc[df["weight"] > 0]
    weight_fill = positive.groupby("equipment")["weight"].median().to_dict()

    df = fix_weight(df, weight_fill)
    df = fix_market_index(df)
    df = df.loc[~flag_rate_outliers(df)].reset_index(drop=True)
    return df, weight_fill


def clean_validation(df: pd.DataFrame, weight_fill: dict[str, float]) -> pd.DataFrame:
    df = fix_weight(df, weight_fill)
    return fix_market_index(df)
