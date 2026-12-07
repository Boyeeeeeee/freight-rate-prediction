"""Quick look at the raw data. Prints the numbers behind reports/data_notes.md
and saves the figures to reports/figures/.

Run from the repo root:  python -m src.explore
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import flag_rate_outliers, load_train, load_validation

FIG_DIR = Path(__file__).resolve().parent.parent / "reports" / "figures"
EQUIPMENT_COLORS = {"Dry Van": "#064A56", "Reefer": "#D1793A", "Flatbed": "#7A9E3B"}


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(h))


def section(title: str) -> None:
    print(f"\n== {title} ==")


def describe(train: pd.DataFrame, val: pd.DataFrame) -> None:
    section("Shape and date range")
    print(f"train: {len(train):,} rows, {train['date'].min():%Y-%m-%d} to {train['date'].max():%Y-%m-%d}")
    print(f"validation: {len(val):,} rows, {val['date'].min():%Y-%m-%d} to {val['date'].max():%Y-%m-%d}")

    section("Missing values")
    print(pd.DataFrame({"train": train.isna().sum(), "validation": val.isna().sum()}).query("train > 0 or validation > 0"))

    section("Negative weights")
    neg = train.loc[train["weight"] < 0, "weight"].abs()
    pos = train.loc[train["weight"] > 0, "weight"]
    print(f"train: {len(neg)}, validation: {(val['weight'] < 0).sum()}")
    print(f"median |negative| = {neg.median():,.0f} lb vs median positive = {pos.median():,.0f} lb")

    section("Cities")
    train_cities = set(train["pickup"]) | set(train["delivery"])
    val_cities = set(val["pickup"]) | set(val["delivery"])
    unseen = sorted(val_cities - train_cities)
    touches = val["pickup"].isin(unseen) | val["delivery"].isin(unseen)
    print(f"{len(train_cities)} cities in train, {len(val_cities)} in validation")
    print(f"unseen in train: {', '.join(unseen)}")
    print(f"validation loads touching an unseen city: {touches.sum():,}")

    section("Distance vs straight-line distance")
    straight = haversine_miles(train["pickup_lat"], train["pickup_lon"], train["delivery_lat"], train["delivery_lon"])
    ratio = train["distance"] / straight
    print(f"road/straight-line ratio, median {ratio.median():.2f} (loads over 400 straight miles: "
          f"{ratio[straight > 400].min():.2f}-{ratio[straight > 400].max():.2f})")
    print(f"loads at the 70-mile minimum: {(train['distance'] == 70).sum()}")

    section("Rate outliers")
    rpm = train["posted_rate"] / train["distance"]
    print(f"rate per mile: median ${rpm.median():.2f}, min ${rpm.min():.2f}, max ${rpm.max():.2f}")
    flagged = flag_rate_outliers(train)
    print(f"flagged as bad labels: {flagged.sum()} ({flagged.mean():.1%})")

    section("Market signals by month")
    monthly = pd.concat([train.assign(split="train"), val.assign(split="validation")])
    monthly["month"] = monthly["date"].dt.to_period("M")
    summary = monthly.groupby("month").agg(
        loads=("load_id", "size"),
        market_index=("market_index", "mean"),
        quote_signal=("quote_signal", "mean"),
    )
    summary["median_rate_per_mile"] = (train["posted_rate"] / train["distance"]).groupby(
        train["date"].dt.to_period("M")
    ).median()
    print(summary.round(3))

    section("Daily correlation with median rate per mile (train)")
    daily = train.assign(rpm=rpm).groupby("date").agg(
        rpm=("rpm", "median"), market_index=("market_index", "mean"), quote_signal=("quote_signal", "mean")
    )
    print(daily.corr()["rpm"].drop("rpm").round(2))
    for label, (start, end) in {"Jan-Jul": ("2025-01", "2025-07"), "Aug-Oct": ("2025-08", "2025-10")}.items():
        window = daily.loc[start:end]
        print(f"{label}: rate per mile vs market_index r = {window['rpm'].corr(window['market_index']):.2f}")

    section("Weekly cycle in market_index")
    weekday = train.groupby(train["date"].dt.day_name())["market_index"].mean()
    print(weekday.reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]).round(3))

    section("Weight limits")
    print(f"positive weights run {train.loc[train['weight'] > 0, 'weight'].min():,.0f} to {train['weight'].max():,.0f} lb; "
          f"{(train['weight'] == 47_500).sum():,} loads sit exactly at 47,500 lb")


def plot_rate_vs_distance(train: pd.DataFrame) -> None:
    clean = train.loc[~flag_rate_outliers(train)]
    sample = clean.sample(6000, random_state=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    for equipment, group in sample.groupby("equipment"):
        ax.scatter(group["distance"], group["posted_rate"], s=4, alpha=0.35,
                   color=EQUIPMENT_COLORS[equipment], label=equipment)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Distance (miles)")
    ax.set_ylabel("Posted rate ($)")
    ax.set_title("Rate grows almost in proportion to distance", loc="left")
    ax.legend(markerscale=3, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rate_vs_distance.png", dpi=150)
    plt.close(fig)


def plot_rate_outliers(train: pd.DataFrame) -> None:
    rpm = train["posted_rate"] / train["distance"]
    lane_median = rpm.groupby([train["pickup"], train["delivery"]]).transform("median")
    ratio = rpm / lane_median
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(ratio, bins=np.logspace(np.log10(0.15), np.log10(6), 120), color="#064A56")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for cut in (1 / 1.6, 1.6):
        ax.axvline(cut, color="#C0392B", linestyle="--", linewidth=1)
    ax.set_xlabel("Rate per mile / lane median rate per mile")
    ax.set_ylabel("Loads (log scale)")
    ax.set_title("A small group of labels sits 2-5x away from their lane", loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "rate_outliers.png", dpi=150)
    plt.close(fig)


def plot_market_over_time(train: pd.DataFrame, val: pd.DataFrame) -> None:
    rpm = (train["posted_rate"] / train["distance"]).groupby(train["date"]).median()
    mi_train = train.groupby("date")["market_index"].mean()
    mi_val = val.groupby("date")["market_index"].mean()

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    ax1.plot(rpm.index, rpm.values, color="#064A56", linewidth=1.2, label="Median rate per mile (train)")
    ax1.set_ylabel("Median $ per mile", color="#064A56")
    ax2 = ax1.twinx()
    ax2.plot(mi_train.index, mi_train.values, color="#D1793A", linewidth=1, alpha=0.8, label="market_index (train)")
    ax2.plot(mi_val.index, mi_val.values, color="#D1793A", linewidth=1, linestyle=":", label="market_index (validation)")
    ax2.set_ylabel("Daily mean market_index", color="#D1793A")
    ax1.axvline(val["date"].min(), color="grey", linestyle="--", linewidth=1)
    ax1.set_title("Rates tracked market_index until July, then the link weakened", loc="left")
    lines = ax1.get_legend_handles_labels()[0] + ax2.get_legend_handles_labels()[0]
    labels = ax1.get_legend_handles_labels()[1] + ax2.get_legend_handles_labels()[1]
    ax1.legend(lines, labels, frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "market_over_time.png", dpi=150)
    plt.close(fig)


def plot_weight(train: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(train["weight"].dropna(), bins=120, color="#064A56")
    ax.set_xlabel("Weight (lb)")
    ax.set_ylabel("Loads")
    ax.set_title("Negative weights mirror the real ones, so they're sign errors", loc="left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "weight_distribution.png", dpi=150)
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    train, val = load_train(), load_validation()
    describe(train, val)
    plot_rate_vs_distance(train)
    plot_rate_outliers(train)
    plot_market_over_time(train, val)
    plot_weight(train)
    print(f"\nFigures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()
