"""Time-based validation.

The validation file is Nov to Dec 2025 and all labelled data comes before it,
so the honest test is to predict months the model hasn't seen yet. Each fold
trains on every month before the test month:

    train Jan-Jul -> test Aug
    train Jan-Aug -> test Sep
    train Jan-Sep -> test Oct

Every model is compared on the same folds. Scores are on the cleaned test
loads. MAE is also reported with the bad labels left in, to show what they do
to the numbers.

A second check holds out 8 random cities completely, to see how the model copes
with the 8 new cities in the validation file. Loads touching a held-out city are
routed to the coordinates-only model, the same way the real new cities are.

Run from the repo root:  python -m src.validate
"""
from __future__ import annotations

from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.data import clean_train, fix_market_index, fix_weight, flag_rate_outliers, load_train
from src.features import LOAD_FEATURES, build_features
from src.model import LGBM_PARAMS, RateModel, TwoStageModel

REPORT_DIR = Path(__file__).resolve().parent.parent / "reports"
TEST_MONTHS = [8, 9, 10]


# ---- baselines -------------------------------------------------------------

def equipment_rpm_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile for each equipment type, times distance."""
    rpm = (train["posted_rate"] / train["distance"]).groupby(train["equipment"], observed=True).median()
    return test["equipment"].astype(str).map(rpm).to_numpy() * test["distance"].to_numpy()


def lane_rpm_baseline(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Median rate per mile on the same lane, adjusted for equipment. Falls back
    to the equipment baseline for lanes with no history."""
    rpm = train["posted_rate"] / train["distance"]
    lane_median = rpm.groupby([train["pickup"], train["delivery"]]).median()
    lane_for_row = rpm.groupby([train["pickup"], train["delivery"]]).transform("median")
    equipment_factor = (rpm / lane_for_row).groupby(train["equipment"], observed=True).median()

    lanes = pd.MultiIndex.from_frame(test[["pickup", "delivery"]])
    pred_rpm = lane_median.reindex(lanes).to_numpy() * test["equipment"].astype(str).map(equipment_factor).to_numpy()
    fallback = equipment_rpm_baseline(train, test) / test["distance"].to_numpy()
    pred_rpm = np.where(np.isnan(pred_rpm), fallback, pred_rpm)
    return pred_rpm * test["distance"].to_numpy()


def single_lgbm(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """The obvious approach: one LightGBM on every column as given, raw
    market_index and quote_signal included."""
    cols = LOAD_FEATURES + ["market_index", "quote_signal"]
    model = lgb.LGBMRegressor(**LGBM_PARAMS)
    model.fit(train[cols], np.log(train["posted_rate"] / train["distance"]))
    return np.exp(model.predict(test[cols])) * test["distance"].to_numpy()


BASELINES = {
    "equipment $/mile": equipment_rpm_baseline,
    "lane $/mile": lane_rpm_baseline,
    "single LightGBM (raw features)": single_lgbm,
}


def model_predictions(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Predictions from every model for one fold. The coordinates-only model is
    fitted once and scored two ways, to compare the choice of future level."""
    out = {name: fn(train, test) for name, fn in BASELINES.items()}
    coords = TwoStageModel().fit(train)
    out["two-stage, coords only, last month's level"] = coords.predict(
        test, level=float(coords.month_levels.iloc[-1])
    )
    out["two-stage, coords only"] = coords.predict(test)
    out["two-stage + city names where known (final)"] = RateModel().fit(train).predict(test)
    return out


# ---- scoring ---------------------------------------------------------------

def scores(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = predicted - actual
    return {
        "MAPE %": 100 * np.mean(np.abs(error) / actual),
        "MAE $": np.mean(np.abs(error)),
        "RMSE $": np.sqrt(np.mean(error**2)),
        "bias %": 100 * np.mean(np.log(predicted / actual)),
    }


def prepare_all_rows() -> tuple[pd.DataFrame, pd.Series]:
    """Every labelled row with fixed features, plus a mask of the bad labels.
    Cleaned training sets are made per fold from this."""
    raw = load_train()
    weight_fill = raw.loc[raw["weight"] > 0].groupby("equipment")["weight"].median().to_dict()
    rows = fix_market_index(fix_weight(raw, weight_fill))
    rows = build_features(rows)
    return rows, flag_rate_outliers(rows)


def run_backtest(rows: pd.DataFrame, bad: pd.Series) -> pd.DataFrame:
    month = rows["date"].dt.month
    results = []
    for test_month in TEST_MONTHS:
        train = rows.loc[(month < test_month) & ~bad]
        test = rows.loc[month == test_month]
        is_clean = ~bad.loc[test.index].to_numpy()
        actual = test["posted_rate"].to_numpy()
        for name, predicted in model_predictions(train, test).items():
            fold = scores(actual[is_clean], predicted[is_clean])
            fold["MAE $ (bad labels kept)"] = np.mean(np.abs(predicted - actual))
            results.append({"model": name, "test month": test_month, **fold})
    return pd.DataFrame(results)


def run_new_city_check(rows: pd.DataFrame, bad: pd.Series, seeds=(1, 2, 3)) -> pd.DataFrame:
    """Drop 8 random cities from training (Jan-Aug), then score Sep-Oct loads
    that touch them against loads that don't."""
    clean = rows.loc[~bad]
    cities = sorted(set(clean["pickup"]) | set(clean["delivery"]))
    results = []
    for seed in seeds:
        held_out = set(np.random.default_rng(seed).choice(cities, 8, replace=False))
        touches = clean["pickup"].isin(held_out) | clean["delivery"].isin(held_out)
        is_train = clean["date"].dt.month <= 8
        model = RateModel().fit(clean.loc[is_train & ~touches])
        for label, mask in [("loads with a new city", touches), ("loads between known cities", ~touches)]:
            test = clean.loc[~is_train & mask]
            results.append({"seed": seed, "group": label, "loads": len(test),
                            **scores(test["posted_rate"].to_numpy(), model.predict(test))})
    return pd.DataFrame(results)


def main() -> None:
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)
    rows, bad = prepare_all_rows()

    backtest = run_backtest(rows, bad)
    summary = backtest.groupby("model", sort=False).mean(numeric_only=True).drop(columns="test month")
    by_month = backtest.pivot(index="model", columns="test month", values="MAPE %").reindex(summary.index)
    print("== Backtest, average over Aug/Sep/Oct ==")
    print(summary.round(2))
    print("\n== MAPE % by test month ==")
    print(by_month.round(2))

    cities = run_new_city_check(rows, bad)
    print("\n== New-city check (8 cities held out, test Sep-Oct) ==")
    print(cities.groupby("group")[["loads", "MAPE %", "MAE $"]].mean().round(2))

    final = RateModel().fit(rows.loc[~bad]).with_cities
    print("\n== Final model on all clean Jan-Oct data (city-name model) ==")
    print("market coefficients:")
    print(final.market_coef.round(3).to_string())
    print("monthly levels (log points):")
    print(final.month_levels.round(3).to_string())
    print(f"level used for future months: {final.future_level:.3f}")

    REPORT_DIR.mkdir(exist_ok=True)
    backtest.round(4).to_csv(REPORT_DIR / "backtest_results.csv", index=False)
    cities.round(4).to_csv(REPORT_DIR / "new_city_check.csv", index=False)
    print(f"\nSaved {REPORT_DIR / 'backtest_results.csv'} and {REPORT_DIR / 'new_city_check.csv'}")


if __name__ == "__main__":
    main()
