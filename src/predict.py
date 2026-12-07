"""Train the final model on all clean Jan-Oct data and write both prediction files.

    validation_predictions.csv           load_id,predicted_rate for the 12,000 validation loads
    data/december_chart_inputs.csv       the predicted_rate column filled in, nothing else changed

Run from the repo root:  python -m src.predict
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data import DATA_DIR, clean_train, clean_validation, load_train, load_validation
from src.features import build_features
from src.model import FreightRateModel

ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
TEMPLATE_PATH = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_PATH = DATA_DIR / "december_chart_inputs.csv"


def predict_validation(model: FreightRateModel, weight_fill: dict[str, float]) -> pd.DataFrame:
    validation = build_features(clean_validation(load_validation(), weight_fill))
    predicted = pd.Series(model.predict(validation), index=validation["load_id"])

    # Fill the template so the row order and IDs are exactly what Spotter sent.
    template = pd.read_csv(TEMPLATE_PATH)
    template["predicted_rate"] = template["load_id"].map(predicted).round(2)
    return template


def december_market_index() -> pd.Series:
    """Daily average market_index for December, taken from the validation file.

    The chart rows don't come with market_index. The fairest value for the fixed
    lane on a given day is the market everyone else saw that day, which is the
    average over that day's validation loads.
    """
    validation = load_validation()
    validation["market_index"] = validation["market_index"].fillna(
        validation.groupby("date")["market_index"].transform("mean")
    )
    return validation.groupby("date")["market_index"].mean()


def city_coordinates(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    pickups = train[["pickup", "pickup_lat", "pickup_lon"]].set_axis(["city", "lat", "lon"], axis=1)
    deliveries = train[["delivery", "delivery_lat", "delivery_lon"]].set_axis(["city", "lat", "lon"], axis=1)
    coords = pd.concat([pickups, deliveries]).drop_duplicates("city").set_index("city")
    return {city: (row.lat, row.lon) for city, row in coords.iterrows()}


def predict_december(model: FreightRateModel, coords: dict[str, tuple[float, float]]) -> pd.DataFrame:
    chart = pd.read_csv(DECEMBER_PATH)
    rows = chart.drop(columns="predicted_rate").copy()
    rows["date"] = pd.to_datetime(rows["date"])
    rows["pickup_lat"], rows["pickup_lon"] = zip(*rows["pickup"].map(coords))
    rows["delivery_lat"], rows["delivery_lon"] = zip(*rows["delivery"].map(coords))
    rows["market_index"] = rows["date"].map(december_market_index())

    chart["predicted_rate"] = model.predict(build_features(rows)).round(2)
    return chart


def check_outputs(predictions: pd.DataFrame, december: pd.DataFrame) -> None:
    assert list(predictions.columns) == ["load_id", "predicted_rate"]
    assert len(predictions) == 12_000 and predictions["load_id"].is_unique
    assert predictions["predicted_rate"].notna().all() and (predictions["predicted_rate"] > 0).all()
    assert len(december) == 31 and december["predicted_rate"].notna().all()
    assert (december["predicted_rate"] > 0).all()


def main() -> None:
    train, weight_fill = clean_train(load_train())
    print(f"Training on {len(train):,} clean loads ({train['date'].min():%b %d} to {train['date'].max():%b %d})")
    model = FreightRateModel().fit(build_features(train))

    predictions = predict_validation(model, weight_fill)
    december = predict_december(model, city_coordinates(train))
    check_outputs(predictions, december)

    predictions.to_csv(PREDICTIONS_PATH, index=False)
    december.to_csv(DECEMBER_PATH, index=False)

    rates = predictions["predicted_rate"]
    print(f"Wrote {PREDICTIONS_PATH.name}: {len(predictions):,} loads, "
          f"median ${rates.median():,.0f}, range ${rates.min():,.0f} to ${rates.max():,.0f}")
    dec = december["predicted_rate"]
    print(f"Filled {DECEMBER_PATH.name}: Dec 1 ${dec.iloc[0]:,.2f}, Dec 31 ${dec.iloc[-1]:,.2f}, "
          f"range ${dec.min():,.2f} to ${dec.max():,.2f}")


if __name__ == "__main__":
    main()
