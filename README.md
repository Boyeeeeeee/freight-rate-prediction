# Freight Rate Prediction (Spotter ML Engineer assessment)

This repo predicts the posted rate (in dollars) for truckloads, given the lane, distance,
equipment, weight, pickup date and two market signals. It's my solution to Spotter's
freight rate assessment.

The data files and the assessment brief aren't in this repo because they belong to Spotter.
Before running anything, copy the four CSVs into `data/` as described in `data/README.md`.

## Project layout

```
.
├── data/
│   ├── README.md                             # which files go here
│   ├── train_test.csv                        # 48,000 labelled loads, Jan to Oct 2025
│   ├── validation.csv                        # 12,000 unlabelled loads, Nov to Dec 2025
│   ├── validation_predictions_template.csv   # load_id list to fill in
│   └── december_chart_inputs.csv             # one fixed lane, every day of December
├── src/
│   ├── data.py                               # loading and cleaning rules
│   ├── explore.py                            # exploration: prints stats, saves figures
│   ├── features.py                           # model features
│   ├── model.py                              # two-stage model (LightGBM + linear market layer), routing
│   ├── validate.py                           # time-based backtest and baselines
│   └── predict.py                            # final training run, writes both prediction files
├── reports/
│   ├── data_notes.md                         # what I found in the data and how I cleaned it
│   ├── Freight_Rate_Report.docx              # submission report: validation approach, results, December chart
│   ├── validation.md                         # how I validated, and the results
│   ├── backtest_results.csv                  # per-fold scores from src/validate.py
│   ├── new_city_check.csv                    # unseen-city test
│   ├── december_chart.md                     # what the December chart shows and why
│   └── figures/                              # charts from src/explore.py
├── scorer_results/
│   └── candidate_december.png                # December chart made by score.py
├── validation_predictions.csv                # final predictions, load_id,predicted_rate
├── score.py                                  # Spotter's scorer, unchanged
└── requirements.txt
```

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Exploring the data

```bash
python -m src.explore
```

This prints the summary numbers and saves four charts to `reports/figures/`. The findings and
every cleaning decision are written up in [`reports/data_notes.md`](reports/data_notes.md).
In short:

- Training covers Jan to Oct 2025 and validation covers Nov to Dec, so validation has to be time-based.
- Negative weights (sign errors) are flipped, and missing weights are filled with the equipment median.
- Missing `market_index` values are filled with the same-day average.
- 677 loads (1.4%) priced 2.5 to 5 times away from their lane's norm are dropped from training.
- Eight validation cities never appear in training, so the model can't rely on city names.
- `market_index` tracked rates closely until July and much less after, which is the main risk when predicting ahead.

## Validation

```bash
python -m src.validate
```

The labelled data ends in October and the loads to predict are in November and December, so I
validate forward in time, not with a random split. Each fold trains on every month before the
test month (Jan–Jul to Aug, Jan–Aug to Sep, Jan–Sep to Oct). Average results:

| Model | MAPE | MAE |
|---|---|---|
| Lane median $/mile x distance | 3.70% | $87 |
| Single LightGBM on the raw columns | 3.57% | $80 |
| Two-stage, coordinates only | 1.61% | $37 |
| **Two-stage + city names where known (final)** | **1.56%** | **$36** |

The final model has two stages:

1. **LightGBM** learns how loads differ from each other (distance, equipment, weight, pickup and
   delivery coordinates and city names). It's trained on log rate per mile with the day's market
   effect taken out.
2. **A linear layer** adds the market and calendar effects: `market_index` relative to its day
   and month, position in the month, and a ramp in quarter-end months. The overall price level for
   future months is the average monthly level seen in training.

The stages are fitted in turn twice (backfitting). Eight validation cities never appear in training,
so loads touching them go to a copy of the model trained without city names, which uses only
coordinates. In a backtest with 8 cities held out, those loads scored 1.78% MAPE, against 1.59% for
the rest. The full reasoning is in [`reports/validation.md`](reports/validation.md).

## Making the predictions

```bash
python -m src.predict
```

This takes under a minute. It trains the final model on all 47,323 clean loads from January to
October, then writes:

- `validation_predictions.csv`: the template filled in for all 12,000 validation loads, in the same
  order, with exactly the columns `load_id,predicted_rate`
- `data/december_chart_inputs.csv`: the same file with its `predicted_rate` column filled in. Nothing
  else changes. It's in `data/`, so it isn't committed, but rerunning the script recreates it.

The December chart rows don't include `market_index`. For each day I use the average `market_index`
of that day's loads in `validation.csv`, so the fixed lane sees the same market as every other load
that day. Validation weights and missing `market_index` values are fixed with the same rules used in
training.

Quick sanity check: real Lexington to Fort Wayne dry van loads from August to October priced at
$790–$841 for 360 miles. The model's December predictions for that lane run from $804 to $866,
rising toward the end of the month like the earlier quarter-end months did.

## Report

[`reports/Freight_Rate_Report.docx`](reports/Freight_Rate_Report.docx) is the submitted report. It
covers the data issues, how I split and validated the data, the results table, the final model and
the December chart. The Markdown files in `reports/` go into more detail on each part.

## Running the scorer

When both prediction files exist, run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

It checks both files and saves the December chart to `scorer_results/candidate_december.png`.
Spotter calculates the real validation score on their side after submission.

Both files pass the scorer. The chart is committed, and
[`reports/december_chart.md`](reports/december_chart.md) explains its shape. Prices climb through December,
the same quarter-end rise seen in March, June and September, with a weekly wave on top that follows
`market_index` and peaks on Thursdays. Holidays aren't modelled because the training
data shows no holiday effect to learn from.

## Progress

- [x] Project setup: scorer added, data kept out of git
- [x] Data exploration and cleaning
- [x] Time-based validation and baseline
- [x] Final model and predictions
- [x] December chart (scorer passes)
- [x] Model improvements (backfitting, city names where known): 1.63% to 1.56% MAPE
- [x] Report (DOCX)
- [ ] Loom video and GitHub push
