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
│   └── explore.py                            # exploration: prints stats, saves figures
├── reports/
│   ├── data_notes.md                         # what I found in the data and how I cleaned it
│   └── figures/                              # charts from src/explore.py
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

## Running the scorer

When both prediction files exist, run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

It checks both files and saves the December chart to `scorer_results/candidate_december.png`.
Spotter calculates the real validation score on their side after submission.

## Progress

- [x] Project setup: scorer added, data kept out of git
- [x] Data exploration and cleaning
- [ ] Time-based validation and baseline
- [ ] Final model and predictions
- [ ] December chart and report
