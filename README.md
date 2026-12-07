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

## Running the scorer

When both prediction files exist, run:

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

It checks both files and saves the December chart to `scorer_results/candidate_december.png`.
Spotter calculates the real validation score on their side after submission.

## Progress

- [x] Project setup: scorer added, data kept out of git
- [ ] Data exploration and cleaning
- [ ] Time-based validation and baseline
- [ ] Final model and predictions
- [ ] December chart and report
