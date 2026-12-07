# Validation approach and results

You can reproduce everything here with `python -m src.validate` (about a minute). The raw
numbers are saved in `backtest_results.csv` and `new_city_check.csv`.

## How I split the data

The labelled data runs from January to October 2025, and the loads I have to predict are
from November and December. A random 80/20 split would let the model learn from loads on the
same days, and even later days, than the ones it's tested on. That isn't the situation it will
face, so it would make the scores look better than they really are.

Instead I used an expanding-window backtest. Each fold trains on every month before the test month:

| Fold | Train | Test |
|---|---|---|
| 1 | Jan to Jul | Aug |
| 2 | Jan to Aug | Sep |
| 3 | Jan to Sep | Oct |

I used three folds instead of one because the months behave differently. August follows the
summer peak, September is a quarter-end month, and October is quiet. A choice that only looks
good in one of them isn't safe to use for November and December.

Cleaning is applied inside each fold. The bad-label filter only removes rows from the training
side. Scores are on the cleaned test loads, and the last column shows MAE with the bad labels
left in, since Spotter's own validation data may contain some.

## Results (average of the three folds)

| Model | MAPE | MAE | RMSE | Bias | MAE, bad labels kept |
|---|---|---|---|---|---|
| Equipment median $/mile x distance | 8.13% | $181 | $270 | -1.5% | $233 |
| Lane median $/mile x distance | 3.70% | $87 | $129 | 0.0% | $140 |
| Single LightGBM on the raw columns | 3.57% | $80 | $109 | -2.7% | $133 |
| Two-stage, carrying last month's level | 2.18% | $51 | $71 | +0.4% | $105 |
| **Two-stage (final)** | **1.63%** | **$38** | **$55** | **-0.2%** | **$92** |

MAPE by test month:

| Model | Aug | Sep | Oct |
|---|---|---|---|
| Lane median $/mile | 3.81% | 3.80% | 3.49% |
| Single LightGBM on the raw columns | 4.73% | 3.25% | 2.72% |
| Two-stage, carrying last month's level | 3.11% | 2.02% | 1.42% |
| **Two-stage (final)** | **1.61%** | **1.67%** | **1.60%** |

The final model is the only one that's consistent across all three months.

## What the backtest taught me

**Raw market_index hurts forecasts.** A plain LightGBM on every column treats a high
market_index as "summer prices". When market_index fell after July but prices didn't, it
underpriced every later month (a -2.7% average bias, and its worst month is August). Comparing
market_index with its own day and month keeps the useful part. A load quoted on a busier day
than usual for the month costs a little more, and that effect is stable in every month (the
coefficient is about 0.14).

**Separating "which load" from "which day" is what made the difference.** In stage 1, LightGBM
learns how loads differ from each other (distance, equipment, weight, location) on a target with
each day's average taken out. In stage 2, a linear fit handles the day-to-day market and calendar
effects plus one level per month. This keeps the tree model from mixing seasonal level changes
into lane effects.

**The overall price level is the main unknown for new months.** The monthly level moved by about
10% over the year (lowest in January, highest in June). I tried two ways to set it for future
months:

- carrying forward the last month's level works when the market is flat (October), but fails
  after a turn (August, coming off the June peak, 3.1% MAPE)
- using the average of all training months is the most stable (about 1.6% in every fold)

For November and December the two hardly differ. The all-month average is 0.775 and the
August–October average is 0.776, so the final choice doesn't depend on which month I start from.

**Quarter-end months ramp up.** In March, June and September, rates rise about 4% from the first
to the last day of the month. Other months stay flat. December is a quarter-end month, so the
model expects the same rise through December. This is the main shape you should see in the
December chart.

**quote_signal didn't earn a place.** Its link to price changes sign from month to month (it's
mostly high in quarter-end months), and including it made some folds much worse. I left it out.

## New cities

Eight cities in the validation file never appear in training (1,447 loads). To test this, I
removed 8 random cities from the Jan–Aug training data, then scored Sep–Oct loads (averaged over
3 random draws):

| Loads | MAPE | MAE |
|---|---|---|
| Between known cities | 1.67% | $37 |
| Touching a held-out city | 1.80% | $45 |

That's only about 0.1 points worse, because the model uses coordinates and distance rather than
city names. With city names as features, known-city error dropped slightly (to about 1.57%), but
new-city error jumped to 2.2–2.9%. That's a bad trade when 12% of the real validation loads involve
a new city.

## Error floor

When I gave the model the true price level for each test month, the error only dropped to
1.4–1.6%. So the level guess costs very little, and most of the remaining error is noise between
similar loads that no feature in the data explains.
