# Validation approach and results

You can reproduce everything here with `python -m src.validate` (a few minutes on a laptop). The
raw numbers are saved in `backtest_results.csv` and `new_city_check.csv`.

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

Bad labels are only removed from the training side. The test month keeps all of its loads.
Scores are on the cleaned test loads, and the last column shows MAE with the bad labels left in,
since Spotter's own validation data may contain some. The bad-label flag compares each load with
its lane's median over the whole year. It decides which rows are dropped, but it never feeds into
a prediction.

## Results (average of the three folds)

| Model | MAPE | MAE | RMSE | Bias | MAE, bad labels kept |
|---|---|---|---|---|---|
| Equipment median $/mile x distance | 8.13% | $181 | $270 | -1.5% | $233 |
| Lane median $/mile x distance | 3.70% | $87 | $129 | 0.0% | $140 |
| Single LightGBM on the raw columns | 3.57% | $80 | $109 | -2.7% | $133 |
| Two-stage, coordinates only, last month's level | 2.17% | $51 | $70 | +0.4% | $105 |
| Two-stage, coordinates only | 1.61% | $37 | $54 | -0.2% | $91 |
| **Two-stage + city names where known (final)** | **1.56%** | **$36** | **$53** | **-0.2%** | **$90** |

MAPE by test month:

| Model | Aug | Sep | Oct |
|---|---|---|---|
| Lane median $/mile | 3.81% | 3.80% | 3.49% |
| Single LightGBM on the raw columns | 4.73% | 3.25% | 2.72% |
| Two-stage, coordinates only, last month's level | 3.09% | 2.00% | 1.41% |
| Two-stage, coordinates only | 1.60% | 1.64% | 1.58% |
| **Two-stage + city names where known (final)** | **1.55%** | **1.58%** | **1.54%** |

The final model is the best in every month, and the only one that's consistent across all three.

## How the final model works

**Stage 1 (LightGBM): which load is it?** This stage learns how loads differ from each other:
distance, equipment, weight, pickup and delivery coordinates, and the city names. The target is
log rate per mile with the market effect for that day taken out, so the trees learn lane and
load effects rather than the seasonal price level.

**Stage 2 (linear): what day is it?** A small linear fit on what's left over:

| Effect | Coefficient | Meaning |
|---|---|---|
| market_index vs the day's average | 0.12 | a load quoted 1% above the day's average index costs about 0.12% more |
| day's average market_index vs its month | 0.14 | a day 1% busier than its month costs about 0.14% more |
| position in the month | 0.007 | nearly flat in ordinary months |
| extra ramp in quarter-end months | 0.039 | about 4.5% higher on the last day than the first in Mar, Jun, Sep, Dec |
| one level per month | varies | the overall price level, which drifts by about 10% over the year |

The two stages are fitted in turn twice (backfitting). The second pass of stage 1 sees the market
effects removed properly instead of just the daily average.

**Routing.** Loads between two cities that appear in training (10,553 of the 12,000) use the model
with city names. Loads touching one of the 8 new cities (1,447) use an identical model trained
without city names, which relies only on coordinates.

## What the backtest taught me

**Raw market_index hurts forecasts.** A plain LightGBM on every column treats a high
market_index as "summer prices". When market_index fell after July but prices didn't, it
underpriced every later month (a -2.7% average bias, and its worst month is August). Comparing
market_index with its own day and month keeps the useful part, and that effect is stable in every
month.

**The overall price level is the main unknown for new months.** The monthly level was lowest in
January and highest in June, about 10% apart. I tried two ways to set it for future months:

- carrying forward the last month's level works when the market is flat (October), but fails
  after a turn (August, coming off the June peak, 3.1% MAPE)
- using the average of all training months is the most stable (about 1.6% in every fold)

For November and December the two hardly differ. The all-month average is 0.775 and the
August–October average is 0.776, so the final choice doesn't depend on which month I start from.

**Quarter-end months ramp up.** In March, June and September, rates rise about 4.5% from the
first to the last day of the month. Other months stay flat. December is a quarter-end month, so
the model expects the same rise through December. This is the main shape you should see in the
December chart.

**quote_signal didn't earn a place.** Its link to price changes sign from month to month (it's
mostly high in quarter-end months), and including it made some folds much worse. I left it out.

## Improvements tried at the end

Starting from the coordinates-only two-stage model (1.63% at the time), I tried four ideas on the
same three folds:

| Idea | Avg MAPE | Kept? |
|---|---|---|
| Backfitting (refit stage 1 after stage 2) | 1.61% | yes, small but consistent |
| + city names, routed so new cities still use coordinates | 1.56% | yes, better in every fold |
| + shrunk lane-level adjustment on top | about the same | no, mixed results |
| 70/30 blend of the city-name and coordinates-only models | 1.54% | no, 0.01 points isn't worth a second blend |

## New cities

Eight cities in the validation file never appear in training (1,447 loads). To test this, I
removed 8 random cities from the Jan–Aug training data, then scored Sep–Oct loads (averaged over
3 random draws). Loads touching a held-out city went to the coordinates-only model, the same way
the real ones do:

| Loads | MAPE | MAE |
|---|---|---|
| Between known cities | 1.59% | $36 |
| Touching a held-out city | 1.78% | $45 |

New-city loads are about 0.2 points worse, which is expected with less to go on. When city names
were used for every load, new-city error jumped to 2.2–2.9%. Routing avoids that.

## Error floor

When I gave the model the true price level for each test month, the error only dropped to
1.4–1.6%. So the level guess costs very little, and most of the remaining error is noise between
similar loads that no feature in the data explains. Spotter's own metric is calculated on their
side. If it includes the kind of mislabelled loads I removed from training, expect the scored
error to be noticeably higher than these numbers. That's why the table also shows MAE with those
loads kept.
