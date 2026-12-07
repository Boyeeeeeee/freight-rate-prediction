# Data notes

These are my notes from exploring the raw files. You can rerun the numbers with
`python -m src.explore`, and the figures are in `reports/figures/`.

## What's in the data

- `train_test.csv` has 48,000 loads with a known `posted_rate`, picked up between 1 Jan and 31 Oct 2025.
- `validation.csv` has 12,000 loads from 1 Nov to 31 Dec 2025, with no rate.

The two files don't overlap in time. Every validation load comes after every training load,
so the real job is forecasting the next two months, not filling gaps at random. This decides
how I validate (see the next step).

## Main patterns

**Distance explains most of the price.** On a log-log plot, rate against distance is close to a
straight line. The rate per mile falls as trips get longer: about $2.75 a mile under 250 miles
and $1.91 a mile over 2,000. Reefers cost about 13% more per mile than dry vans, and flatbeds
about 8% more. Heavier loads cost a bit more. (`rate_vs_distance.png`)

**market_index tracks the rate level, but not all the time.** At the daily level, the average
market_index and the median rate per mile moved together from January to July (r = 0.85). From
August to October the link almost disappears (r = 0.19). market_index fell back to about 0.9, but
rates stayed close to their summer levels. November and December sit at the low end of
market_index (about 0.92), so a model that leans hard on it would predict rates that are too low.
I'll check this directly by holding out September and October. (`market_over_time.png`)

**market_index has a weekly cycle.** It peaks on Thursdays (about 1.18) and drops on Sundays and
Mondays (about 1.0). The rate per mile barely follows this swing. Most of that day-to-day movement
looks like noise in the index, not in the price.

**quote_signal carries little information.** Its daily correlation with the rate is about 0.1.

## Data quality problems and how I handled them

| Problem | Train | Validation | Fix |
|---|---|---|---|
| Negative weight | 292 | 145 | Use the absolute value. The negative weights have the same spread as the real ones (median ~31,800 lb vs ~31,500 lb), so this is a sign error. A flag column records it. |
| Missing weight | 300 | 165 | Fill with the training median for that equipment type, plus a flag. |
| Missing market_index | 374 | 249 | Fill with the mean market_index of other loads picked up the same day (same file), plus a flag. |
| Bad rate labels | 677 (1.4%) | n/a | Drop from training. These loads are priced 2.5–5x above or below other loads on the same lane, with a clear gap between them and everything else. (`rate_outliers.png`) |
| Cities never seen in training | n/a | 8 cities, 1,447 loads | Nothing to clean. The model must not depend on city names alone, so I'll lean on distance and coordinates (see below). |

Things I checked that turned out fine:

- **Distance** matches the city coordinates. Road distance is about 1.18x the straight-line
  distance, and every lane reports a consistent mileage. Very short trips are recorded at a
  70-mile minimum (48 loads), which looks like a billing floor, so I kept them.
- **Weight** is capped between 5,000 and 47,500 lb. There are 1,191 loads at exactly 47,500, which
  looks like a cap from the source system, not an error. I left these alone.
- **Coordinates** are consistent for each city, though some are shifted from the real locations
  (Baltimore's longitude is off, for example). That doesn't matter for modelling because they're
  consistent, and they're the only location information available for the eight new cities.
- There are no duplicate loads or duplicate IDs. Equipment and city names are clean.

## What this means for modelling

1. Validate on a time split (train on Jan–Aug, test on Sep–Oct), not a random split.
2. Model the rate per mile (or the log rate) so distance doesn't dominate everything else.
3. Use location features that work for new cities (coordinates, distance), not only one-hot city names.
4. Be careful with market_index: test how much the model relies on it when predicting forward in time.
5. The December chart file has no market_index or quote_signal, so I need a clear, defensible rule
   for what goes in those columns when the model predicts those 31 days.
