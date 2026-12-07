# December chart

![December 2025 predicted rate](../scorer_results/candidate_december.png)

Made by Spotter's `score.py` from `data/december_chart_inputs.csv` after `python -m src.predict`
filled in the rates. The lane is fixed (Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb),
so the chart only shows how the model responds to the date.

## Reading the chart

The prediction goes from $804 on 1 December to $866 on 31 December, a rise of about 7%. Two things drive the shape:

**An upward trend through the month.** December is a quarter-end month. In March, June and
September, rates climbed by about 4.5% from the first of the month to the last, and the model
carries that pattern into December. This accounts for 4.5 of the 7.4% gap between 1 and 31
December. The other 2.8% comes from the weekly wave below: 1 December is a Monday, the low point of
the week, and 31 December is a Wednesday, close to the high point. Averaged over whole weeks,
market_index adds only about 0.4% across the month.

**A weekly wave that peaks on Thursdays (Dec 4, 11, 18, 25).** market_index follows a strong
7-day cycle in every month of the data. It's highest midweek and lowest around Sunday and Monday.
A day whose market_index is above its month's average gets a slightly higher rate (about 0.14% for
every 1% above). For the chart, each day's market_index is the average over that day's loads in
`validation.csv`, so the wave reflects the market Spotter supplied for December, not something I
made up.

As a check, real Dry Van loads on this lane priced at $790–$841 for 360 miles between August and
October. December starts in that range and goes a little above it by the end of the month, which is
what the quarter-end ramp predicts.

## What the model doesn't know

The peak lands on Christmas Day. In the real market, holiday weeks usually mean fewer trucks
running and sharp price moves, but nothing in this data supports a holiday adjustment. On New
Year's Day, Memorial Day, July 4th and Labor Day, both rates and load counts were within normal
day-to-day variation (rates within 0.6% of the model, load counts 144–172 against an average of
156). The training data also stops at October, so there's no earlier December to learn year-end
behaviour from. I chose to leave holidays out rather than add a rule I can't test. If Spotter's
historical data covers previous Decembers, a holiday or peak-season feature would be the first
thing I'd add.
