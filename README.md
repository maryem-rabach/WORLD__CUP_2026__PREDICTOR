# World Cup 2026 Predictor

A statistical model that estimates each team's probability of winning the 2026
FIFA World Cup. It doesn't pick a single winner, it simulates the entire
tournament 50,000 times and counts how often each team lifts the trophy.

The model is built on an **Elo rating system** for match probabilities and a
**Monte Carlo simulation** for the tournament, and crucially it's
**backtested on 11,000 real matches** to prove the probabilities are trustworthy.

## Headline result

Tested on every international match since 2015 (predicting each one *before*
seeing the result), the model scores a **log-loss of 0.877 vs 1.051** for a
naive baseline a **16.5% improvement**. More importantly, it's well
*calibrated*: when it says a team has a 60% chance, that outcome really happens
about 60% of the time.

| Predicted win prob | Actually happened | Sample size |
|--------------------|-------------------|-------------|
| 55%                | 59%               | 1,438       |
| 65%                | 67%               | 1,192       |
| 75%                | 78%               | 1,010       |
| 85%                | 84%               |   736       |

Predicted and observed track each other closely all the way down — that's what
makes the output usable as real probabilities rather than just a ranking.

## Current forecast

Based on Elo built from ~49,000 historical matches and all 36 group-stage
results played so far (through June 20, 2026):

| Team       | Win %  | Team        | Win %  |
|------------|--------|-------------|--------|
| Argentina  | 16.5%  | Brazil      |  5.2%  |
| Spain      | 13.8%  | USA         |  4.3%  |
| France     |  9.6%  | Morocco     |  3.9%  |
| England    |  7.0%  | Japan       |  3.7%  |
| Mexico     |  6.8%  | Germany     |  3.5%  |
| Colombia   |  5.7%  | Portugal    |  3.3%  |
| Netherlands|  5.4%  | Norway      |  2.8%  |

Host nations (Mexico, USA, Canada) sit above their raw strength thanks to a
home-field adjustment, and the data flags Colombia and Japan as live dark horses.

## How it works

1. **Elo ratings** — each team has a strength number, built from scratch by
   walking through ~49,000 real matches in date order and updating ratings after
   each game (bigger upsets move ratings more, as do bigger tournaments).
2. **Match model** — the Elo gap between two teams converts to win/draw/loss
   probabilities via the logistic formula `1 / (1 + 10^(-Δ/400))`, plus a
   bell-curve draw model that peaks when teams are evenly matched.
3. **Tournament simulation** — using those probabilities, the model "plays" every
   remaining game by random draw, runs the full bracket (groups → best-8 thirds →
   round of 32 → final), and records the champion.
4. **Monte Carlo** — repeat 50,000 times; the share of titles each team wins is
   its probability.

Already-played matches are locked to their real scores, so only unplayed games
are randomized. The model's tuning constants (draw shape, home advantage) were
fitted by grid search to minimize forecast error, not hand-picked.

## Files

| File                  | Purpose                                                            |
|-----------------------|-------------------------------------------------------------------|
| `predict_wc2026.py`   | The predictor. Run this to get the forecast.                      |
| `backtest.py`         | Builds Elo from history, measures accuracy, and exports ratings.  |
| `results.csv`         | Historical international results dataset (see credit below).       |

## Running it

Requires Python 3.10+ (no external libraries — uses only the standard library).

# run the forecast
python predict_wc2026.py

# re-build ratings and check accuracy
python backtest.py
```

To keep the forecast current, add new scores to the `RESULTS` dictionary in
`predict_wc2026.py` as matches finish, then re-run. The probabilities sharpen
with every matchday.

## Limitations

This is an honest model, not a crystal ball:

- The knockout bracket is **seeded by strength** rather than FIFA's official
  Round-of-32 pairing table, so individual team *paths* aren't exact (title odds
  are fairly robust to this).
- It knows **nothing about injuries, suspensions, or current form** beyond match
  results — no squad or lineup data.
- Elo ratings are self-computed (everyone starts at 1500), so absolute values
  differ from eloratings.net, though the relative gaps the model relies on are
  data-driven.

## Possible next step

Swap the Elo match model for a **Poisson goals model** that predicts actual
scorelines. This gives proper goal-difference tiebreakers and better knockout
modeling, and drops into the same simulation harness by replacing one function.

## Data credit

Historical match results come from the
[martj42/international_results](https://github.com/martj42/international_results)
dataset.
