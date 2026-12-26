# Do these rules work?

Closing prices of 20 large US stocks and the S&P 500, 1990 to 2022. Costs are 0.1% per trade and side. Cash earns nothing.
A rule decides at the close and earns from the next day on. "Added a year" is what is left after allowing for how much of the share the rule held on average.

## Twenty stocks, equal weight

| Rule | A year | Worst fall | Sharpe | First half | Second half | Invested | Added a year | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy and hold | 18.4% | -48% | 0.99 | 1.33 | 0.72 | 100% |  |  |
| Above the 200-day average | 9.9% | -26% | 0.95 | 1.06 | 0.83 | 68% | +1.9% | 1.8 |
| 50-day above 200-day | 11.1% | -25% | 0.96 | 1.08 | 0.84 | 68% | +1.8% | 1.7 |
| Turtle: 55-day breakout, 2 ATR stop | 4.7% | -18% | 0.76 | 0.94 | 0.55 | 35% | +1.0% | 1.2 |
| 20-day breakout, only if the 50-day rises | 4.0% | -28% | 0.62 | 0.72 | 0.49 | 38% | -0.1% | -0.1 |
| Buy the dip: RSI(2) under 10 above the 200-day | 2.8% | -9% | 0.70 | 1.07 | 0.35 | 11% | +0.8% | 1.5 |
| Up over 12 months, checked monthly | 12.8% | -23% | 1.05 | 1.29 | 0.81 | 71% | +2.7% | 2.5 |
| Smaller when wild: aim for 15% volatility | 10.0% | -22% | 1.06 | 1.32 | 0.86 | 64% | +1.4% | 2.3 |

## S&P 500

| Rule | A year | Worst fall | Sharpe | First half | Second half | Invested | Added a year | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy and hold | 7.9% | -57% | 0.51 | 0.65 | 0.40 | 100% |  |  |
| Above the 200-day average | 5.5% | -31% | 0.53 | 0.65 | 0.40 | 75% | +2.4% | 1.7 |
| 50-day above 200-day | 7.7% | -34% | 0.63 | 0.79 | 0.50 | 75% | +3.6% | 2.6 |
| Turtle: 55-day breakout, 2 ATR stop | 1.8% | -25% | 0.27 | 0.33 | 0.22 | 41% | +0.4% | 0.3 |
| 20-day breakout, only if the 50-day rises | 1.3% | -44% | 0.20 | 0.19 | 0.21 | 44% | -0.2% | -0.1 |
| Buy the dip: RSI(2) under 10 above the 200-day | 2.6% | -17% | 0.45 | 0.80 | 0.13 | 11% | +1.7% | 2.2 |
| Up over 12 months, checked monthly | 7.6% | -34% | 0.60 | 0.82 | 0.42 | 79% | +3.0% | 2.2 |
| Smaller when wild: aim for 15% volatility | 7.4% | -42% | 0.59 | 0.68 | 0.50 | 89% | +1.6% | 2.2 |

## Ranking by strength, changed once a month

| Rule | A year | Worst fall | Sharpe | First half | Second half | Invested | Added a year | t |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| All twenty | 18.4% | -48% | 0.99 | 1.33 | 0.72 | 100% |  |  |
| Five strongest | 25.2% | -55% | 1.05 | 1.27 | 0.83 | 100% | +6.3% | 2.5 |
| Five weakest | 13.6% | -66% | 0.59 | 0.90 | 0.33 | 100% | -6.1% | -2.1 |

## What came after each setup

| Setup | Cases | Next month against the other stocks | t |
|---|---:|---:|---:|
| Breakout: close above the 55-day high | 2991 | -0.0% | -0.6 |
| Dip in an uptrend: RSI(2) under 10 above a rising 200-day | 2799 | +0.1% | -0.5 |
| Calm before a move: narrowest band in six months | 1168 | -0.0% | -0.2 |
| Stretched: over 4 ATR above the 50-day | 3946 | +0.1% | 0.3 |
| Washed out: over 4 ATR below the 50-day | 2426 | +0.1% | 0.8 |
| Breakdown: close under the 20-day low | 3391 | +0.1% | 0.4 |
| Golden cross: 50-day passes above the 200-day | 449 | -0.7% | -1.4 |
| Death cross: 50-day falls below the 200-day | 455 | -0.7% | -1.1 |

Read a t-value under 2 as "could be chance". With this many tests, one or two above 2 are expected by luck alone, so ask for 3.
The twenty companies all survived until 2022, which flatters holding them and buying after falls. The index does not have that problem.

Reproduce with `pip install skfolio` and `python research/rule_test.py`.
