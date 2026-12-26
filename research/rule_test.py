"""Do the trading rules beat simply holding? 20 large US stocks and the S&P 500, closing prices, 1990 to 2022.

    pip install skfolio
    python research/rule_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from desk import config  # noqa: E402
from tape import rules, signals  # noqa: E402

COST = 0.001


def bars(s: pd.Series) -> pd.DataFrame:
    """The data set has closes only, so breakouts use closing highs and lows."""
    return pd.DataFrame({**{k: s for k in ("Open", "High", "Low", "Close", "Adj Close")}, "Volume": 1.0}, s.index)


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def line(name, r, held, base):
    x, half = rules.summary(r, held, None if base is r else base), len(r) // 2
    a, b = rules.summary(r.iloc[:half])["sharpe"], rules.summary(r.iloc[half:])["sharpe"]
    return [name, f"{x['growth']:.1%}", f"{x['worst']:.0%}", f"{x['sharpe']:.2f}", f"{a:.2f}", f"{b:.2f}", f"{x['inside']:.0%}", "" if base is r else f"{x['alpha']:+.1%}", "" if base is r else f"{x['t']:.1f}"]


def main():
    from skfolio.datasets import load_sp500_dataset, load_sp500_index
    prices, index = load_sp500_dataset(), load_sp500_index().iloc[:, 0]
    head = ["Rule", "A year", "Worst fall", "Sharpe", "First half", "Second half", "Invested", "Added a year", "t"]

    def test(frame):
        got = {}
        for name in frame:
            d = bars(frame[name].dropna())
            for rule, want in rules.rules(d).items():
                r, held = rules.returns(d, want, COST)
                got.setdefault(rule, []).append((r.iloc[253:], held.iloc[253:]))
        joined = {k: (pd.concat([r for r, _ in v], axis=1).mean(axis=1), pd.concat([h for _, h in v], axis=1).mean(axis=1)) for k, v in got.items()}
        base = joined["Buy and hold"][0]
        return table(head, [line(k, r, h, base) for k, (r, h) in joined.items()])
    stocks, market = test(prices), test(index.to_frame("S&P 500"))

    # The rank from the scan: hold the five strongest of the twenty, change once a month
    r = prices.pct_change().fillna(0.0)
    s = 0.4 * prices.pct_change(63) + 0.2 * (prices.pct_change(126) + prices.pct_change(189) + prices.pct_change(252))
    month = prices.index.to_series().dt.to_period("M")
    last = month.ne(month.shift(-1))
    base, rows = r.mean(axis=1).iloc[253:], []
    for name, pick in (("Five strongest", s.rank(axis=1, ascending=False) <= 5), ("Five weakest", s.rank(axis=1) <= 5)):
        w = (pick / 5.0).where(last, np.nan).ffill().fillna(0.0).shift().fillna(0.0)
        got = (w * r).sum(axis=1) - w.diff().abs().sum(axis=1) * COST
        rows.append(line(name, got.iloc[253:], w.sum(axis=1).iloc[253:], base))
    ranks = table(head, [line("All twenty", base, base * 0 + 1, base)] + rows)

    # Setups, all twenty stocks together. Cases in the same month share the same market, so they count as one.
    found = {}
    for name in prices:
        d = bars(prices[name].dropna())
        later = d["Adj Close"].shift(-20) / d["Adj Close"] - 1
        extra = later - (prices.shift(-20) / prices - 1).mean(axis=1).reindex(d.index)
        for k, flag in signals.setups(d).items():
            if "volume" in k:
                continue
            f = np.flatnonzero(flag.to_numpy())
            keep, before = [], -99
            for i in f:
                if i - before >= 20 and i > 252 and i + 20 < len(d):
                    keep.append(i)
                    before = i
            found.setdefault(k, []).append(extra.iloc[keep])
    rows = []
    for k, v in found.items():
        x = pd.concat(v)
        m = x.groupby(x.index.to_period("M")).mean()
        rows.append([k, len(x), f"{x.mean():+.1%}", f"{m.mean() / (m.std() / np.sqrt(len(m))):.1f}"])
    events = table(["Setup", "Cases", "Next month against the other stocks", "t"], rows)
    text = f"""# Do these rules work?

Closing prices of 20 large US stocks and the S&P 500, 1990 to 2022. Costs are {COST:.1%} per trade and side. Cash earns nothing.
A rule decides at the close and earns from the next day on. "Added a year" is what is left after allowing for how much of the share the rule held on average.

## Twenty stocks, equal weight

{stocks}
## S&P 500

{market}
## Ranking by strength, changed once a month

{ranks}
## What came after each setup

{events}
Read a t-value under 2 as "could be chance". With this many tests, one or two above 2 are expected by luck alone, so ask for 3.
The twenty companies all survived until 2022, which flatters holding them and buying after falls. The index does not have that problem.

Reproduce with `pip install skfolio` and `python research/rule_test.py`.
"""
    print(text)
    (config.ROOT / "docs" / "rule_test.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
