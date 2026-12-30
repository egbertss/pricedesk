"""How much the share has lost: value at risk, expected shortfall, drawdown and the shape of its returns.

Losses are positive numbers. The figures match Excel: PERCENTILE.INC, AVERAGEIF, STDEV.S, SKEW and KURT.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

DAYS = 1260    # about five years
WINDOW = 250   # days behind each value at risk in the look-back test
ENOUGH = 500   # below this, 1% of the days is under five days


def var_es(r: pd.Series, level: float) -> tuple[float, float]:
    """The daily loss passed on 1 - level of the days, and the average loss on those days."""
    limit = float(r.quantile(round(1 - level, 10)))
    return -limit, -float(r[r <= limit + 1e-12].mean())  # the margin keeps a day that sits exactly on the limit


def drawdown(s: pd.Series) -> dict:
    """The largest fall from an earlier peak, with its dates."""
    fall = s / s.cummax() - 1
    low = fall.idxmin()
    return dict(size=-float(fall.min()), peak=s.loc[:low].idxmax().date(), low=low.date(), now=-float(fall.iloc[-1]))


def look_back(r: pd.Series, level: float = 0.95) -> dict | None:
    """How often the loss passed the value at risk that was known the evening before."""
    if len(r) < ENOUGH:
        return None
    known = r.rolling(WINDOW).quantile(round(1 - level, 10)).shift().dropna()
    return dict(days=len(known), passed=int((r.loc[known.index] < known).sum()), expected=(1 - level) * len(known))


def measure(d: pd.DataFrame, position: float = 0.0) -> dict:
    """position: what the shares are worth, to show the loss in money."""
    s = d["Adj Close"].iloc[-DAYS - 1:]
    r = s.pct_change().dropna()
    mean, sd = float(r.mean()), float(r.std())
    rows = []
    for level in (0.95, 0.99) if len(r) >= ENOUGH else (0.95,):
        var, es = var_es(r, level)
        rows.append(dict(level=level, var=var, es=es, normal=NormalDist().inv_cdf(level) * sd - mean, money=var * position, money_es=es * position))
    return dict(days=len(r), since=r.index[0].date(), rows=rows, worst=-float(r.min()), worst_day=r.idxmin().date(), drawdown=drawdown(s),
                skew=float(r.skew()) if sd > 0 else np.nan, kurt=float(r.kurt()) if sd > 0 else np.nan, test=look_back(r))
