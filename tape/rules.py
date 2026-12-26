"""Trading rules tested on the past. A rule decides at the close and earns from the next day on, and every trade costs money."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .signals import atr, rsi


def _hold_between(enter: pd.Series, leave: pd.Series) -> pd.Series:
    """1 from the day a rule says buy until the day it says sell."""
    x = pd.Series(np.nan, enter.index)
    x[leave.fillna(False).astype(bool)] = 0.0
    x[enter.fillna(False).astype(bool)] = 1.0
    return x.ffill().fillna(0.0)


def turtle(d: pd.DataFrame, enter: int = 55, leave: int = 20, stop: float = 2.0) -> pd.Series:
    """Buy a new 55-day high, sell a 20-day low or two ATR below the entry."""
    c, hi, lo, a = (x.to_numpy() for x in (d["Close"], d["High"].rolling(enter).max().shift(), d["Low"].rolling(leave).min().shift(), atr(d)))
    out, inside, floor = np.zeros(len(c)), False, 0.0
    for k in range(len(c)):
        if inside and (c[k] < lo[k] or c[k] < floor):
            inside = False
        elif not inside and c[k] > hi[k]:
            inside, floor = True, c[k] - stop * a[k]
        out[k] = inside
    return pd.Series(out, d.index)


def rules(d: pd.DataFrame) -> dict:
    """Wanted position at each close, between 0 and 1."""
    c = d["Close"]
    m5, m50, m200 = (c.rolling(n).mean() for n in (5, 50, 200))
    high20, low10 = d["High"].rolling(20).max().shift(), d["Low"].rolling(10).min().shift()
    month = c.index.to_series().dt.to_period("M")
    last = month.ne(month.shift(-1))
    last.iloc[-1] = False  # the running month is not over
    vol = np.log(d["Adj Close"]).diff().rolling(21).std() * np.sqrt(252)
    return {
        "Buy and hold": pd.Series(1.0, c.index),
        "Above the 200-day average": (c > m200).astype(float),
        "50-day above 200-day": (m50 > m200).astype(float),
        "Turtle: 55-day breakout, 2 ATR stop": turtle(d),
        "20-day breakout, only if the 50-day rises": _hold_between((c > high20) & (m50 > m50.shift()), c < low10),
        "Buy the dip: RSI(2) under 10 above the 200-day": _hold_between((rsi(c, 2) < 10) & (c > m200), c > m5),
        "Up over 12 months, checked monthly": (c > c.shift(252)).astype(float).where(last).ffill().fillna(0.0),
        "Smaller when wild: aim for 15% volatility": (0.15 / vol).clip(upper=1).where(last).ffill().fillna(0.0),
    }


def returns(d: pd.DataFrame, want: pd.Series, cost: float) -> tuple[pd.Series, pd.Series]:
    held = want.shift().fillna(0.0)
    return held * d["Adj Close"].pct_change().fillna(0.0) - held.diff().abs().fillna(held.abs()) * cost, held


def summary(r: pd.Series, held: pd.Series | None = None, share: pd.Series | None = None) -> dict:
    """Cash earns nothing here, which is hard on rules that are often out of the market."""
    years = len(r) / 252
    curve = (1 + r).cumprod()
    top = curve.cummax().clip(lower=1.0)
    sd = float(r.std() * np.sqrt(252))
    out = dict(growth=float(curve.iloc[-1] ** (1 / years) - 1) if curve.iloc[-1] > 0 else -1.0, vol=sd, sharpe=float(r.mean() * 252 / sd) if sd > 0 else np.nan,
               worst=float((curve / top - 1).min()), years=years)
    if held is not None:
        out.update(inside=float(held.mean()), trades=float((held.diff().abs() > 0.05).sum() / 2 / years))
    if share is not None and sd > 0:
        x, y = share.to_numpy(), r.to_numpy()
        slope = float(np.cov(y, x)[0, 1] / x.var(ddof=1))
        e = y - slope * x
        u, n, lags = e - e.mean(), len(e), 21
        v = u @ u / n + sum(2 * (1 - k / (lags + 1)) * (u[k:] @ u[:-k]) / n for k in range(1, lags + 1))
        out.update(alpha=float(e.mean() * 252), t=float(e.mean() / np.sqrt(v / n)) if v > 1e-18 else np.nan)
    return out


def run(d: pd.DataFrame, cost: float, start: int = 253) -> list[dict]:
    """All rules on one share, over the same days, with both halves shown so a lucky stretch stands out."""
    if len(d) < start + 500:
        return []
    share = d["Adj Close"].pct_change().fillna(0.0).iloc[start:]
    out, half = [], len(share) // 2
    for name, want in rules(d).items():
        r, held = returns(d, want, cost)
        r, held = r.iloc[start:], held.iloc[start:]
        first = name == "Buy and hold"
        out.append(dict(rule=name, now=float(want.iloc[-1]), **summary(r, held, None if first else share),
                        halves=[summary(r.iloc[:half])["sharpe"], summary(r.iloc[half:])["sharpe"]], since=share.index[0].date()))
    return out
