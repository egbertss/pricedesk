"""Price-based work: beta, trend template, liquidity and risk."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DataError


def adjusted(prices: pd.DataFrame) -> pd.Series:
    return prices["Adj Close" if "Adj Close" in prices else "Close"].dropna()


def weekly(s: pd.Series) -> pd.Series:
    return s.resample("W-FRI").last().dropna().pct_change().dropna()


def benchmark(provider, cfg: dict, quote_major: str) -> tuple[str, pd.Series] | tuple[None, None]:
    for t in cfg["benchmarks"]["us" if quote_major == "USD" else "europe"]:
        try:
            return t, provider.series(t)
        except DataError:
            continue
    return None, None


def beta_precision(stock: pd.Series, bench: pd.Series | None) -> dict | None:
    """Standard error, fit and 95% interval of the raw beta."""
    if bench is None:
        return None
    r = pd.concat([weekly(stock), weekly(bench)], axis=1, join="inner").iloc[-104:].to_numpy()
    if len(r) < 52:
        return None
    y, x = r[:, 0] - r[:, 0].mean(), r[:, 1] - r[:, 1].mean()
    b = (x @ y) / (x @ x)
    e = y - b * x
    se = float(np.sqrt((e @ e) / (len(r) - 2) / (x @ x)))
    return dict(beta=float(b), se=se, r2=float(1 - (e @ e) / (y @ y)), low=float(b - 1.98 * se), high=float(b + 1.98 * se), weeks=len(r))


def raw_beta(stock: pd.Series, bench: pd.Series | None) -> float:
    """The plain regression slope, nan without a year of data."""
    if bench is None:
        return np.nan
    r = pd.concat([weekly(stock), weekly(bench)], axis=1, join="inner").iloc[-104:]
    return float(r.cov().iloc[0, 1] / r.iloc[:, 1].var()) if len(r) >= 52 else np.nan


def beta(stock: pd.Series, bench: pd.Series | None, limits) -> tuple[float, str]:
    """Two years of weekly returns, pulled one third towards 1 (Blume)."""
    if bench is None:
        return 1.0, "no benchmark data, so beta was set to 1"
    r = pd.concat([weekly(stock), weekly(bench)], axis=1, join="inner").iloc[-104:]
    if len(r) < 52:
        return 1.0, "under a year of prices, so beta was set to 1"
    raw = r.cov().iloc[0, 1] / r.iloc[:, 1].var()
    b = float(np.clip(0.67 * raw + 0.33, *limits))
    return b, f"raw {raw:.2f}, adjusted {b:.2f}, {len(r)} weeks"


def trend(prices: pd.DataFrame, bench: pd.Series | None) -> dict:
    """Minervini's eight conditions. The eighth uses 12-month return versus the index as a stand-in for RS rank."""
    s = adjusted(prices)
    if len(s) < 260:
        return dict(checks={}, passed=0, uptrend=None, stage="too little history")
    p = s.iloc[-1]
    m50, m150, m200 = (s.rolling(n).mean() for n in (50, 150, 200))
    a, b, c, c1, c5 = m50.iloc[-1], m150.iloc[-1], m200.iloc[-1], m200.iloc[-22], m200.iloc[-105:].iloc[0]
    if np.isnan(c5):
        c5 = c1
    lo, hi = s.iloc[-252:].min(), s.iloc[-252:].max()
    rel = None
    if bench is not None:
        j = pd.concat([s, bench], axis=1, join="inner").dropna().iloc[-252:]
        if len(j) > 200:
            tot = j.iloc[-1] / j.iloc[0]
            rel = float(tot.iloc[0] / tot.iloc[1] - 1)
    checks = {
        "Price above 150 and 200-day average": p > b and p > c,
        "150-day above 200-day": b > c,
        "200-day rising for a month": c > c1,
        "50-day above 150 and 200-day": a > b and a > c,
        "Price above 50-day": p > a,
        "At least 30% above 52-week low": p >= 1.30 * lo,
        "Within 25% of 52-week high": p >= 0.75 * hi,
        "Beat the index over 12 months": None if rel is None else rel > 0,
    }
    up = bool(p > c and c > c1)
    if up and a > b > c:
        stage = "2, advancing"
    elif p < c and c < c1 and a < c:
        stage = "4, declining"
    elif c > c5:
        stage = "3, possible top"
    else:
        stage = "1, basing"
    return dict(checks={k: None if v is None else bool(v) for k, v in checks.items()},
                passed=sum(bool(v) for v in checks.values()), uptrend=up, stage=stage, relative=rel,
                from_high=float(p / hi - 1), above_low=float(p / lo - 1))


def liquidity(prices: pd.DataFrame, to_base: float, position: float, participation: float) -> dict:
    """Equity versions of the usual bond liquidity measures. to_base: base currency per quoted unit."""
    h = prices.iloc[-126:]
    h = h[(h["Volume"] > 0) & (h["Low"] > 0)]
    if len(h) < 40:
        raise ValueError("under 40 trading days with volume")
    close = h["Close"]
    r = np.log(close).diff().dropna()
    value = close * h["Volume"] * to_base
    adv = float(value.mean())
    amihud = float((r.abs() / value.loc[r.index]).mean() * 1e6)
    cov = float(np.cov(r.values[1:], r.values[:-1])[0, 1])
    roll = 2 * np.sqrt(-cov) if cov < 0 else np.nan  # undefined when autocovariance is positive

    # Corwin and Schultz (2012) high-low spread, with their overnight-gap adjustment.
    hi, lo, c = h["High"].values, h["Low"].values, close.values
    up, down = np.maximum(0, lo[1:] - c[:-1]), np.maximum(0, c[:-1] - hi[1:])
    h2, l2 = hi[1:] - up + down, lo[1:] - up + down
    b = np.log(hi[:-1] / lo[:-1]) ** 2 + np.log(h2 / l2) ** 2
    g = np.log(np.maximum(hi[:-1], h2) / np.minimum(lo[:-1], l2)) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * b) - np.sqrt(b)) / k - np.sqrt(g / k)
    spread = float(np.maximum(0, 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))).mean())

    return dict(adv=adv, amihud=amihud, ln_amihud=float(np.log(amihud)) if amihud > 0 else np.nan, roll=roll,
                high_low=spread, impact=float(r.std() * np.sqrt(position / adv)),
                days_to_exit=position / (adv * participation))


def risk(prices: pd.DataFrame) -> dict:
    s = adjusted(prices).iloc[-756:]
    r = s.pct_change().dropna()
    return dict(vol=float(r.iloc[-252:].std() * np.sqrt(252)), max_drawdown=float((s / s.cummax() - 1).min()),
                var95=float(-np.percentile(r, 5)), years=len(r) / 252)
