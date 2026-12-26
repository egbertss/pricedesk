"""Trend, moving averages, and the days on which the share moved far more than usual, with the likely reason."""
from __future__ import annotations

from datetime import date, timedelta

import re
import numpy as np
import pandas as pd

from .market import adjusted
from .ranges import filter_variance, garch


def _newey_west(x: np.ndarray, y: np.ndarray, lags: int) -> tuple[float, float]:
    """Slope of y on x and its t-value, with errors that allow for overlapping returns."""
    X = np.c_[np.ones(len(x)), x]
    inv = np.linalg.inv(X.T @ X)
    b = inv @ X.T @ y
    u = X * (y - X @ b)[:, None]
    S = u.T @ u
    for k in range(1, lags + 1):
        g = u[k:].T @ u[:-k]
        S += (1 - k / (lags + 1)) * (g + g.T)
    v = inv @ S @ inv
    return float(b[1]), float(b[1] / np.sqrt(v[1, 1]))


def averages(prices: pd.DataFrame) -> dict | None:
    s = adjusted(prices)
    if len(s) < 260:
        return None
    p, rows = float(s.iloc[-1]), []
    for n in (20, 50, 100, 200):
        m = s.rolling(n).mean()
        rows.append(dict(days=n, level=float(m.iloc[-1] * prices["Close"].dropna().iloc[-1] / p), gap=float(p / m.iloc[-1] - 1), slope=float(m.iloc[-1] / m.iloc[-22] - 1)))
    over = (s.rolling(50).mean() > s.rolling(200).mean())[199:]
    flips = over.index[over.ne(over.shift()).to_numpy() & (np.arange(len(over)) > 0)]
    d = s.diff().iloc[1:]
    up, down = (x.ewm(alpha=1 / 14, adjust=False).mean().iloc[-1] for x in (d.clip(lower=0), -d.clip(upper=0)))
    return dict(rows=rows, cross=None if not len(flips) else dict(date=flips[-1].date(), golden=bool(over.loc[flips[-1]])),
                rsi=float(100 - 100 / (1 + up / down)) if down > 0 else 100.0, momentum=float(s.iloc[-22] / s.iloc[-253] - 1), rule=rule_test(s))


def rule_test(s: pd.Series, average: int = 200, ahead: int = 21) -> dict | None:
    """Did this share do better in the month after it closed above its long average? Overlapping months, Newey-West errors."""
    above = (s > s.rolling(average).mean()).astype(float)
    later = s.shift(-ahead) / s - 1
    d = pd.concat([above, later], axis=1).iloc[average - 1:].dropna().to_numpy()
    if len(d) < 250 or not 0.05 < d[:, 0].mean() < 0.95:
        return None
    gap, t = _newey_west(d[:, 0], d[:, 1], ahead)
    return dict(above=float(d[d[:, 0] == 1, 1].mean()), below=float(d[d[:, 0] == 0, 1].mean()), gap=gap, t=t, share=float(d[:, 0].mean()), days=len(d))


def big_moves(prices: pd.DataFrame, bench: pd.Series | None, cfg: dict) -> dict | None:
    """Days on which the part of the move that the market does not explain was far outside its usual size."""
    m, s = cfg["moves"], adjusted(prices)
    if len(s) < 300:
        return None
    r = np.log(s).diff().dropna()
    if bench is not None:
        j = pd.concat([r, np.log(bench).diff()], axis=1, join="inner").dropna().iloc[-1000:]
        if len(j) < 300:
            return None
        x, y = j.iloc[:, 1], j.iloc[:, 0]
        beta = float(np.cov(y, x)[0, 1] / x.var())
        own, market = y - beta * x, beta * x
        r = y
    else:
        r = r.iloc[-1000:]
        own, market, beta = r, r * 0, np.nan
    h, _ = filter_variance(own.to_numpy(), garch(own.to_numpy()))
    z = pd.Series((own - own.mean()).to_numpy() / np.sqrt(h), own.index)
    vol = prices["Volume"] / prices["Volume"].rolling(60).median().shift()
    recent = z.iloc[-int(m["days"]):]
    days = recent[recent.abs() >= m["threshold"]].abs().sort_values(ascending=False).index[: int(m["most"])]
    cum, rows = own.cumsum(), []
    for d in sorted(days, reverse=True):
        k = own.index.get_loc(d)
        rows.append(dict(date=d.date(), move=float(np.expm1(r[d])), market=float(np.expm1(market[d])), z=float(z[d]), volume=float(vol.get(d, np.nan)),
                         after=float(np.expm1(cum.iloc[k + 20] - cum.iloc[k])) if k + 20 < len(cum) else np.nan, close=float(prices["Close"].get(d, np.nan))))
    every = [(z.iloc[k], np.expm1(cum.iloc[k + 20] - cum.iloc[k])) for k in range(len(z) - 20) if abs(z.iloc[k]) >= m["threshold"]]
    follow = [np.sign(a) * b for a, b in every]
    return dict(rows=rows, beta=beta, threshold=m["threshold"], follow=float(np.mean(follow)) if follow else np.nan, count=len(follow),
                t=float(np.mean(follow) / (np.std(follow, ddof=1) / np.sqrt(len(follow)))) if len(follow) > 4 else np.nan)


def _clean(text: str) -> str:
    """Headlines are other people's text: one line, no table or link characters."""
    return " ".join(str(text).replace("|", "/").replace("[", "(").replace("]", ")").replace("<", "(").replace(">", ")").replace("`", "'").split())[:140]


UP = "soar|surge|jump|rall|skyrocket|climb|gain|rise|rising|rose|higher|pops?\\b|spike|leap|up \\d|record"
DOWN = "fall|fell|drop|plunge|plummet|tumble|sink|sank|slump|slid|tank|dive|crash|lower|sell-?off|down \\d|is down|slash|lose|losing|lost|decline|retreat"


def direction(title: str) -> int:
    """+1 if a headline speaks of a rise, -1 of a fall, 0 if neither or both."""
    up, down = (bool(re.search(rf"\b(?:{w})", title, re.I)) for w in (UP, DOWN))
    return int(up) - int(down)


def reshuffle(d: date, ticker: str) -> str | None:
    """The day the Russell indices are rebuilt: the fourth Friday of June and, from 2026, the second Friday of November. US listings only."""
    june, november = d.month == 6 and 22 <= d.day <= 28, d.year >= 2026 and d.month == 11 and 8 <= d.day <= 14
    if "." not in ticker and d.weekday() == 4 and (june or november):
        return "Russell index rebuild that day, which forces funds to trade"
    return None


def explain(rows: list[dict], events: dict, reports: list[dict], index: pd.DatetimeIndex, headlines=None, ticker: str = "") -> list[dict]:
    """Adds what happened around each day. A match in time is a likely reason, not proof."""
    spots = {}
    for x in reports:
        k = index.searchsorted(pd.Timestamp(x["date"]))
        spots.update({index[p].date(): x for p in (k, k + 1) if p < len(index)})
    for row in rows:
        d, why, links = row["date"], [], []

        def close(x, before, after):
            return -before <= (date.fromisoformat(x["date"]) - d).days <= after
        if d in spots:
            e = spots[d]
            beat = "" if e["actual"] is None or e["estimate"] is None else f", EPS {e['actual']:g} against {e['estimate']:g} expected"
            why.append("Earnings report" + beat)
        back = 3 if d.weekday() == 0 else 1  # Monday also takes the weekend
        for x in [x for x in events["ratings"] if close(x, back, 0)][:3]:
            why.append(_clean(f"{x['firm']}: {x['from'] or 'new'} to {x['to']}"))
        for x in [x for x in events["filings"] if x["type"].startswith("8-K") and close(x, back, 1)][:1]:
            why.append("8-K filing" + (f" on {x['date']}" if x["date"] != d.isoformat() else ""))
        if abs(row["market"]) > 0.5 * abs(row["move"]) and row["market"] * row["move"] > 0:
            why.append(f"Whole market moved, worth {row['market']:+.1%}")
        if reshuffle(d, ticker):
            why.append(reshuffle(d, ticker))
        news = [x for x in events["news"] if close(x, back, 1)]
        if not news and headlines:
            news = headlines(d)
        sign = 1 if row["move"] > 0 else -1
        # Headlines that speak of a move in the same direction first, then those from the day itself
        news = sorted(news, key=lambda x: (-sign * direction(x["title"]), x["date"] != d.isoformat()))
        fits = any(direction(x["title"]) == sign for x in news)
        for x in news[:3]:
            links.append(dict(title=_clean(x["title"]), source=_clean(x.get("source", "")), url=x["url"] if str(x.get("url", "")).startswith("https://") and not set(x["url"]) & set(" ()<>|") else None))
        row.update(why=why, news=links, fits=fits)
    return rows


def window(d: date) -> tuple[date, date]:
    return d - timedelta(days=3 if d.weekday() == 0 else 1), d + timedelta(days=2)
