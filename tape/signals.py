"""What the price is doing: trend, momentum, levels, and today's setups with what came after them before."""
from __future__ import annotations

import numpy as np
import pandas as pd

AHEAD = 20  # trading days used to judge what came after a signal


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    down = -d.clip(upper=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return (100 - 100 / (1 + up / down.replace(0, np.nan))).where(down > 0, 100.0).where(up.notna())


def atr(d: pd.DataFrame, n: int = 20) -> pd.Series:
    """Average true range: how far the price normally travels in a day, gaps included."""
    before = d["Close"].shift()
    true = pd.concat([d["High"] - d["Low"], (d["High"] - before).abs(), (d["Low"] - before).abs()], axis=1).max(axis=1)
    return true.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def adx(d: pd.DataFrame, n: int = 14) -> pd.Series:
    """Strength of a trend, whichever way it goes. Above 25 is usually called a trend."""
    up, down = d["High"].diff(), -d["Low"].diff()
    plus, minus = up.where((up > down) & (up > 0), 0.0), down.where((down > up) & (down > 0), 0.0)
    a = atr(d, n)
    p, m = (100 * x.ewm(alpha=1 / n, adjust=False, min_periods=n).mean() / a for x in (plus, minus))
    return (100 * (p - m).abs() / (p + m).replace(0, np.nan)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def change(s: pd.Series, days: int) -> float:
    return float(s.iloc[-1] / s.iloc[-1 - days] - 1) if len(s) > days else np.nan


def strength(s: pd.Series) -> float:
    """Return over 3, 6, 9 and 12 months with the last quarter counted twice. Used to rank stocks against each other."""
    v = [change(s, n) for n in (63, 126, 189, 252)]
    return float(0.4 * v[0] + 0.2 * v[1] + 0.2 * v[2] + 0.2 * v[3])


def trend(d: pd.DataFrame, bench: pd.Series | None = None) -> dict:
    """Six plain questions. Five or more yes is an uptrend, one or fewer a downtrend."""
    c = d["Close"]
    if len(c) < 260:
        return dict(label="Too little history", score=None, checks=[])
    m50, m200 = c.rolling(50).mean(), c.rolling(200).mean()
    w = c.resample("W-FRI").last().dropna()
    p = float(c.iloc[-1])
    checks = [("Price above the 200-day average", p > m200.iloc[-1]), ("50-day average above the 200-day", m50.iloc[-1] > m200.iloc[-1]),
              ("200-day average higher than a month ago", m200.iloc[-1] > m200.iloc[-22]), ("Weekly: 10-week average above the 40-week", w.rolling(10).mean().iloc[-1] > w.rolling(40).mean().iloc[-1]),
              ("Up over 12 months, last month left out", c.iloc[-22] > c.iloc[-253])]
    if bench is not None:
        j = pd.concat([d["Adj Close"], bench], axis=1, join="inner").dropna()
        if len(j) > 130:
            checks.append(("Ahead of the market over six months", change(j.iloc[:, 0], 126) > change(j.iloc[:, 1], 126)))
    yes = sum(bool(ok) for _, ok in checks)
    share = yes / len(checks)
    return dict(label="Uptrend" if share >= 0.8 else "Downtrend" if share <= 0.2 else "Mixed", score=yes, checks=[(a, bool(b)) for a, b in checks])


def levels(d: pd.DataFrame, days: int = 504, wing: int = 5) -> dict:
    """Prices where the share turned around more than once. Turning points closer than one ATR count as one level."""
    x = d.iloc[-days:]
    width = float(atr(d).iloc[-1])
    span = 2 * wing + 1
    tops = x["High"][x["High"] == x["High"].rolling(span, center=True).max()]
    lows = x["Low"][x["Low"] == x["Low"].rolling(span, center=True).min()]
    points, groups = np.sort(np.r_[tops.to_numpy(), lows.to_numpy()]), []
    for v in points:
        if groups and v - np.mean(groups[-1]) <= width:
            groups[-1].append(v)
        else:
            groups.append([v])
    strong = [(float(np.mean(g)), len(g)) for g in groups if len(g) >= 3]
    p = float(d["Close"].iloc[-1])
    return dict(support=max((g for g in strong if g[0] < p), default=None), resistance=min((g for g in strong if g[0] > p), default=None))


def setups(d: pd.DataFrame) -> pd.DataFrame:
    """One True/False column per setup, for every day. Each uses only what was known at that day's close."""
    c, v = d["Close"], d["Volume"]
    m20, m50, m200 = (c.rolling(n).mean() for n in (20, 50, 200))
    a, loud = atr(d), v / v.rolling(50).median().shift()
    band = 4 * c.rolling(20).std() / m20
    rising = m200 > m200.shift(21)
    high55, low20 = d["High"].rolling(55).max().shift(), d["Low"].rolling(20).min().shift()
    out = pd.DataFrame({
        "Breakout: close above the 55-day high": (c > high55) & (c.shift() <= high55.shift()),
        "Breakout on heavy volume (1.5x normal)": (c > high55) & (c.shift() <= high55.shift()) & (loud > 1.5),
        "Dip in an uptrend: RSI(2) under 10 above a rising 200-day": (rsi(c, 2) < 10) & (c > m200) & rising,
        "Calm before a move: narrowest band in six months": band <= band.rolling(126).min(),
        "Stretched: over 4 ATR above the 50-day": c > m50 + 4 * a,
        "Washed out: over 4 ATR below the 50-day": c < m50 - 4 * a,
        "Breakdown: close under the 20-day low": (c < low20) & (c.shift() >= low20.shift()),
        "Golden cross: 50-day passes above the 200-day": (m50 > m200) & (m50.shift() <= m200.shift()),
        "Death cross: 50-day falls below the 200-day": (m50 < m200) & (m50.shift() >= m200.shift()),
    })
    return out.fillna(False).astype(bool)


def evidence(d: pd.DataFrame, flags: pd.Series, ahead: int = AHEAD) -> dict | None:
    """Return over the next month after this signal, against any other month. Signals closer than a month count once."""
    s = d["Adj Close"]
    later = s.shift(-ahead) / s - 1
    usual = float(later.iloc[200:].mean())
    picked, last = [], -ahead
    for k in np.flatnonzero(flags.to_numpy()):
        if k - last >= ahead and k + ahead < len(s):
            picked.append(float(later.iloc[k]))
            last = k
    if len(picked) < 5:
        return dict(count=len(picked), after=np.nan, usual=usual, up=np.nan, t=np.nan)
    x = np.array(picked)
    return dict(count=len(x), after=float(x.mean()), usual=usual, up=float((x > 0).mean()), t=float((x.mean() - usual) / (x.std(ddof=1) / np.sqrt(len(x)))))


def today(d: pd.DataFrame, within: int = 3) -> list[dict]:
    """Setups that appeared in the last few days, each with its own track record on this share."""
    all_, out = setups(d), []
    for name in all_:
        hit = np.flatnonzero(all_[name].iloc[-within:].to_numpy())
        if len(hit):
            out.append(dict(name=name, date=all_.index[len(all_) - within + hit[-1]].date(), **evidence(d, all_[name])))
    names = {x["name"][:8] for x in out if "heavy" in x["name"]}
    return [x for x in out if not (names and x["name"].startswith("Breakout: "))]  # the heavy-volume line already says it


def snapshot(d: pd.DataFrame, bench: pd.Series | None = None) -> dict:
    c, a = d["Close"], atr(d)
    year = d.iloc[-252:]
    p = float(c.iloc[-1])
    r = np.log(d["Adj Close"]).diff()
    vol = d["Volume"].iloc[-50:]
    day = c.diff().iloc[-50:]
    up, down = float(vol[day > 0].sum()), float(vol[day < 0].sum())
    out = dict(price=p, date=d.index[-1].date(), day=change(c, 1), week=change(c, 5), month=change(c, 21), quarter=change(c, 63), half=change(c, 126), year=change(c, 252),
               high=float(year["High"].max()), low=float(year["Low"].min()), rsi=float(rsi(c).iloc[-1]), atr=float(a.iloc[-1]), adx=float(adx(d).iloc[-1]),
               vol=float(r.iloc[-21:].std() * np.sqrt(252)), vol_year=float(r.iloc[-252:].std() * np.sqrt(252)), strength=strength(d["Adj Close"]),
               volume=float(d["Volume"].iloc[-1] / d["Volume"].iloc[-51:-1].median()) if len(d) > 51 and d["Volume"].iloc[-51:-1].median() > 0 else np.nan,
               buying=up / down if down > 0 else np.nan, traded=float((c * d["Volume"]).iloc[-50:].mean()))
    out["from_high"], out["from_low"] = p / out["high"] - 1, p / out["low"] - 1
    if bench is not None:
        j = pd.concat([d["Adj Close"], bench], axis=1, join="inner").dropna()
        out["ahead"] = change(j.iloc[:, 0], 126) - change(j.iloc[:, 1], 126)
    return out


def plan(d: pd.DataFrame, cfg: dict, to_base: float = 1.0) -> dict:
    """How many shares, and where you are wrong. The size follows from the stop, so a wild share gets a small position."""
    t = cfg["trade"]
    p, a = float(d["Close"].iloc[-1]), float(atr(d).iloc[-1])
    stop = max(p - t["stop_atr"] * a, p * 0.01)
    lose = t["account"] * t["risk"]
    by_risk, by_size = lose / ((p - stop) * to_base), t["account"] * t["max_position"] / (p * to_base)
    shares = int(min(by_risk, by_size))
    trail = float((d["High"].rolling(22).max() - t["trail_atr"] * atr(d)).iloc[-1])
    return dict(price=p, atr=a, stop=stop, trail=trail, shares=shares, value=shares * p * to_base, loss=shares * (p - stop) * to_base, target=p + 2 * (p - stop),
                capped=by_size < by_risk, account=t["account"], risk=t["risk"])
