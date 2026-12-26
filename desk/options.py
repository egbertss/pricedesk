"""Options positioning and short interest.

Yahoo shows today's option chain only. Every run saves it in history/, so
movements in open interest appear from the second run on.
"""
from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["expiry", "type", "strike", "bid", "ask", "lastPrice", "volume", "openInterest"]
KEY = ["expiry", "type", "strike"]


def _cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(kind: str, s: float, k: float, t: float, r: float, v: float) -> float:
    d1 = (math.log(s / k) + (r + v * v / 2) * t) / (v * math.sqrt(t))
    d2 = d1 - v * math.sqrt(t)
    call = s * _cdf(d1) - k * math.exp(-r * t) * _cdf(d2)
    return call if kind == "call" else call - s + k * math.exp(-r * t)


def implied_vol(kind: str, price: float, s: float, k: float, t: float, r: float) -> float:
    """Black-Scholes, no dividends. nan if no volatility between 1% and 500% fits the price."""
    lo, hi = 0.01, 5.0
    if not price > 0 or not bs(kind, s, k, t, r, lo) <= price <= bs(kind, s, k, t, r, hi):
        return np.nan
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if bs(kind, s, k, t, r, mid) < price else (lo, mid)
    return (lo + hi) / 2


def analyse(chain: pd.DataFrame, spot: float, rate: float, realised: float, today: date | None = None) -> dict:
    today = today or date.today()
    ch = chain[COLS].copy()
    for c in COLS[2:]:
        ch[c] = pd.to_numeric(ch[c], errors="coerce")
    ch[["volume", "openInterest"]] = ch[["volume", "openInterest"]].fillna(0)
    ch["days"] = [(date.fromisoformat(e) - today).days for e in ch["expiry"]]
    ch = ch[ch["days"] > 0]
    if ch.empty:
        raise ValueError("no live option contracts")
    quoted = (ch["bid"] > 0) & (ch["ask"] >= ch["bid"])
    ch["mid"] = np.where(quoted, (ch["bid"] + ch["ask"]) / 2, ch["lastPrice"])
    stale = 1 - quoted.mean()

    calls, puts = ch[ch["type"] == "call"], ch[ch["type"] == "put"]

    def pc(col):
        return puts[col].sum() / calls[col].sum() if calls[col].sum() > 0 else np.nan

    days = sorted(ch["days"].unique())
    near = min(days, key=lambda d: (d < 7, abs(d - 30)))  # expiry closest to 30 days
    e = ch[ch["days"] == near]
    t = near / 365

    def vol_at(kind, target):
        side = e[(e["type"] == kind) & (e["mid"] > 0)]
        if side.empty:
            return np.nan
        row = side.loc[(side["strike"] - target).abs().idxmin()]
        if abs(row["strike"] / target - 1) > 0.04:  # no strike near enough to compare
            return np.nan
        return implied_vol(kind, row["mid"], spot, row["strike"], t, rate)

    atm = [v for v in (vol_at("call", spot), vol_at("put", spot)) if not np.isnan(v)]
    iv = float(np.mean(atm)) if atm else np.nan
    # Deep in-the-money contracts are mostly financing or early exercise, so they are left out.
    call = ch["type"] == "call"
    near_money = np.where(call, ch["strike"] >= 0.95 * spot, ch["strike"] <= 1.05 * spot)
    unusual = ch[(ch["volume"] >= 500) & (ch["volume"] > 2 * ch["openInterest"]) & near_money].copy()
    unusual["premium"] = unusual["volume"] * unusual["mid"] * 100
    return dict(
        chain=ch[KEY + ["volume", "openInterest", "mid"]], spot=spot, days=int(near), expiries=len(days), stale=float(stale),
        pc_volume=pc("volume"), pc_oi=pc("openInterest"), volume=float(ch["volume"].sum()), oi=float(ch["openInterest"].sum()),
        iv=iv, realised=realised, move=iv * math.sqrt(t) if not np.isnan(iv) else np.nan,
        skew=vol_at("put", 0.9 * spot) - vol_at("call", 1.1 * spot),
        unusual=unusual.sort_values("premium", ascending=False).head(5),
        biggest=ch.sort_values("openInterest", ascending=False).head(5),
    )


def track(o: dict, ticker: str, folder: Path, today: date | None = None) -> dict | None:
    """Save today's chain and compare with the last earlier one."""
    today = today or date.today()
    folder.mkdir(parents=True, exist_ok=True)
    now = o["chain"]
    old = sorted(p for p in folder.glob(f"{ticker}_????-??-??.csv") if p.stem[-10:] < today.isoformat())
    if now["openInterest"].sum() > 0:  # Yahoo sometimes returns zeros before the open
        now.to_csv(folder / f"{ticker}_{today.isoformat()}.csv", index=False)
    if not old:
        return None
    before = pd.read_csv(old[-1])
    # Expired contracts are dropped, otherwise every expiry looks like a sell-off.
    before = before[before["expiry"] > today.isoformat()]
    # Compare only expiries seen both times, because the window of expiries rolls forward.
    shared = set(before["expiry"]) & set(now["expiry"])
    m = now[now["expiry"].isin(shared)].merge(before[before["expiry"].isin(shared)], on=KEY, how="outer", suffixes=("", "_old"))
    if m.empty:
        return None
    m["change"] = m["openInterest"].fillna(0) - m["openInterest_old"].fillna(0)
    by = m.groupby("type")["change"].sum()
    top = m[m["change"] != 0]
    top = top.loc[top["change"].abs().sort_values(ascending=False).index].head(5)
    return dict(since=old[-1].stem[-10:], calls=float(by.get("call", 0)), puts=float(by.get("put", 0)), top=top)


def short_interest(info: dict) -> dict | None:
    def n(k):
        try:
            return float(info.get(k))
        except (TypeError, ValueError):
            return np.nan
    now, before = n("sharesShort"), n("sharesShortPriorMonth")
    if not now > 0:
        return None
    stamp = n("dateShortInterest")
    return dict(shares=now, change=now / before - 1 if before > 0 else np.nan, float_pct=n("shortPercentOfFloat"),
                days=n("shortRatio"), date=None if np.isnan(stamp) else pd.Timestamp(stamp, unit="s").date())
