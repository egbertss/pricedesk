"""What option prices say about the future: the whole distribution, the price of the next report and whether options are dear."""
from __future__ import annotations

import math
from datetime import date

import numpy as np
import pandas as pd

from .options import implied_vol

_cdf = np.vectorize(lambda x: 0.5 * (1 + math.erf(x / math.sqrt(2))))


def _forward(e: pd.DataFrame, spot: float, t: float, r: float) -> float:
    """Forward price from put-call parity at the strikes around the price. It contains dividends and borrowing cost."""
    p = e.pivot_table(index="strike", columns="type", values="mid")
    if not {"call", "put"} <= set(p.columns):
        return spot * math.exp(r * t)
    p = p.dropna()
    p = p[(p > 0).all(axis=1) & (np.abs(p.index / spot - 1) < 0.05)]
    if p.empty:
        return spot * math.exp(r * t)
    f = float(np.median(p.index + math.exp(r * t) * (p["call"] - p["put"])))
    return f if abs(f / spot - 1) < 0.1 else spot * math.exp(r * t)


def _atm(e: pd.DataFrame, f: float, t: float, r: float) -> float:
    s, v = f * math.exp(-r * t), []
    for kind in ("call", "put"):
        side = e[(e["type"] == kind) & (e["mid"] > 0)]
        if len(side):
            row = side.loc[(side["strike"] - f).abs().idxmin()]
            if abs(row["strike"] / f - 1) < 0.04:
                v.append(implied_vol(kind, row["mid"], s, row["strike"], t, r))
    v = [x for x in v if not np.isnan(x)]
    return float(np.mean(v)) if v else np.nan


def density(e: pd.DataFrame, f: float, t: float, r: float, atm: float) -> dict | None:
    """Breeden and Litzenberger (1978): the second derivative of call prices is the distribution. Prices come from a smooth
    volatility smile, because raw quotes are too rough to differentiate."""
    s, sd, pts = f * math.exp(-r * t), atm * math.sqrt(t), []
    for _, row in e[e["mid"] > 0].iterrows():
        otm = row["type"] == ("call" if row["strike"] >= f else "put")
        k = math.log(row["strike"] / f) / sd
        if otm and abs(k) < 3:
            v = implied_vol(row["type"], row["mid"], s, row["strike"], t, r)
            if 0.03 < v < 3:
                pts.append((k, v))
    if len(pts) < 6 or min(p[0] for p in pts) > -0.8 or max(p[0] for p in pts) < 0.8:
        return None
    k, v = np.array(pts).T
    lo, hi = k.min(), k.max()
    fit = np.polyfit(k, v, 2, w=np.exp(-k ** 2 / 4))
    x = np.linspace(-6, 6, 1201)
    strikes = f * np.exp(x * sd)
    vol = np.maximum(0.3 * atm, np.polyval(fit, np.clip(x, lo, hi)))
    d1 = np.log(f / strikes) / (vol * math.sqrt(t)) + vol * math.sqrt(t) / 2
    call = f * _cdf(d1) - strikes * _cdf(d1 - vol * math.sqrt(t))
    pdf = np.maximum(0, np.gradient(np.gradient(call, strikes), strikes))
    cdf = np.concatenate([[0], np.cumsum((pdf[1:] + pdf[:-1]) / 2 * np.diff(strikes))])
    if not 0.9 < cdf[-1] < 1.1:
        return None
    cdf = cdf / cdf[-1]
    return dict(levels={p: float(np.interp(p / 100, cdf, strikes)) for p in (5, 10, 25, 50, 75, 90, 95)},
                chance=lambda price: float(np.interp(price, strikes, cdf)), strikes=len(pts))


def analyse(o: dict, rate: float, own_vol, report: date | None, today: date | None = None) -> dict:
    """o: the result of options.analyse. own_vol(days): this tool's own volatility forecast."""
    today, ch, spot = today or date.today(), o["chain"], o["spot"]
    term, dens = [], None
    for exp, e in ch.groupby("expiry"):
        days = (date.fromisoformat(exp) - today).days
        if days < 3:
            continue
        t = days / 365
        f = _forward(e, spot, t, rate)
        iv = _atm(e, f, t, rate)
        if np.isnan(iv):
            continue
        term.append(dict(expiry=exp, days=days, iv=iv, own=own_vol(days), forward=f))
        if days == o["days"]:
            d = density(e, f, t, rate, iv)
            if d:
                dens = dict(d, days=days, expiry=exp, low10=d["chance"](0.9 * spot), up10=1 - d["chance"](1.1 * spot))
                dens.pop("chance")
    out = dict(term=term, density=dens, event=None, premium=None, shape=None)
    near = min(term, key=lambda x: abs(x["days"] - 30)) if term else None
    if near and near["own"] > 0:
        out["premium"] = near["iv"] / near["own"] - 1
    if len(term) > 1:
        gap = term[-1]["iv"] - term[0]["iv"]
        out["shape"] = "rising: calm now, more risk later" if gap > 0.02 else "falling: the risk is expected soon" if gap < -0.02 else "flat"
    if report:
        before = [x for x in term if x["expiry"] < report.isoformat()]
        after = [x for x in term if x["expiry"] > report.isoformat()]
        if before and after:
            a, b = after[0], before[-1]
            extra = (a["iv"] ** 2 - b["iv"] ** 2) * a["days"] / 365  # variance that only the report can explain
            if extra > 0.005 ** 2 * math.pi / 2:  # under half a percent is noise
                out["event"] = dict(move=float(math.sqrt(extra) * math.sqrt(2 / math.pi)), sd=float(math.sqrt(extra)), before=b["expiry"], after=a["expiry"])
    return out
