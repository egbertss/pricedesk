"""Is the whole market helping or not? Five plain questions, from free index and fund prices."""
from __future__ import annotations

import pandas as pd

from desk.data import DataError

from . import signals
from .source import clean

SECTORS = {"XLK": "Technology", "XLF": "Financials", "XLV": "Health care", "XLE": "Energy", "XLI": "Industrials", "XLY": "Consumer cyclical",
           "XLP": "Consumer staples", "XLU": "Utilities", "XLB": "Materials", "XLRE": "Real estate", "XLC": "Communication"}


def read(source) -> dict:
    def get(t):
        try:
            return clean(source.bars(t))
        except DataError:
            return None
    spy, vix, vix3 = get("SPY"), get("^VIX"), get("^VIX3M")
    checks, sectors = [], []
    if spy is not None:
        t = signals.trend(spy)
        checks.append(("S&P 500 above its 200-day average", f"{spy['Close'].iloc[-1] / spy['Close'].rolling(200).mean().iloc[-1] - 1:+.1%}", t["checks"][0][1] if t["checks"] else None))
    if vix is not None:
        v = float(vix["Close"].iloc[-1])
        checks.append(("VIX under 20 (expected swings are normal)", f"{v:.1f}", v < 20))
        if vix3 is not None:
            r = v / float(vix3["Close"].iloc[-1])
            checks.append(("One-month VIX below the three-month (no panic)", f"{r:.2f}", r < 1))
    for k, name in SECTORS.items():
        d = get(k)
        if d is not None and len(d) > 260:
            sectors.append(dict(ticker=k, name=name, above=bool(d["Close"].iloc[-1] > d["Close"].rolling(200).mean().iloc[-1]), month=signals.change(d["Adj Close"], 21), half=signals.change(d["Adj Close"], 126)))
    if len(sectors) > 6:
        up = sum(x["above"] for x in sectors)
        checks.append(("At least 7 in 10 sectors above their 200-day average", f"{up} of {len(sectors)}", up >= 0.7 * len(sectors)))
    a, b = get("HYG"), get("IEF")
    if a is not None and b is not None:
        gap = signals.change(a["Adj Close"], 63) - signals.change(b["Adj Close"], 63)
        checks.append(("Risky bonds beat government bonds over three months", f"{gap:+.1%}", gap > 0))
    known = [ok for _, _, ok in checks if ok is not None]
    share = sum(known) / len(known) if known else None
    return dict(checks=checks, sectors=sorted(sectors, key=lambda x: -x["half"]), up=checks[0][2] if spy is not None and checks else None,
                label="Unknown" if share is None or len(known) < 3 else "Risk on" if share >= .8 else "Risk off" if share <= .4 else "Mixed")
