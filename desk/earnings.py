"""What happened on past reports, and what options charge for the next one."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd


def history(rows: list[dict], prices: pd.DataFrame, today: date | None = None, keep: int = 8) -> dict:
    """rows: date, estimate, actual. The move runs from the last close before the report day to the first close after
    it, so it is right for reports before the open and after the close."""
    today = today or date.today()
    close = prices["Close"].dropna()
    dates = sorted(date.fromisoformat(r["date"]) for r in rows)
    past = []
    for r in sorted(rows, key=lambda r: r["date"], reverse=True):
        d = pd.Timestamp(r["date"])
        if d.date() >= today or r["actual"] is None:
            continue
        before, after = close[close.index < d], close[close.index > d]
        move = float(after.iloc[0] / before.iloc[-1] - 1) if len(before) and len(after) else np.nan
        beat = None if r["estimate"] is None else r["actual"] > r["estimate"]
        past.append(dict(date=d.date(), beat=beat, move=move))
        if len(past) == keep:
            break
    moves = np.array([p["move"] for p in past if not np.isnan(p["move"])])
    judged = [p["beat"] for p in past if p["beat"] is not None]
    upcoming = [d for d in dates if d >= today]
    return dict(next=upcoming[0] if upcoming else None, days=(upcoming[0] - today).days if upcoming else None, past=past,
                beats=sum(judged), judged=len(judged), average=float(np.abs(moves).mean()) if len(moves) else np.nan,
                worst=float(moves.min()) if len(moves) else np.nan)


def event_cost(chain: pd.DataFrame, spot: float, report: date) -> dict | None:
    """Straddle and protective put on the first expiry after the report."""
    after = sorted(e for e in chain["expiry"].unique() if e > report.isoformat())
    if not after:
        return None
    e = chain[(chain["expiry"] == after[0]) & (chain["mid"] > 0)]
    calls, puts = (e[e["type"] == k].set_index("strike")["mid"] for k in ("call", "put"))
    both = calls.index.intersection(puts.index)
    if both.empty:
        return None
    k = min(both, key=lambda x: abs(x - spot))
    if abs(k / spot - 1) > 0.04:
        return None
    guard = min(puts.index, key=lambda x: abs(x - 0.95 * spot))
    near = abs(guard / (0.95 * spot) - 1) <= 0.03
    return dict(expiry=after[0], straddle=float((calls[k] + puts[k]) / spot),
                put_strike=float(guard) if near else np.nan, put_cost=float(puts[guard] / spot) if near else np.nan)
