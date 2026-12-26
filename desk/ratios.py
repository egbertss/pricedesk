"""Ratio analysis: DuPont, liquidity, growth the company can fund itself, and multiples that follow from its own fundamentals."""
from __future__ import annotations

import numpy as np

from . import kinds


def yearly(c) -> dict:
    f = c.f
    rev, cost = f["revenue"], f["cost"]
    with np.errstate(divide="ignore", invalid="ignore"):
        dso, dsi, dpo = 365 * f["receivables"] / rev, 365 * f["inventory"] / cost, 365 * f["payables"] / cost
        return {
            "Net margin": f["net_income"] / rev, "Asset turnover": rev / f["assets"], "Equity multiplier": f["assets"] / f["equity"],
            "ROE": f["net_income"] / f["equity"],
            "Current ratio": f["current_assets"] / f["current_liabilities"],
            "Quick ratio": (f["current_assets"] - np.nan_to_num(f["inventory"])) / f["current_liabilities"],
            "Interest cover": f["ebit"] / np.where(f["interest"] > 0, f["interest"], np.nan),
            "Days to collect (DSO)": dso, "Days in stock (DSI)": dsi, "Days to pay (DPO)": dpo,
            "Cash cycle, days": dso + np.nan_to_num(dsi) - dpo,
        }


def fundamentals(c, ke: float, tg: float) -> dict:
    """All per share figures in the quoted currency."""
    f, ni, book = c.f, c.ttm["net_income"], c.book
    roe = np.where(book > 0, f["net_income"] / book, np.nan)
    ok = roe[np.isfinite(roe)]
    avg = float(ok.mean()) if len(ok) else np.nan
    paid, back = kinds.dividends(c), float(np.nan_to_num(f["buybacks"][-1]))
    kept = 1 - paid / f["net_income"][-1] if f["net_income"][-1] > 0 else np.nan
    out = dict(avg_roe=avg, ke=ke, tg=tg,
               sustainable=roe[-1] * kept, eps=c.to_quote(ni), normal_eps=c.to_quote(avg * book[-1]) if book[-1] > 0 else np.nan,
               book=c.to_quote(book[-1]), tangible=c.to_quote(book[-1] - np.nan_to_num(f["intangibles"][-1])),
               ke_dividends=(paid + back) * (1 + tg) / c.mcap + tg if paid + back > 0 else np.nan, pe=np.nan, pb=np.nan)
    out["pvgo"] = 1 - ni / ke / c.mcap if ni > 0 else np.nan
    if avg > tg and ke > tg:
        r = min(avg, 0.40)
        out["pe"], out["pb"] = (1 - tg / r) / (ke - tg), (r - tg) / (ke - tg)
    return out
