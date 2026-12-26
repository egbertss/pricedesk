"""Recognises the type of company, because no single method values a bank, a start-up and Coca-Cola."""
from __future__ import annotations

import numpy as np

LABEL = {
    "steady": "Steady company", "growth": "High growth", "unprofitable": "Not profitable yet", "dividend": "Mature dividend payer",
    "cyclical": "Cyclical", "bank": "Bank or insurer", "property": "Property company",
}
METHODS = {
    "steady": "DCF and peers.",
    "growth": "Ten-year DCF from analyst growth, with beta drifting towards 1, and peers.",
    "unprofitable": "Ten-year DCF in which the margin climbs to a mature level, and peers on EV/Sales.",
    "dividend": "DCF, a payout model, a dividend discount model and peers.",
    "cyclical": "DCF and EV/EBITDA on the average margin of the cycle, not on this year's.",
    "bank": "Payout model and peers on P/E and P/B. A DCF does not work, because debt is their raw material.",
    "property": "Dividend model and peers on P/FFO. Accounting profit is distorted by depreciation of buildings.",
}
CYCLICAL = ("semiconductor", "auto ", "airline", "steel", "aluminum", "copper", "chemical", "residential construction", "shipping",
            "trucking", "farm & heavy", "lumber", "oil", "coal", "mining", "gold", "building materials", "recreational vehicles")
FEE_BUSINESSES = ("financial data", "insurance brokers")  # finance by name, but no balance-sheet lending


def past_growth(rev: np.ndarray) -> float:
    n = min(3, len(rev) - 1)
    return (rev[-1] / rev[-1 - n]) ** (1 / n) - 1 if n > 0 and rev[-1 - n] > 0 else np.nan


def analyst_growth(c) -> float:
    g = c.info.get("consensusGrowth")
    return np.nan if g is None else float(g)


def dividends(c) -> float:
    d = c.f["dividends"][-1]
    return 0.0 if np.isnan(d) else float(d)


def classify(c) -> tuple[str, str]:
    """(kind, reason in plain words)."""
    f, rev, industry = c.f, c.f["revenue"], c.industry.lower()
    if c.sector == "Real Estate" and "services" not in industry:
        return "property", "Yahoo lists it under real estate"
    if c.sector == "Financial Services" and not any(x in industry for x in FEE_BUSINESSES):
        weight = f["assets"][-1] / rev[-1]
        light = ("credit services" in industry and weight < 6) or ("asset management" in industry and weight < 10)
        if not light:
            return "bank", "it earns money on its balance sheet"
    margin = c.ttm["ebitda"] / c.ttm["revenue"] - np.nan_to_num(f["da"][-1] / rev[-1])
    if margin <= 0 or np.isnan(margin):
        return "unprofitable", "it makes no operating profit over the last twelve months"
    steps = rev[1:] / rev[:-1] - 1
    if any(x in industry for x in CYCLICAL) and len(steps) and steps.min() < -0.05:
        return "cyclical", f"revenue fell {-steps.min():.0%} in one of the last years and the industry moves in cycles"
    past, ahead = past_growth(rev), analyst_growth(c)
    top = np.nanmax([past, ahead, -1])
    if top >= 0.25:
        return "growth", f"revenue grew {past:.0%} a year" + ("" if np.isnan(ahead) else f" and analysts expect {ahead:.0%}")
    paid, ni = dividends(c), c.ttm["net_income"]
    if ni > 0 and paid / c.mcap >= 0.02 and paid / ni >= 0.40 and top < 0.10:
        return "dividend", f"it yields {paid / c.mcap:.1%}, pays out {paid / ni:.0%} of profit and grows slowly"
    return "steady", "it is profitable, without extreme growth or cycles"
