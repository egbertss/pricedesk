"""Turns numbers into a score and checks them against your rules."""
from __future__ import annotations

import numpy as np

from .data import Company
from .valuation import _median3


def fundamentals(c: Company, tax: float) -> dict:
    f, rev = c.f, c.f["revenue"]
    invested = f["equity"][-1] + np.nan_to_num(f["minority"][-1]) + c.net_debt
    if invested <= 0:  # more cash than capital: count the cash too, which gives the lower ROIC
        invested += c.cash
    n = len(rev) - 1
    fcf = f["cfo"] - f["capex"]
    ebitda = c.ttm["ebitda"]
    fin = c.is_financial
    return dict(
        revenue_cagr=(rev[-1] / rev[0]) ** (1 / n) - 1 if n > 0 and rev[0] > 0 else np.nan,
        gross_margin=f["gross_profit"][-1] / rev[-1],
        ebit_margin=f["ebit"][-1] / rev[-1],
        margin_change=f["ebit"][-1] / rev[-1] - f["ebit"][0] / rev[0] if n > 0 else np.nan,
        roic=np.nan if fin or invested <= 0 else f["ebit"][-1] * (1 - tax) / invested,
        dividend_yield=np.nan_to_num(f["dividends"][-1]) / c.mcap,
        utility=c.sector == "Utilities",
        roe=f["net_income"][-1] / f["equity"][-1] if f["equity"][-1] > 0 else np.nan,
        fcf=fcf[-1],
        fcf_conversion=np.nan if fin else _median3(np.where(f["net_income"] > 0, fcf / f["net_income"], np.nan)),
        fcf_yield=np.nan if fin else fcf[-1] / c.mcap,
        net_debt_ebitda=np.nan if fin or not ebitda > 0 else c.net_debt / ebitda,
        interest_cover=np.nan if fin or not f["interest"][-1] > 0 else f["ebit"][-1] / f["interest"][-1],
    )


def ramp(x, worst: float, best: float) -> float:
    if x is None or np.isnan(x):
        return np.nan
    return float(np.clip((x - worst) / (best - worst), 0, 1) * 100)


def score(m: dict, trend: dict, liq: dict | None, financial: bool, cfg: dict) -> dict:
    r = cfg["ramps"]

    def avg(*names):
        v = [ramp(m.get(n), *r[n]) for n in names]
        v = [x for x in v if not np.isnan(x)]
        return float(np.mean(v)) if v else np.nan

    known = [v for v in trend["checks"].values() if v is not None]
    pillars = {
        "quality": avg("roe", "revenue_cagr") if financial
        else avg("roic_spread", "revenue_cagr", "fcf_conversion", "margin_change"),
        "value": avg("upside") if financial else avg("upside", "fcf_yield"),
        "balance_sheet": np.nan if financial else avg("net_debt_ebitda", "interest_cover"),
        "trend": 100 * sum(known) / len(known) if known else np.nan,
        "liquidity": avg("adv", "high_low_spread") if liq else np.nan,
    }
    w = {k: cfg["weights"].get(k, 0) for k, v in pillars.items() if not np.isnan(v)}
    total = sum(pillars[k] * w[k] for k in w) / sum(w.values()) if sum(w.values()) else np.nan
    return dict(pillars=pillars, total=total)


def check_rules(m: dict, trend: dict, total: float, financial: bool, cfg: dict) -> tuple[list, str]:
    """Returns [(rule, detail, True/False/None)] and PASS, WATCH or FAIL. None means no data."""
    rules, out = cfg["rules"], []

    def add(kind, label, value, ok, text):
        missing = value is None or (isinstance(value, float) and np.isnan(value))
        out.append((kind, label, "no data" if missing else text(value), None if missing else bool(ok(value))))

    base = cfg["investor"]["base_currency"]
    if "min_adv" in rules:
        add("business", f"Trades at least {rules['min_adv']/1e6:,.0f}m {base} a day", m.get("adv"),
            lambda v: v >= rules["min_adv"], lambda v: f"{v/1e6:,.1f}m")
    if "max_net_debt_ebitda" in rules and not financial:
        limit = rules.get("max_net_debt_ebitda_utilities", rules["max_net_debt_ebitda"]) if m.get("utility") else rules["max_net_debt_ebitda"]
        add("business", f"Net debt / EBITDA at most {limit}x", m.get("net_debt_ebitda"),
            lambda v: v <= limit, lambda v: f"{v:.1f}x")
    if "min_roic_spread" in rules and not financial and not m.get("utility"):
        add("business", f"ROIC beats WACC by {rules['min_roic_spread']:.0%} or more", m.get("roic_spread"),
            lambda v: v >= rules["min_roic_spread"], lambda v: f"{v:+.1%}")
    if "min_upside" in rules:
        add("price", f"Upside of at least {rules['min_upside']:.0%}", m.get("upside"),
            lambda v: v >= rules["min_upside"], lambda v: f"{v:+.1%}")
    if "max_method_gap" in rules and "method_gap" in m:
        add("price", f"Methods within {rules['max_method_gap']:g}x of each other", m["method_gap"],
            lambda v: v <= rules["max_method_gap"], lambda v: f"{v:.1f}x" if v < np.inf else "one gives zero")
    if rules.get("require_uptrend"):
        add("price", "Above a rising 200-day average", trend["uptrend"], bool, lambda v: "yes" if v else "no")
    if "min_score" in rules:
        add("price", f"Score of at least {rules['min_score']}", total,
            lambda v: v >= rules["min_score"], lambda v: f"{v:.0f}")

    if any(ok is False for kind, *_, ok in out if kind == "business"):
        verdict = "FAIL"
    elif all(ok for *_, ok in out):
        verdict = "PASS"
    else:
        verdict = "WATCH"
    return out, verdict
