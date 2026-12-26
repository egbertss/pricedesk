"""Cost of capital at market values: common equity, debt and preferred shares."""
from __future__ import annotations

import numpy as np

from .data import Company

NO_INTEREST_COVER = 4.0  # used when a company has debt but Yahoo gives no interest: roughly an A- credit


def rating(cover: float, table: list) -> tuple[str, float]:
    """table: [lowest cover, rating, spread], from worst to best."""
    row = table[0]
    for line in table:
        if cover >= line[0]:
            row = line
    return row[1], float(row[2])


def debt_value(face: float, interest: float, kd: float, years: float) -> float:
    """Debt priced as one bond: today's interest bill plus face value at maturity, discounted at today's cost of debt."""
    if not face > 0:
        return 0.0
    if not interest > 0:
        return face
    value = interest * (1 - (1 + kd) ** -years) / kd + face / (1 + kd) ** years
    return float(np.clip(value, 0.6 * face, 1.2 * face))


def cost_of_capital(c: Company, cfg: dict, beta: float, tax: float) -> dict:
    v, ov, rf = cfg["valuation"], c.overrides, cfg["rates"][c.fin_ccy]
    if not c.f["ebit"][-1] > 0:
        tax = 0.0  # a loss-maker has no profit to deduct interest from
    premium = v.get("extra_premium", 0.0)
    ke = rf + beta * v["equity_risk_premium"] + premium

    ebit, interest = float(c.f["ebit"][-1]), float(np.nan_to_num(c.f["interest"][-1]))
    cover = ebit / interest if interest > 0 else NO_INTEREST_COVER
    grade, spread = rating(cover, cfg["credit"]["spreads"])
    kd_rating = rf + min(spread, cfg["credit"].get("max_spread", 0.10))
    kd = ov.get("kd", kd_rating)
    years = ov.get("debt_maturity", cfg["credit"].get("maturity", 6))
    # Yahoo's latest debt often includes leases that the annual figure leaves out, so interest is set against the annual one.
    same = c.f["debt"][-1] if c.f["debt"][-1] > 0 else c.debt
    paid = interest / same if same > 0 and interest > 0 else np.nan
    debt = debt_value(c.debt, np.nan_to_num(paid) * c.debt, kd, years)

    pref_paid = float(np.nan_to_num(c.f["preferred_dividends"][-1]))
    kp = min(ke, pref_paid / c.preferred) if c.preferred > 0 and pref_paid > 0 else kd + 0.01

    total = c.mcap + debt + c.preferred
    raw = (c.mcap * ke + debt * kd * (1 - tax) + c.preferred * kp) / total
    return dict(rf=rf, erp=v["equity_risk_premium"], premium=premium, beta=beta, ke=ke, ebit=ebit, interest=interest, cover=cover,
                rating=grade, spread=spread, kd_rating=kd_rating, kd=kd, kd_paid=paid, debt_accounts=float(same),
                maturity=years, debt=debt, pref_paid=pref_paid, kp=kp, tax=tax, total=total, we=c.mcap / total, wd=debt / total,
                wp=c.preferred / total, raw=raw, floor=v["wacc_floor"], wacc=ov.get("wacc", max(raw, v["wacc_floor"])))


def peer_betas(c: Company, peers: list[tuple[Company, float]], tax: float) -> dict | None:
    """Peers' betas without their debt, median, with this company's debt put back."""
    rows = [dict(name=p.name, beta=b, debt=p.debt, mcap=p.mcap, bare=b / (1 + (1 - tax) * p.debt / p.mcap))
            for p, b in peers if not p.is_financial]
    if len(rows) < 2:
        return None
    middle = float(np.median([r["bare"] for r in rows]))
    return dict(rows=rows, median=middle, relevered=middle * (1 + (1 - tax) * c.debt / c.mcap))
