"""Value as a range. The inputs move together, thousands of times, instead of one at a time."""
from __future__ import annotations

import numpy as np

from .valuation import Inputs

LEVELS = (10, 25, 50, 75, 90)


def _paths(first, last, n: int) -> np.ndarray:
    """One straight line per run: shape (runs, years)."""
    step = np.linspace(0, 1, n)
    return np.asarray(first)[:, None] * (1 - step) + np.asarray(last)[:, None] * step


def dcf_many(i: Inputs, c, g0, tg, margin, margin_long, wacc, capex_long) -> np.ndarray:
    """The same DCF as valuation.dcf, for many inputs at once. Equity value, reporting currency."""
    n = i.years
    growth, m, capex = _paths(g0, tg, n), _paths(margin, margin_long, n), _paths(np.full(len(g0), i.capex_pct), capex_long, n)
    rev = i.revenue * np.cumprod(1 + growth, axis=1)
    before = np.c_[np.full(len(g0), i.revenue), rev[:, :-1]]
    ebit = rev * m
    fcf = ebit - np.maximum(0, ebit) * i.tax_rate + rev * i.da_pct - rev * capex - (rev - before) * i.nwc_pct
    t = np.arange(1, n + 1) - 0.5
    df = (1 + wacc)[:, None] ** -t
    da = np.minimum(i.da_pct, capex_long)
    last = rev[:, -1]
    fcf_t = last * (1 + tg) * ((margin_long + i.da_pct - da) * (1 - i.tax_rate) + da - capex_long) - last * tg * i.nwc_pct
    return (fcf * df).sum(1) + fcf_t / (wacc - tg) * df[:, -1] - c.claims


def payout_many(base: float, g0, tg, roe, ke, n: int) -> np.ndarray:
    """valuation.payout for many inputs at once. roe None = everything is paid out."""
    growth = _paths(g0, tg, n)
    earned = base * np.cumprod(1 + growth, axis=1)
    share = 1.0 if roe is None else np.clip(1 - growth / roe[:, None], 0, 1)
    last = 1.0 if roe is None else 1 - tg / roe
    df = (1 + ke)[:, None] ** -(np.arange(1, n + 1) - 0.5)
    return (earned * share * df).sum(1) + earned[:, -1] * (1 + tg) * last / (ke - tg) * df[:, -1]


def _spread(a, floor: float, cap: float) -> float:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float(np.clip(a.std(ddof=1) if len(a) > 2 else floor, floor, cap))


def run(c, cfg: dict, inputs: Inputs | None, pay: dict | None, comps: dict, weights: dict, beta_se: float) -> dict | None:
    """Draws for each method and for the blend. In the blend every run picks one method, in proportion to its weight,
    so doubt about the right method makes the range wider and not narrower."""
    s = cfg["simulation"]
    n, rng = int(s["runs"]), np.random.default_rng(int(s.get("seed", 7)))
    f, rev = c.f, c.f["revenue"]
    erp = cfg["valuation"]["equity_risk_premium"]
    slack = 0.67 * (0.3 if np.isnan(beta_se) else min(beta_se, 0.6)) * erp
    # growth, margin and risk: good times lift growth and margins and lower the cost of capital together
    gm, gr = s["growth_margin"], s["growth_risk"]
    cov = np.array([[1, gm, gr], [gm, 1, gr], [gr, gr, 1]])
    z = rng.multivariate_normal(np.zeros(3), cov, n)
    draws, used = {}, {}
    if inputs is not None and "dcf" in weights:
        i = inputs
        sg, sm = _spread(rev[1:] / rev[:-1] - 1, 0.02, 0.10), _spread(f["ebit"] / rev, 0.015, 0.08)
        sw = float(np.hypot(slack * i.cap["we"], 0.005))
        tg = np.clip(i.terminal_growth + rng.normal(0, 0.004, n), 0, max(i.rf, i.terminal_growth))
        wacc = np.maximum(i.wacc + sw * z[:, 2], tg + 0.025)
        long = np.clip(i.capex_long + abs(i.capex_pct - i.capex_long) * 0.5 * np.abs(rng.normal(0, 1, n)), i.capex_long, max(i.capex_pct, i.capex_long))
        eq = dcf_many(i, c, i.growth_start + sg * z[:, 0], tg, i.ebit_margin + 0.5 * sm * z[:, 1], i.margin_long + sm * z[:, 1], wacc, long)
        draws["dcf"] = np.maximum(0, c.to_quote(eq))
        used = dict(growth=sg, margin=sm, wacc=sw)
    if pay is not None and "payout" in weights:
        p = pay
        tg = np.clip(p["tg"] + rng.normal(0, 0.004, n), 0, max(p["rf"], p["tg"]))
        ke = np.maximum(p["ke"] + float(np.hypot(slack, 0.005)) * z[:, 2], tg + 0.025)
        g0 = p["g0"] + 0.02 * z[:, 0]
        roe = None if p["roe"] is None else np.clip(p["roe"] + _spread(f["net_income"] / c.book, 0.015, 0.05) * z[:, 1], 0.05, 0.40)
        draws["payout"] = np.maximum(0, c.to_quote(payout_many(p["base"], g0, tg, roe, ke, len(p["path"]))))
    if comps["each"] and "peers" in weights:
        draws["peers"] = np.maximum(0, rng.choice(np.array(comps["each"]), n) * np.exp(rng.normal(0, 0.10, n)))
    if not draws:
        return None
    names = list(draws)
    w = np.array([weights[k] for k in names], float)
    pick = rng.choice(len(names), n, p=w / w.sum())
    blend = np.array([draws[k] for k in names])[pick, np.arange(n)]
    return dict(draws=draws, blend=blend, runs=n, spreads=used,
                table={k: np.percentile(v, LEVELS) for k, v in {**draws, "blend": blend}.items()},
                above=float((blend > c.price).mean()))
