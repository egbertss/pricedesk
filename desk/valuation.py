"""WACC, DCF, reverse DCF, scenarios, peer multiples and a paper LBO."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import kinds
from .capital import cost_of_capital
from .data import Company


def _median3(a) -> float:
    a = np.asarray(a, float)[-3:]
    a = a[~np.isnan(a)]
    return float(np.median(a)) if len(a) else np.nan


@dataclass
class Inputs:
    """Everything the DCF needs. The Excel file shows the same list."""
    revenue: float
    growth_start: float
    terminal_growth: float
    ebit_margin: float
    margin_long: float
    da_pct: float
    capex_pct: float
    capex_long: float
    nwc_pct: float
    tax_rate: float
    rf: float
    erp: float
    beta: float
    kd: float
    wacc: float
    wacc_raw: float
    years: int
    cap: dict | None = None      # how the WACC was built


def build_inputs(c: Company, cfg: dict, beta: float, target: float | None = None) -> tuple[Inputs, list[str]]:
    v, ov, f, notes = cfg["valuation"], c.overrides, c.f, []
    ccy = c.fin_ccy
    if ccy not in cfg["rates"] or ccy not in cfg["terminal_growth"]:
        raise ValueError(f"add {ccy} to [rates] and [terminal_growth] in strategy.toml")
    rf, erp = cfg["rates"][ccy], v["equity_risk_premium"]

    rev = f["revenue"]
    n = min(3, len(rev) - 1)
    cagr = (rev[-1] / rev[-1 - n]) ** (1 / n) - 1 if n > 0 and rev[-1 - n] > 0 else cfg["terminal_growth"][ccy]
    analysts, young = kinds.analyst_growth(c), c.kind in ("growth", "unprofitable")
    if v.get("growth_from") == "consensus" or young:
        if np.isnan(analysts):
            notes.append("No analyst growth on Yahoo, so past growth was used.")
        else:
            cagr = float(analysts)
    top = v.get("max_growth_fast", 0.6) if young else 0.05 if c.kind == "cyclical" else v["max_start_growth"]
    g = float(np.clip(cagr, v["min_start_growth"], top))
    if young and "beta" not in ov and beta < 1:  # a short, odd price history, not low risk
        beta = 1.0
    elif young and "beta" not in ov and beta > 1:  # a company that matures loses its extra risk on the way
        notes.append(f"Beta of {beta:.2f} was averaged with 1, because a company this young becomes less risky over ten years.")
        beta = (beta + 1) / 2
    if g != cagr and "growth_start" not in ov:
        notes.append(f"Starting growth of {cagr:.1%} was capped at {g:.1%}.")

    tax = _median3(np.where(f["pretax"] > 0, f["tax"] / f["pretax"], np.nan))
    tax = 0.25 if np.isnan(tax) else float(np.clip(tax, 0.15, 0.30))

    # Trade working capital only. A negative balance is set to zero so that growth never prints cash.
    wc = np.nansum([f["receivables"][-1], f["inventory"][-1], -f["payables"][-1]])
    nwc = max(0.0, wc / rev[-1])

    vals = dict(
        growth_start=g, terminal_growth=cfg["terminal_growth"][ccy], ebit_margin=_median3(f["ebit"] / rev),
        da_pct=_median3(f["da"] / rev), capex_pct=_median3(f["capex"] / rev), nwc_pct=nwc, tax_rate=tax, beta=beta,
    )
    spend, wear = f["capex"] / rev, f["da"] / rev
    if len(spend) >= 3 and spend[-1] > spend[-2] > spend[-3] and spend[-1] > 1.25 * vals["capex_pct"] and "capex_pct" not in ov:
        notes.append(f"Capex is climbing fast, so the DCF starts from last year ({spend[-1]:.1%} of revenue) and not from the three-year median "
                     f"({vals['capex_pct']:.1%}). D&A will follow, which will probably press the EBIT margin. The DCF does not do that for you.")
        vals["capex_pct"], vals["da_pct"] = float(spend[-1]), float(np.nanmax([wear[-1], vals["da_pct"]]))
    # A three-year median describes a company that no longer exists when margins climb fast.
    margins = f["ebit"] / rev
    ttm_margin = c.ttm["ebitda"] / c.ttm["revenue"] - vals["da_pct"]
    climbing = len(margins) >= 3 and margins[-1] > margins[-2] > margins[-3] and margins[-1] - vals["ebit_margin"] > 0.05
    if c.kind == "cyclical" and "ebit_margin" not in ov:
        vals["ebit_margin"] = float(np.nanmean(margins))
        notes.append(f"Cyclical: the DCF uses the average margin of {len(margins)} years ({vals['ebit_margin']:.1%}), last year was {margins[-1]:.1%}. "
                     "Four years may not cover a full cycle.")
    elif c.kind == "unprofitable" and "ebit_margin" not in ov:
        vals["ebit_margin"] = float(ttm_margin) if not np.isnan(ttm_margin) else float(margins[-1])
    elif climbing and "ebit_margin" not in ov and ttm_margin > 0:
        notes.append(f"Margins are climbing fast, so the DCF uses the last twelve months ({ttm_margin:.1%}) and not the "
                     f"three-year median ({vals['ebit_margin']:.1%}). Judge whether that margin lasts.")
        vals["ebit_margin"] = float(ttm_margin)
    vals.update({k: ov[k] for k in vals if k in ov})
    vals["margin_long"] = vals["ebit_margin"]
    if c.kind == "unprofitable" and vals["ebit_margin"] < 0.05:
        vals["margin_long"] = target if target else v.get("target_margin", 0.15)
        notes.append(f"It loses money today ({vals['ebit_margin']:.1%} margin). The DCF assumes {vals['margin_long']:.1%} by the last year, "
                     f"taken from {'profitable peers' if target else 'strategy.toml'}. The whole value rests on that number.")
    vals["margin_long"] = ov.get("margin_long", vals["margin_long"])
    # Nobody expands for ever. Capex far above D&A falls to a level that keeps the assets growing with sales.
    vals["capex_long"] = ov.get("capex_long", min(vals["capex_pct"], v.get("capex_to_da", 1.15) * vals["da_pct"]))
    fast = young or vals["growth_start"] >= v.get("fast_growth", 1.0)
    # Start from the last twelve months where they fit the accounts, so the forecast is not half a year old.
    base = c.ttm["revenue"] if 0.7 < c.ttm["revenue"] / rev[-1] < 2.5 else float(rev[-1])
    missing = [k for k in ("ebit_margin", "da_pct", "capex_pct") if np.isnan(vals[k])]
    if missing:
        raise ValueError(f"Yahoo has no {', '.join(missing)}, add it to overrides/{c.ticker}.toml")

    cap = cost_of_capital(c, cfg, vals["beta"], vals["tax_rate"])
    raw, wacc = cap["raw"], cap["wacc"]
    if c.debt > 0 and not cap["interest"] > 0:
        notes.append("Yahoo gives no interest expense, so the cost of debt assumes an A- rating. Add 'kd' to the override file if you know better.")
    if "wacc" not in ov and wacc > raw:
        notes.append(f"The formula gives a WACC of {raw:.1%}. Your floor of {wacc:.1%} was used instead.")
    return Inputs(revenue=base, rf=rf, erp=erp, kd=cap["kd"], wacc=wacc, wacc_raw=raw,
                  years=v.get("years_fast", v["years"]) if fast else v["years"], cap=cap, **vals), notes


def growth_path(i: Inputs) -> np.ndarray:
    return np.linspace(i.growth_start, i.terminal_growth, i.years)


def capex_path(i: Inputs) -> np.ndarray:
    return np.linspace(i.capex_pct, i.capex_long, i.years)


def margin_path(i: Inputs) -> np.ndarray:
    return np.linspace(i.ebit_margin, i.margin_long, i.years)


def dcf(i: Inputs, c: Company, path=None, wacc=None, tg=None) -> dict:
    """Mid-year DCF. path, wacc and tg can be moved separately for the sensitivity grid."""
    path = growth_path(i) if path is None else path
    w = i.wacc if wacc is None else wacc
    g = i.terminal_growth if tg is None else tg
    if w <= g:
        raise ValueError(f"WACC {w:.1%} is not above terminal growth {g:.1%}")
    rev = i.revenue * np.cumprod(1 + path)
    prev = np.r_[i.revenue, rev[:-1]]
    ebit, da, capex = rev * margin_path(i), rev * i.da_pct, rev * capex_path(i)
    tax, nwc = np.maximum(0, ebit) * i.tax_rate, (rev - prev) * i.nwc_pct
    fcf = ebit - tax + da - capex - nwc
    t = np.arange(1, len(path) + 1) - 0.5
    df = (1 + w) ** -t
    # In perpetuity D&A cannot exceed capex, so the excess moves back into taxable profit.
    da_t = min(i.da_pct, i.capex_long)
    fcf_t = (rev[-1] * (1 + g) * ((i.margin_long + i.da_pct - da_t) * (1 - i.tax_rate) + da_t - i.capex_long)
             - rev[-1] * g * i.nwc_pct)
    tv = fcf_t / (w - g)
    pv_fcf, pv_tv = float((fcf * df).sum()), float(tv * df[-1])
    ev = pv_fcf + pv_tv
    equity = ev - c.claims
    return dict(path=path, revenue=rev, ebit=ebit, tax=tax, da=da, capex=capex, nwc=nwc, fcf=fcf, period=t, df=df,
                fcf_terminal=fcf_t, tv=tv, pv_fcf=pv_fcf, pv_tv=pv_tv, ev=ev, equity=equity,
                per_share=c.to_quote(equity), tv_share=pv_tv / ev if ev > 0 else np.nan, tv_equity=pv_tv / equity if equity > 0 else np.nan,
                exit_multiple=tv * (1 + w) ** 0.5 / (ebit[-1] + da[-1]))


def sensitivity(i: Inputs, c: Company, cfg: dict) -> tuple[list, list, np.ndarray]:
    v, path = cfg["valuation"], growth_path(i)
    ws = [i.wacc + k * v["wacc_step"] for k in range(-2, 3)]
    gs = [i.terminal_growth + k * v["growth_step"] for k in range(-2, 3)]
    grid = np.array([[dcf(i, c, path, w, g)["per_share"] if w > g else np.nan for g in gs] for w in ws])
    return ws, gs, grid


def scenarios(i: Inputs, c: Company, cfg: dict) -> dict:
    out = {"base": dcf(i, c)["per_share"]}
    for name, s in cfg["scenarios"].items():
        j = replace(i, growth_start=i.growth_start + s["growth"], ebit_margin=i.ebit_margin + s["margin"],
                    margin_long=i.margin_long + s["margin"],
                    wacc=i.wacc + s["wacc"], terminal_growth=i.terminal_growth + s["terminal"])
        try:
            out[name] = dcf(j, c)["per_share"]
        except ValueError:
            out[name] = np.nan
    return out


def _solve(fn, lo: float, hi: float) -> float:
    """Bisection. Returns nan when the answer is outside [lo, hi]."""
    a, b = fn(lo), fn(hi)
    if np.isnan(a) or np.isnan(b) or a * b > 0:
        return np.nan
    for _ in range(80):
        mid = (lo + hi) / 2
        if fn(mid) * a > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def implied_growth(i: Inputs, c: Company) -> dict:
    """Which revenue growth does today's price need, holding margins and WACC?"""
    def cagr(j):
        return float(np.prod(1 + growth_path(j)) ** (1 / j.years) - 1)
    g = _solve(lambda x: dcf(replace(i, growth_start=x), c)["per_share"] - c.price, -0.30, 3.0)
    return dict(yours=cagr(i), market=np.nan if np.isnan(g) else cagr(replace(i, growth_start=g)))


def price_needs(i: Inputs, c: Company, cfg: dict) -> list[dict]:
    """What has to come true for today's price, with your inputs and with kinder ones."""
    out = []
    for label, w, m in (("Your WACC and margin", 0, 0), ("Margin 5 points higher", 0, .05), ("WACC 2 points lower", -.02, 0),
                        ("Both", -.02, .05)):
        j = replace(i, wacc=i.wacc + w, margin_long=i.margin_long + m)
        g = implied_growth(j, c)["market"] if j.wacc > j.terminal_growth + 0.005 else np.nan
        out.append(dict(label=label, growth=g, revenue=i.revenue * (1 + g) ** i.years))
    return out


def payout(c: Company, cfg: dict, beta: float) -> dict:
    """Value of what shareholders can be paid. Growth has to be financed, so payout = 1 - growth / ROE.
    Property companies use the dividend itself, because their ROE says little."""
    v, ccy, ov = cfg["valuation"], c.fin_ccy, c.overrides
    if ccy not in cfg["rates"]:
        raise ValueError(f"add {ccy} to [rates] and [terminal_growth] in strategy.toml")
    rf, erp, beta = cfg["rates"][ccy], v["equity_risk_premium"], ov.get("beta", beta)
    ke = max(rf + beta * erp + v.get("extra_premium", 0.0), v.get("cost_of_equity_floor", 0.07))
    tg, n = ov.get("terminal_growth", cfg["terminal_growth"][ccy]), v.get("years_fast", 10)
    past = kinds.past_growth(c.f["revenue"])
    top = 0.04 if c.kind == "property" else 0.08
    g0 = float(ov.get("growth_start", np.clip(0 if np.isnan(past) else past, 0, top)))
    if c.kind == "property":
        base, roe = kinds.dividends(c), None
        if not base > 0:
            raise ValueError("it pays no dividend")
    else:
        base = c.ttm["net_income"]
        if not base > 0:
            raise ValueError("it made no profit over the last twelve months")
        ratio = _median3(np.where(c.book > 0, c.f["net_income"] / c.book, np.nan))
        cap = 0.20 if c.kind == "bank" else 0.30
        roe = float(np.clip(cap if np.isnan(ratio) else ratio, 0.06, cap))
        g0 = min(g0, 0.9 * roe)
    path = np.linspace(g0, tg, n)
    earned = base * np.cumprod(1 + path)
    share = np.ones(n) if roe is None else np.clip(1 - path / roe, 0, 1)
    paid, t = earned * share, np.arange(1, n + 1) - 0.5
    df = (1 + ke) ** -t
    last = 1.0 if roe is None else 1 - tg / roe
    tv = earned[-1] * (1 + tg) * last / (ke - tg)
    equity = float((paid * df).sum() + tv * df[-1])
    return dict(base=base, roe=roe, ke=ke, rf=rf, erp=erp, beta=beta, g0=g0, tg=tg, path=path, earned=earned, share=share, paid=paid,
                floor=v.get("cost_of_equity_floor", 0.07), equity=equity, per_share=c.to_quote(equity), tv_share=float(tv * df[-1] / equity))


def multiples(c: Company) -> dict:
    def ratio(a, b):
        return a / b if b > 0 and a > 0 else np.nan
    book, ffo = c.book[-1], c.ttm["net_income"] + np.nan_to_num(c.f["da"][-1])
    return dict(ticker=c.ticker, name=c.name,
                ev_ebitda=np.nan if c.is_financial else ratio(c.ev, c.ttm["ebitda"]),
                pe=ratio(c.mcap, c.ttm["net_income"]), pb=ratio(c.mcap, book),
                ev_sales=np.nan if c.is_financial else ratio(c.ev, c.ttm["revenue"]),
                pffo=ratio(c.mcap, ffo) if c.kind == "property" else np.nan,
                margin=np.nan if c.is_financial else c.ttm["ebitda"] / c.ttm["revenue"])


def comps(c: Company, peers: list[Company], cfg: dict) -> dict:
    limits = {k: cfg["valuation"].get(f"max_{k}", np.inf) for k in ("ev_ebitda", "pe", "pb", "ev_sales", "pffo")}
    rows = [multiples(p) for p in peers]
    for r in rows:
        r["unused"] = {k for k, top in limits.items() if r[k] > top}
    keys = {"bank": ["pe", "pb"], "property": ["pffo"], "cyclical": ["ev_ebitda"], "unprofitable": ["ev_sales"]}.get(c.kind, ["ev_ebitda", "pe"])
    base = {"ev_ebitda": c.ttm["ebitda"], "pe": c.ttm["net_income"], "pb": c.book[-1], "ev_sales": c.ttm["revenue"],
            "pffo": c.ttm["net_income"] + np.nan_to_num(c.f["da"][-1])}
    if c.kind == "cyclical":  # apply today's multiple to a normal year
        base["ev_ebitda"] = float(np.nanmean(c.f["ebitda"] / c.f["revenue"])) * c.ttm["revenue"]
    med, implied, each = {}, {}, []
    for k in keys + (["ev_sales"] if c.kind == "growth" else []):
        if k == "ev_sales" and implied:  # only when profits give no usable multiple
            continue
        vals = [r[k] for r in rows if not np.isnan(r[k]) and k not in r["unused"]]
        if len(vals) < 2 or not base[k] > 0:  # one peer is an anecdote
            continue
        med[k] = float(np.median(vals))
        equity = med[k] * base[k] - (c.claims if k.startswith("ev_") else 0)
        implied[k] = c.to_quote(equity)
        each += [c.to_quote(v * base[k] - (c.claims if k.startswith("ev_") else 0)) for v in vals]
    return dict(rows=rows, own=multiples(c), base=base, keys=keys, median=med, implied=implied, each=each,
                per_share=float(np.mean(list(implied.values()))) if implied else np.nan)


def blend(values: dict, weights: dict) -> tuple[float, dict]:
    """Weighted value and the weights really used. Methods without a value drop out."""
    use = {k: weights[k] for k, v in values.items() if not np.isnan(v) and weights.get(k, 0) > 0}
    total = sum(use.values())
    if not total:
        return np.nan, {}
    use = {k: w / total for k, w in use.items()}
    return sum(values[k] * w for k, w in use.items()), use


def lbo(i: Inputs, c: Company, cfg: dict, premium=None, leverage=None, exit_multiple=None) -> dict:
    """Take-private at a premium, single debt tranche, 100% cash sweep, interest on opening debt."""
    p = cfg["lbo"]
    premium = p["premium"] if premium is None else premium
    leverage = p["leverage"] if leverage is None else leverage
    e0 = c.ttm["ebitda"]
    if not e0 > 0:
        raise ValueError("EBITDA is not positive")
    now = c.ev / e0
    xm = exit_multiple or p.get("exit_multiple") or now
    ev = c.mcap * (1 + premium) + c.claims
    fees, d0 = ev * p["fees"], leverage * e0
    eq0 = ev + fees - d0
    if eq0 <= 0:
        raise ValueError("the debt is larger than the price, lower the leverage")
    n, rate = p["hold_years"], i.rf + p["spread"]
    def held(a, last):  # same forecast as the DCF, extended if the holding period is longer
        return np.r_[a, np.full(max(0, n - len(a)), last)][:n]
    path, capex = held(growth_path(i), i.terminal_growth), held(capex_path(i), i.capex_long)
    r0 = c.ttm["revenue"]
    rows, debt, prev = [], d0, r0
    for y, g in enumerate(path, 1):
        rev = prev * (1 + g)
        ebitda, da = rev * e0 / r0, rev * i.da_pct
        interest = debt * rate
        tax = max(0.0, ebitda - da - interest) * i.tax_rate
        fcf = ebitda - interest - tax - rev * capex[y - 1] - (rev - prev) * i.nwc_pct
        debt -= fcf  # below zero means cash on balance sheet
        rows.append(dict(year=y, revenue=rev, ebitda=ebitda, interest=interest, tax=tax, fcf=fcf, net_debt=debt,
                         leverage=debt / ebitda, cover=ebitda / interest if interest > 0 else np.inf))
        prev = rev
    en = rows[-1]["ebitda"]
    eq1 = xm * en - debt
    moic = eq1 / eq0
    em = ev / e0
    return dict(premium=premium, entry_multiple=em, exit_multiple=xm, current_multiple=now, ev=ev, fees=fees, debt=d0,
                equity=eq0, equity_pct=eq0 / (ev + fees), rate=rate, rows=rows, exit_equity=eq1, moic=moic,
                irr=moic ** (1 / n) - 1 if moic > 0 else -1.0, years=n,
                bridge=dict(growth=em * (en - e0), multiple=(xm - em) * en, deleveraging=d0 - debt, fees=-fees))


def max_premium(i: Inputs, c: Company, cfg: dict) -> float:
    """Highest premium that still earns the target IRR. nan = not reachable between -50% and +300%."""
    def gap(p):
        try:
            return lbo(i, c, cfg, premium=p)["irr"] - cfg["lbo"]["target_irr"]
        except ValueError:
            return 1.0  # price below debt: equity is free, so IRR is unbounded
    return _solve(gap, -0.5, 3.0)
