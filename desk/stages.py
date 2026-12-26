"""Dividend discount model in one, two or three stages, and the questions Damodaran asks about any DCF."""
from __future__ import annotations

import numpy as np

from . import kinds
from .valuation import Inputs, _median3, capex_path


def ddm_value(profit: float, growth: np.ndarray, payout: np.ndarray, tg: float, stable: float, ke: float) -> dict:
    """End-of-year dividends. An empty forecast is the Gordon model."""
    earned = profit * np.cumprod(1 + np.asarray(growth, float)) if len(growth) else np.array([])
    paid = earned * np.asarray(payout, float)
    df = (1 + ke) ** -np.arange(1, len(earned) + 1)
    last = earned[-1] if len(earned) else profit
    tv = last * (1 + tg) * stable / (ke - tg)
    pv_tv = tv * (df[-1] if len(earned) else 1.0)
    return dict(earned=earned, paid=paid, df=df, tv=tv, pv_tv=float(pv_tv), equity=float((paid * df).sum() + pv_tv))


def ddm(c, cfg: dict, ke: float) -> dict:
    """Pays out what the company really pays (dividends and buybacks), then what stable growth allows. The gap between
    today's growth and long-run growth decides how many stages are needed."""
    ni, tg = c.ttm["net_income"], c.overrides.get("terminal_growth", cfg["terminal_growth"][c.fin_ccy])
    div, back = kinds.dividends(c), float(np.nan_to_num(c.f["buybacks"][-1]))
    if not div > 0:
        raise ValueError("it pays no dividend")
    if not ni > 0:
        raise ValueError("it made no profit")
    if ke <= tg + 0.01:
        raise ValueError("the cost of equity is too close to long-run growth")
    roe = _median3(np.where(c.book > 0, c.f["net_income"] / c.book, np.nan))
    roe = float(np.clip(0.30 if np.isnan(roe) else roe, 0.06, 0.30))
    now = min(1.0, (div + back) / ni)
    past = kinds.past_growth(c.f["revenue"])
    funded = roe * (1 - min(1.0, div / ni))  # growth the kept profit can pay for
    g0 = float(c.overrides.get("growth_start", np.clip(np.nanmean([past, funded]), 0, 0.15)))
    stable_roe = (roe + ke) / 2 if roe > ke else roe  # advantages shrink with time
    stable = float(np.clip(1 - tg / stable_roe, 0.1, 1))
    gap = g0 - tg
    high, fade = (0, 0) if gap < 0.01 else (5, 0) if gap < 0.05 else (5, 5)
    growth = np.r_[np.full(high, g0), np.linspace(g0, tg, fade + 2)[1:-1]]
    share = np.r_[np.full(high, now), np.linspace(now, stable, fade + 2)[1:-1]]
    v = ddm_value(ni, growth, share, tg, stable, ke)
    name = {0: "one stage (Gordon)", 5: "two stages", 10: "three stages"}[high + fade]
    return dict(v, base=ni, growth=growth, share=share, g0=g0, tg=tg, ke=ke, roe=roe, stable_roe=stable_roe, stable=stable, now=now, stages=name,
                high=high, fade=fade, per_share=c.to_quote(v["equity"]), tv_share=v["pv_tv"] / v["equity"],
                dividends_only=c.to_quote(ddm_value(ni, growth, share * div / (div + back), tg, stable, ke)["equity"]))


def reality(c, i: Inputs, d: dict, cfg: dict) -> dict:
    """Does the DCF hang together? Growth needs investment, and high returns attract competitors."""
    rev, tax = d["revenue"], i.tax_rate
    f = c.f
    capital = f["equity"][-1] + np.nan_to_num(f["minority"][-1]) + c.net_debt
    if capital <= 0:
        capital += c.cash
    put_in = d["capex"] - d["da"] + d["nwc"]
    end = capital + put_in.sum()
    nopat = d["ebit"][-1] * (1 - tax)
    g, w, n = i.terminal_growth, i.wacc, len(rev)
    # Long-run return equal to the cost of capital: growth adds nothing, so the terminal value is next year's profit / WACC.
    after = d["pv_fcf"] + nopat * (1 + g) / w * d["df"][-1]
    out = dict(sales_to_capital=(rev[-1] - i.revenue) / put_in.sum() if put_in.sum() > 0 else np.nan,
               sales_to_capital_now=i.revenue / capital if capital > 0 else np.nan,
               roic_now=f["ebit"][-1] * (1 - tax) / capital if capital > 0 else np.nan,
               roic_end=nopat / end if end > 0 else np.nan, wacc=w, years=n,
               no_moat=max(0.0, c.to_quote(after - c.claims)), roic_rd=np.nan, rd_share=np.nan)
    rd = f["rd"]
    if rd[-1] > 0:  # R&D is an investment with a life of five years, not a cost of this year
        k = np.arange(len(rd))[::-1]
        asset = float(np.nansum(rd * np.maximum(0, 1 - k / 5)))
        wear = float(np.nansum(rd[:-1]) / 5)
        out["rd_share"] = rd[-1] / f["revenue"][-1]
        if capital + asset > 0:
            out["roic_rd"] = (f["ebit"][-1] * (1 - tax) + rd[-1] - wear) / (capital + asset)
    # Chance of default over ten years that the credit spread implies, with 40% recovered.
    spread = i.cap["spread"]
    out["failure"] = 1 - float(np.exp(-spread / 0.6 * 10))
    out["after_failure"] = max(0.0, d["per_share"]) * (1 - out["failure"])
    return out
