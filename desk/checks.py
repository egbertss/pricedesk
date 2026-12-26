"""Checks on the data and on the model. True = fine, False = look at it, None = cannot be tested."""
from __future__ import annotations

import numpy as np


def run(a: dict, cfg: dict) -> list[tuple[str, str, bool | None]]:
    c, f, out = a["c"], a["c"].f, []

    def add(label, value, text, ok):
        bad = value is None or np.isnan(value)
        out.append((label, "no data" if bad else text, None if bad else bool(ok)))

    listed = float(c.info.get("impliedSharesOutstanding") or c.info.get("sharesOutstanding") or np.nan)
    r = c.shares / listed
    add("Share count agrees with market cap", r, f"{r:.2f}x of the listed count", 0.95 < r < 1.05)
    left = f["assets"][-1] - f["liabilities"][-1] - f["equity"][-1] - np.nan_to_num(f["minority"][-1])
    gap = left / f["assets"][-1]
    add("Balance sheet balances", gap, f"{gap:.1%} of assets unexplained", abs(gap) < 0.02)
    r = c.ttm["revenue"] / f["revenue"][-1] - 1
    add("Last twelve months fit the annual accounts", r, f"revenue {r:+.0%}", -0.15 < r < 0.40)
    p = c.prices["Close"].iloc[-1]
    add("Quote agrees with the price history", p, f"{c.price:,.2f} against {p:,.2f}", 0.9 < c.price / p < 1.1)

    d, i = a["dcf"], a["inputs"]
    if d:
        w, past = i.cap, f["ebit"] / f["revenue"]
        add("Capital weights add up to 100%", w["we"], f"{w['we'] + w['wd'] + w['wp']:.1%}", abs(w["we"] + w["wd"] + w["wp"] - 1) < 1e-9)
        add("WACC is well above long-run growth", i.wacc, f"{i.wacc - i.terminal_growth:.1%} apart", i.wacc - i.terminal_growth >= 0.03)
        add("Long-run growth is not above the risk-free rate", i.rf, f"{i.terminal_growth:.1%} against {i.rf:.1%}", i.terminal_growth <= i.rf)
        if c.debt > 0 and w["interest"] > 0:
            gap = w["kd"] - w["kd_paid"]
            add("Cost of debt is close to the interest paid", gap, f"{w['kd']:.1%} against {w['kd_paid']:.1%}", abs(gap) < 0.03)
        if a.get("peer_beta"):
            b = a["peer_beta"]["relevered"]
            add("Beta is close to the peers' beta", b, f"{w['beta']:.2f} against {b:.2f}", abs(w["beta"] - b) < 0.35)
        add("Terminal value is under 80% of the DCF", d["tv_share"], f"{d['tv_share']:.0%}", 0 < d["tv_share"] < 0.8)
        add("Long-run margin is not above the best year", i.margin_long, f"{i.margin_long:.1%} against {np.nanmax(past):.1%}",
            i.margin_long <= np.nanmax(past) + 0.005)
        add("Capex covers wear in the long run", i.capex_long, f"{i.capex_long / i.da_pct:.2f}x D&A", i.capex_long >= 0.95 * i.da_pct)
        m = a["comps"]["median"].get("ev_ebitda")
        if m:
            add("Exit multiple is close to the peers", m, f"{d['exit_multiple']:.1f}x against {m:.1f}x", 0.5 < d["exit_multiple"] / m < 1.5)
    values = [a["methods"][k] for k in a["used"]]
    if len(values) > 1:
        r = max(values) / min(values) if min(values) > 0 else np.inf
        add("Methods agree", r, "one gives zero" if r == np.inf else f"{r:.1f}x apart", r <= cfg["rules"].get("max_method_gap", 2.0))
    return out
