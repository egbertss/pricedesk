"""How the share looks through the eyes of different investors.

Each style is a checklist built from what these investors have written or said in public. The cut-offs are
simplified so that free data can answer them. A pass means "fits the style", not "this person would buy it".
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from desk import score
from desk.data import Company, _last, _num

from . import signals

nan = float("nan")


def _p(x, sign=False):
    return "n/a" if x is None or np.isnan(x) else f"{x:{'+' if sign else ''}.1%}"


def _x(x, unit="x"):
    return "n/a" if x is None or np.isnan(x) else f"{x:,.1f}{unit}"


def _ok(x, test) -> bool | None:
    return None if x is None or np.isnan(x) else bool(test(x))


def _growth(a) -> float:
    a = a[~np.isnan(a)]
    while len(a) > 2 and a[0] <= 0:  # start at the first profitable year
        a = a[1:]
    return float((a[-1] / a[0]) ** (1 / (len(a) - 1)) - 1) if len(a) > 1 and a[0] > 0 and a[-1] > 0 else nan


def _change(a) -> float:
    return float(a[-1] / a[-2] - 1) if len(a) > 1 and a[-2] > 0 else nan


def quarter_growth(reports: list[dict]) -> float:
    """Last reported EPS against the same quarter a year earlier."""
    done = sorted((x for x in reports if x.get("actual") is not None and x["date"] <= date.today().isoformat()), key=lambda x: x["date"])
    if not done:
        return nan
    last = done[-1]
    for x in done[:-1]:
        if 330 <= (date.fromisoformat(last["date"]) - date.fromisoformat(x["date"])).days <= 400:
            return last["actual"] / x["actual"] - 1 if x["actual"] > 0 else nan
    return nan


def numbers(c: Company, d: pd.DataFrame, reports: list[dict]) -> dict:
    """Everything the checklists need, in one place. Yearly figures run from old to new."""
    f, m = c.f, c.mcap
    ni, equity, rev, ebit = f["net_income"], c.book, f["revenue"], f["ebit"]
    kept = np.fmin(f["capex"], f["da"])  # capex needed to stand still, taken as no more than depreciation
    owner = ni + f["da"] - kept
    with np.errstate(all="ignore"):
        roe = np.where(equity > 0, ni / equity, nan)
        margin = ni / rev
        capital = _last(equity) + c.debt - c.cash - np.nan_to_num(_last(f["intangibles"]))
    profit = _num(c.ttm["net_income"])
    past = d["Close"].iloc[-1] / d["Close"].iloc[-min(len(d), 252 * (len(ni) - 1) + 1)] if len(ni) > 1 else nan
    retained = float(np.nansum((ni - np.nan_to_num(f["dividends"]) - np.nan_to_num(f["buybacks"]))[1:]))
    loss = profit <= 0
    return dict(
        loss=loss, dilution=_growth(f["issued"]), mcap=m,
        roe=roe, roe_mean=float(np.nanmean(roe)) if not np.isnan(roe).all() else nan, margin=margin, margin_mean=float(np.nanmean(margin)),
        owner=owner, owner_yield=_last(owner) / m, net_debt_years=c.net_debt / profit if profit > 0 else nan, profit_every_year=bool((ni[~np.isnan(ni)] > 0).all()) if len(ni) else None,
        pe=m / profit if profit > 0 else nan, pb=m / _last(equity) if _last(equity) > 0 else nan,
        current=_last(f["current_assets"]) / _last(f["current_liabilities"]) if _last(f["current_liabilities"]) > 0 else nan,
        debt_equity=c.debt / _last(equity) if _last(equity) > 0 else nan, dividend=np.nan_to_num(_last(f["dividends"])) / m,
        profit_growth=_growth(ni), sales_growth=_growth(rev), last_profit_growth=_change(ni), ebit_yield=_last(ebit) / c.ev if c.ev > 0 else nan,
        roc=_last(ebit) / capital if capital > 0 else np.inf if _last(ebit) > 0 else nan, gross_assets=_last(f["gross_profit"]) / _last(f["assets"]),
        retained=(m - m / past) / retained if retained > 0 and past == past and past > 0 else nan,
        accruals=(_last(ni) - _last(f["cfo"])) / _last(f["assets"]), fcf=_last(f["cfo"] - f["capex"]),
        receivables=_change(f["receivables"]) - _change(rev), inventory=_change(f["inventory"]) - _change(rev), debt_growth=_change(f["debt"]),
        quarter=quarter_growth(reports), short=_num(c.info.get("shortPercentOfFloat")))


def risk_split(d: pd.DataFrame, bench: pd.Series | None) -> dict | None:
    """Splits the share's year into the part the market explains and the part that is its own."""
    if bench is None:
        return None
    r = np.log(pd.concat([d["Adj Close"], bench], axis=1, join="inner").dropna()).diff().dropna().iloc[-252:]
    if len(r) < 200:
        return None
    y, x = r.iloc[:, 0], r.iloc[:, 1]
    beta = float(np.cov(y, x)[0, 1] / x.var())
    own = y - beta * x
    return dict(beta=beta, own_share=float(own.var() / y.var()), own_year=float(np.expm1(own.sum())), own_quarter=float(np.expm1(own.iloc[-63:].sum())), own_vol=float(own.std() * np.sqrt(252)))


def price_styles(d: pd.DataFrame, bench: pd.Series | None, market_up: bool | None, n: dict | None, rank: float = nan) -> list[dict]:
    c, s = d["Close"], signals.snapshot(d, bench)
    p = s["price"]
    m50, m150, m200 = (c.rolling(k).mean() for k in (50, 150, 200))
    a, b, z = float(m50.iloc[-1]), float(m150.iloc[-1]), float(m200.iloc[-1])
    ahead = s.get("ahead", nan)
    leader = ("Relative strength rank 70 or more on your list", _x(rank, ""), _ok(rank, lambda x: x >= 70)) if rank == rank else ("Ahead of the market over six months", _p(ahead, True), _ok(ahead, lambda x: x > 0))
    out = [dict(name="Mark Minervini", kind="Aggressive growth trader", idea="Only buy leaders that are already in a strong uptrend.", checks=[
        ("Price above the 150 and 200-day averages", f"{p / b - 1:+.1%} and {p / z - 1:+.1%}", p > b and p > z), ("150-day above the 200-day", f"{b / z - 1:+.1%}", b > z),
        ("200-day rising for a month", _p(float(z / m200.iloc[-22] - 1), True), z > m200.iloc[-22]), ("50-day above both", f"{a / max(b, z) - 1:+.1%}", a > b and a > z),
        ("Price above the 50-day", f"{p / a - 1:+.1%}", p > a), ("At least 30% above the year's low", _p(s["from_low"], True), s["from_low"] >= 0.30),
        ("Within 25% of the year's high", _p(s["from_high"], True), s["from_high"] >= -0.25), leader])]
    grow, year = (n["quarter"], n["last_profit_growth"]) if n else (nan, nan)
    out.append(dict(name="William O'Neil", kind="Aggressive growth (CAN SLIM)", idea="Fast profit growth and a price near its high, bought when the whole market is rising.", checks=[
        ("Last quarter's EPS up 25% or more", _p(grow, True), _ok(grow, lambda x: x >= .25)), ("Last year's profit up 25% or more", _p(year, True), _ok(year, lambda x: x >= .25)),
        ("Within 15% of the year's high", _p(s["from_high"], True), s["from_high"] >= -0.15), ("Ahead of the market over six months", _p(ahead, True), _ok(ahead, lambda x: x > 0)),
        ("More volume on rising days than on falling days", _x(s["buying"]), _ok(s["buying"], lambda x: x > 1)), ("Market in an uptrend", {True: "yes", False: "no", None: "n/a"}[market_up], market_up)]))
    from .rules import turtle
    held = turtle(d)
    high55 = float(d["High"].iloc[-56:-1].max())
    out.append(dict(name="Turtle traders", kind="Trend follower", idea="Buy a new 55-day high, sell a 20-day low, and never argue with the price.", checks=[
        ("Their rule holds the share today", "yes" if held.iloc[-1] else "no", bool(held.iloc[-1])), ("Within 3% of the 55-day high", f"{p / high55 - 1:+.1%}", p / high55 > 0.97),
        ("Trend strength (ADX) over 25", f"{s['adx']:.0f}", s["adx"] > 25)]))
    return out


def business_styles(c: Company, n: dict, bond: float) -> list[dict]:
    fin = c.kind in ("bank", "property")
    skip = nan if fin else 1.0  # debt, stock and capex say little about a bank or a property company
    every = n["profit_every_year"]
    # growth above 50% does not last, so no more than that counts
    peg = n["pe"] / (100 * min(n["profit_growth"], .5)) if n["profit_growth"] > 0 else nan
    years = len(c.years)
    yes = {True: "yes", False: "no", None: "n/a"}
    owner = n["owner_yield"] * skip
    loss = n["loss"]  # no profit is a clear no for these investors, not a missing figure

    def need(value, test):
        return False if loss else _ok(value, test)

    def show(text):
        return "no profit" if loss else text
    out = [dict(name="Warren Buffett", kind="Quality at a fair price", idea="A business that earns a lot on its capital, needs little debt and is not overpriced.", checks=[
        (f"Return on equity 15% or more, {years}-year average", _p(n["roe_mean"]), _ok(n["roe_mean"], lambda x: x >= .15)), (f"Profitable in all {years} years", yes[every], every),
        ("Net margin 10% or more", _p(n["margin_mean"]), _ok(n["margin_mean"], lambda x: x >= .10)),
        ("Net debt under four years of profit", show(_x(n["net_debt_years"] * skip, " years")), need(n["net_debt_years"] * skip, lambda x: x < 4)),
        ("Every 1.00 of profit kept added 1.00 of market value", _x(n["retained"], ""), _ok(n["retained"], lambda x: x >= 1)),
        (f"Owner earnings yield above the bond ({bond:.1%})", _p(owner), _ok(owner, lambda x: x > bond))]),
        dict(name="Benjamin Graham", kind="Deep value", idea="Pay little for solid assets and proven profits.", checks=[
            ("P/E 15 or less", show(_x(n["pe"])), need(n["pe"], lambda x: x <= 15)), ("P/E times P/B 22.5 or less", show(_x(n["pe"] * n["pb"], "")), need(n["pe"] * n["pb"], lambda x: x <= 22.5)),
            ("Current assets twice current liabilities", _x(n["current"] * skip), _ok(n["current"] * skip, lambda x: x >= 2)), (f"Profitable in all {years} years", yes[every], every),
            ("Pays a dividend", _p(n["dividend"]), n["dividend"] > 0)]),
        dict(name="Peter Lynch", kind="Growth at a fair price", idea="Growth is fine as long as you do not overpay for it.", checks=[
            ("P/E divided by growth 1 or less", show(_x(peg, "")), need(peg, lambda x: x <= 1)), ("Profit grows 10% to 50% a year", show(_p(n["profit_growth"], True)), need(n["profit_growth"], lambda x: .10 <= x <= .50)),
            ("Debt under half of equity", _x(n["debt_equity"] * skip), _ok(n["debt_equity"] * skip, lambda x: x < .5)),
            ("Inventory not growing faster than sales", _p(n["inventory"] * skip, True), _ok(n["inventory"] * skip, lambda x: x <= 0.02))]),
        dict(name="Joel Greenblatt", kind="Magic formula", idea="Good companies (high return on capital) at low prices (high earnings yield).", checks=[
            ("EBIT / enterprise value 8% or more", show(_p(n["ebit_yield"] * skip)), need(n["ebit_yield"] * skip, lambda x: x >= .08)),
            ("Return on tangible capital 25% or more", "very high, needs almost no capital" if np.isinf(n["roc"] * skip) else show(_p(n["roc"] * skip)), need(n["roc"] * skip, lambda x: x >= .25))]),
        dict(name="Short seller", kind="Looking for trouble", idea="Profit without cash, bills that customers do not pay, and rising debt. Here a pass is good news.", checks=[
            ("Cash flow covers reported profit", _p(n["accruals"] * skip), _ok(n["accruals"] * skip, lambda x: x <= 0.02)), ("Positive free cash flow", f"{n['fcf'] / 1e6:,.0f}m" if n["fcf"] * skip == n["fcf"] else "n/a", _ok(n["fcf"] * skip, lambda x: x > 0)),
            ("Receivables not growing over 10 points faster than sales", _p(n["receivables"] * skip, True), _ok(n["receivables"] * skip, lambda x: x <= .10)),
            ("Under 5% new shares a year", _p(n["dilution"], True), _ok(n["dilution"], lambda x: x < .05)), ("Debt not up by more than 25%", _p(n["debt_growth"] * skip, True), _ok(n["debt_growth"] * skip, lambda x: x <= .25)),
            ("Under 10% of the float sold short", _p(n["short"]), _ok(n["short"], lambda x: x < .10))])]
    for x in out[:4]:
        x["out"] = bool(loss)
    return out


def fund_styles(s: dict, split: dict | None, n: dict | None, bond: float, traded: float) -> list[dict]:
    out = []
    if split:
        out.append(dict(name="Citadel and other multi-manager funds", kind="Market neutral", idea="Take the market out, earn only on what is special to the share, and keep the risk small. Citadel requires beta-neutral equity books.",
                        extra=f"To take the market out, sell {split['beta']:.2f} of an index fund for every 1.00 of the share. What remains moved {_p(split['own_year'], True)} in a year at {split['own_vol']:.0%} volatility.", checks=[
            ("At least half of the risk is the share's own", _p(split["own_share"]), split["own_share"] >= .5), ("Up over a year without the market's part", _p(split["own_year"], True), split["own_year"] > 0),
            ("Up over three months without the market's part", _p(split["own_quarter"], True), split["own_quarter"] > 0), ("Over 50m traded a day", f"{traded / 1e6:,.0f}m", traded > 50e6)]))
    e = 1 / n["pe"] if n and n["pe"] > 0 else nan
    out.append(dict(name="Factor funds (AQR style)", kind="Quant", idea="Cheap, profitable, rising and calm shares, held in large numbers. On one share it is only a profile.", checks=[
        ("Value: earnings yield above the bond", _p(e), _ok(e, lambda x: x > bond)), ("Quality: gross profit over a third of assets", _p(n["gross_assets"] if n else nan), _ok(n["gross_assets"] if n else nan, lambda x: x >= .33)),
        ("Momentum: up over 12 months, last month left out", _p(s["momentum"], True), _ok(s["momentum"], lambda x: x > 0)), ("Low risk: volatility under 25%", _p(s["vol_year"]), s["vol_year"] < .25)]))
    return out


def tally(style: dict) -> dict:
    known = [ok for _, _, ok in style["checks"] if ok is not None]
    if style.get("out"):  # the one thing this investor would never accept
        return dict(style, passed=sum(known), known=len(known), total=len(style["checks"]), fit="Does not fit")
    return dict(style, passed=sum(known), known=len(known), total=len(style["checks"]),
                fit="Too little data" if len(known) * 2 <= len(style["checks"]) else "Fits" if sum(known) >= 0.8 * len(known) else "Partly" if sum(known) >= 0.5 * len(known) else "Does not fit")


def everything(d: pd.DataFrame, bench, market_up, c: Company | None, reports, bond: float, traded: float, rank: float = nan) -> list[dict]:
    n = numbers(c, d, reports) if c else None
    s = signals.snapshot(d, bench)
    s["momentum"] = float(d["Adj Close"].iloc[-22] / d["Adj Close"].iloc[-253] - 1) if len(d) > 253 else nan
    out = (business_styles(c, n, bond) if c else []) + price_styles(d, bench, market_up, n, rank) + fund_styles(s, risk_split(d, bench), n, bond, traded)
    return [tally(x) for x in out]


WARNING = {"Cash flow covers reported profit": "profit is not backed by cash", "Positive free cash flow": "it burns cash", "Receivables not growing over 10 points faster than sales": "customers pay more slowly",
           "Under 5% new shares a year": "it keeps issuing new shares", "Debt not up by more than 25%": "debt rose fast", "Under 10% of the float sold short": "many investors bet against it"}


def flags(c: Company | None, n: dict | None, snap: dict, to_usd: float, insider: dict | None, below: int = 0) -> list[str]:
    """Reasons to be careful before anything else is worth reading."""
    out = []
    if snap["price"] * to_usd < 1:
        out.append(f"It closed under one dollar {below} trading days in a row. " + ("" if insider and any(o["code"] == "3.01" for o in insider["alarms"]) else "Nasdaq sends a delisting warning after 30, so expect one. " if below >= 30 else "Nasdaq sends a delisting warning after 30. ")
                   + "Companies often answer with a reverse split.")
    if snap["atr"] / snap["price"] > .07:
        out.append(f"It travels about {snap['atr'] / snap['price']:.0%} on a normal day. A stop can fill far below its level.")
    if snap["traded"] * to_usd < 1e6:
        out.append("Under 1m dollars trades a day, so getting out can be hard.")
    if n and n["loss"] and n["fcf"] < 0 and c.cash > 0:
        years = c.cash / -n["fcf"]
        if years < 3:
            out.append(f"It loses money and burns cash. At last year's pace the cash lasts {years:.1f} years.")
    if insider:
        first = {}
        for o in insider["alarms"]:
            first.setdefault(o["code"], o)
        lines = []
        for code, o in first.items():
            if code == "4.02":
                lines.append(f"The company said on {o['date']} that its older accounts can no longer be trusted. The accounts Yahoo shows may be those, so doubt every figure about profit, debt and cash on this page.")
            else:
                lines.append(f"{o['what']} ({o['form']} of {o['date']}).")
        out = lines + out
        if insider["offers"] >= 2 and n and (n["loss"] or n["dilution"] >= .05):  # for large companies these are mostly bonds
            out.append(f"It filed {insider['offers']} offerings of new securities in a year. If those are shares, your part gets smaller.")
    return out
