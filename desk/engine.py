"""Runs every module on one company, a watchlist or a portfolio."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from . import capital, checks as model_checks, moves, ranges, ratios, simulate, smile, stages, earnings as earn, kinds, market, options as opt, score, valuation as val
from .data import MINOR_UNITS, Company, DataError, fx, fx_series, load


def positioning(provider, c: Company, cfg: dict, history: Path | None, until=None) -> dict:
    """Options and short interest, from the share itself or its US listing."""
    settings = cfg.get("options", {})
    src = settings.get("us_listing", {}).get(c.ticker, c.ticker)
    out = dict(source=src, options=None, moves=None, short=None, why=None, currency=None)
    try:
        raw = provider.raw(src) if src != c.ticker else dict(info=c.info, prices=c.prices)
        out["short"] = opt.short_interest(raw["info"])
        chain = provider.options(src, settings.get("expiries", 6), until)
        close = raw["prices"]["Close"].dropna()
        spot = float(raw["info"].get("currentPrice") or raw["info"].get("regularMarketPrice") or close.iloc[-1])
        ccy = raw["info"].get("currency")
        out["currency"] = MINOR_UNITS.get(ccy, (ccy, 1))[0]
        rate = cfg["rates"].get(out["currency"], 0.03)
        realised = float(np.log(close).diff().iloc[-30:].std() * np.sqrt(252))
        out["options"] = opt.analyse(chain, spot, rate, realised)
        if history is not None:
            out["moves"] = opt.track(out["options"], src, history)
    except (DataError, ValueError) as e:
        out["why"] = str(e)
    return out


def rivals(c: Company, peers: list[Company], tax: float) -> list[dict]:
    """The company against its competitors: business and share price."""
    rows = []
    for p in [c] + peers:
        m = score.fundamentals(p, tax)
        s = market.adjusted(p.prices)
        rows.append(dict(name=p.name, growth=m["revenue_cagr"], margin=m["ebit_margin"], margin_change=m["margin_change"],
                         roic=m["roic"], debt=m["net_debt_ebitda"], capex=p.f["capex"][-1] / p.f["revenue"][-1],
                         **{k: float(s.iloc[-1] / s.iloc[-1 - n] - 1) if len(s) > n else np.nan
                            for k, n in (("m1", 21), ("m3", 63), ("m12", 252))}))
    return rows


def assumption_table(c: Company, i, cfg: dict, field: list[dict]) -> list[tuple]:
    """(label, used, own past, competitors, who set it). The last column answers who is responsible."""
    f, rev = c.f, c.f["revenue"]

    def span(a):
        a = a[~np.isnan(a)]
        return f"{a.min():.1%} to {a.max():.1%}" if len(a) else "n/a"

    def med(k):
        v = [r[k] for r in field[1:] if not np.isnan(r[k])]
        return f"{np.median(v):.1%}" if v else "n/a"

    def who(key, default):
        return "You" if key in c.overrides else default
    an = c.info.get("consensusGrowth")
    an = "" if an is None or np.isnan(an) else f", analysts {an:.1%}"
    source = "Analysts, or past if missing" if cfg["valuation"].get("growth_from") == "consensus" or c.kind in ("growth", "unprofitable") else "Formula: past growth"
    return [
        ("Growth, year 1", f"{i.growth_start:.1%}", span(rev[1:] / rev[:-1] - 1) + an, med("growth"), who("growth_start", source)),
        ("Terminal growth", f"{i.terminal_growth:.1%}", "", "", who("terminal_growth", "strategy.toml")),
        ("EBIT margin", f"{i.ebit_margin:.1%}", span(f["ebit"] / rev), med("margin"), who("ebit_margin", "Formula: average of the cycle" if c.kind == "cyclical" else "Formula: last 12 months" if i.ebit_margin != val._median3(f["ebit"] / rev) else "Formula: 3-year median")),
        ("EBIT margin, long run", f"{i.margin_long:.1%}", "", "", who("margin_long", "Same as above" if i.margin_long == i.ebit_margin else "Formula: mature level")),
        ("Capex / revenue", f"{i.capex_pct:.1%}", span(f["capex"] / rev), med("capex"), who("capex_pct", "Formula: last year, climbing" if i.capex_pct != val._median3(f["capex"] / rev) else "Formula: 3-year median")),
        ("Capex, long run", f"{i.capex_long:.1%}", "", "", who("capex_long", "Formula: tied to D&A")),
        ("Tax rate", f"{i.tax_rate:.1%}", span(f["tax"] / f["pretax"]), "", who("tax_rate", "Formula: median, kept in 15-30%")),
        ("Beta", f"{i.beta:.2f}", "", "", who("beta", "Formula: 2 years of prices")),
        ("WACC", f"{i.wacc:.1%}", "", "", who("wacc", "Formula, rates from strategy.toml")),
    ]


def pick_peers(provider, c: Company, count: int = 5) -> list[str]:
    """Industry neighbours by size, when nobody chose peers."""
    seen, listed = set(), []
    for t, name in provider.industry(c.info.get("industryKey")):
        if name not in seen:  # one share class per company
            seen.add(name)
            listed.append((t, name))
    at = next((k for k, (t, name) in enumerate(listed) if t == c.ticker or name == c.name), None)
    others = [t for k, (t, _) in enumerate(listed) if k != at]
    start = 0 if at is None else max(0, min(at - count // 2, len(others) - count))
    return others[start:start + count]


def football(c: Company, scen: dict | None, sim: dict | None, comps: dict, band: dict | None, quant: dict | None = None) -> list[tuple]:
    """(label, low, high) for the chart that puts all views next to each other."""
    rows = []
    if scen and not any(np.isnan(v) for v in scen.values()):
        rows.append(("DCF, bear to bull", max(0, scen["bear"]), max(0, scen["bull"])))
    names = {"dcf": "DCF, simulated", "payout": "Payout model, simulated", "peers": "Peers, simulated", "blend": "All methods, simulated"}
    if sim:
        rows += [(names[k], v[0], v[-1]) for k, v in sim["table"].items()]
    lo, hi = c.info.get("targetLowPrice"), c.info.get("targetHighPrice")
    if lo and hi and c.quote_major == c.quote_ccy:
        rows.append(("Analysts' price targets", float(lo), float(hi)))
    year = c.prices["Close"].dropna().iloc[-252:]
    rows.append(("Traded in the last year", float(year.min()), float(year.max())))
    if band:
        rows.append(("Likely trading range, 3 months", band["bands"][63][1], band["bands"][63][5]))
    if quant and quant["density"]:
        d = quant["density"]
        rows.append((f"Option prices, {d['days']} days", d["levels"][10], d["levels"][90]))
    return rows


def gaps(c: Company, comps: dict, pos: dict | None, report: dict | None) -> list[str]:
    """What the free data did not deliver."""
    f = c.f
    out = [k for k in ("ebit", "da", "capex", "cfo", "equity") if np.isnan(f[k][-1])] if not c.is_financial else []
    out += ["fewer than 4 years of accounts"] if len(c.years) < 4 else []
    out += ["peer multiples"] if not comps["implied"] else []
    analysts = c.info.get("consensusGrowth")
    out += ["analyst growth"] if analysts is None or np.isnan(analysts) else []
    out += ["short interest"] if not (pos or {}).get("short") and opt.short_interest(c.info) is None else []
    if pos is not None:
        out += ["options"] if not pos["options"] else []
        out += ["earnings dates"] if not report["past"] else []
    return out


def analyse(provider, ticker: str, cfg: dict, peers: list[str] | None = None, override_folder=None,
            history: Path | None = None, with_options: bool = True) -> dict:
    c = load(provider, ticker, override_folder)
    notes = list(c.warnings)
    base = cfg["investor"]["base_currency"]

    bench_name, bench = market.benchmark(provider, cfg, c.quote_major)
    beta, beta_note = market.beta(market.adjusted(c.prices), bench, cfg["valuation"]["beta_range"])
    if "beta" in c.overrides:
        beta, beta_note = c.overrides["beta"], "your override"

    names, auto = peers if peers is not None else cfg.get("peers", {}).get(ticker), False
    if names is None:
        names, auto = pick_peers(provider, c), True
    loaded = []
    for p in names:
        try:
            loaded.append(load(provider, p, override_folder))
        except DataError as e:
            notes.append(f"Peer dropped. {e}.")
    if auto and loaded:
        notes.append("Peers were picked automatically from Yahoo's industry list. Replace them with --peers if they do not fit.")

    inputs = dcf = grid = scen = implied = lbo = premium = needs = pay = None
    wacc, tax = np.nan, 0.25
    weights = cfg["methods"][c.kind]
    if weights.get("payout"):
        try:
            pay = val.payout(c, cfg, beta)
        except ValueError as e:
            notes.append(f"No payout model: {e}.")
    ddm = None
    if kinds.dividends(c) > 0:
        try:
            ke_now = pay["ke"] if pay else max(cfg["rates"][c.fin_ccy] + beta * cfg["valuation"]["equity_risk_premium"] + cfg["valuation"].get("extra_premium", 0.0),
                                               cfg["valuation"].get("cost_of_equity_floor", 0.07))
            ddm = stages.ddm(c, cfg, ke_now)
        except (ValueError, KeyError) as e:
            if weights.get("ddm"):
                notes.append(f"No dividend discount model: {e}.")
    if not c.is_financial:
        try:
            good = [x for x in (p.f["ebit"][-1] / p.f["revenue"][-1] for p in loaded if not p.is_financial) if x > 0.03]
            target = float(np.clip(np.median(good), 0.08, 0.25)) if len(good) > 1 else None
            inputs, more = val.build_inputs(c, cfg, beta, target)
            notes += more
            wacc, tax = inputs.wacc, inputs.tax_rate
            if inputs.margin_long <= 0:
                notes.append("No DCF: the long-run margin is not above zero.")
            else:
                dcf = val.dcf(inputs, c)
                grid, scen = val.sensitivity(inputs, c, cfg), val.scenarios(inputs, c, cfg)
                implied, needs = val.implied_growth(inputs, c), val.price_needs(inputs, c, cfg)
                if inputs.capex_pct - inputs.capex_long > 0.01:
                    held = val.dcf(val.replace(inputs, capex_long=inputs.capex_pct), c)["per_share"]
                    notes.append(f"Capex is {inputs.capex_pct:.1%} of revenue, {inputs.capex_pct / inputs.da_pct:.1f}x D&A. The DCF lets it "
                                 f"fall to {inputs.capex_long:.1%} by year {inputs.years} and gives {dcf['per_share']:,.0f}. If it never "
                                 f"falls the value is {held:,.0f}. This is the first thing to judge.")
                if dcf["equity"] <= 0:
                    notes.append(f"The DCF comes out below zero ({dcf['per_share']:,.2f}) and counts as zero. Debt and the cash it still burns are "
                                 "larger than the value, so it probably needs new money and new shares.")
                if dcf["tv_share"] > 0.80:
                    notes.append(f"Terminal value is {dcf['tv_share']:.0%} of the DCF. Trust the grid more than the point estimate.")
        except ValueError as e:
            notes.append(f"No DCF: {e}.")
        if inputs is not None:
            try:
                size, limit = c.ev * fx(provider, c.fin_ccy, base), cfg["lbo"].get("max_ev", np.inf)
                if size > limit:
                    notes.append(f"No LBO: at {size/1e9:,.0f}bn {base} the company is too big for a buyout (your limit is {limit/1e9:,.0f}bn).")
                else:
                    lbo, premium = val.lbo(inputs, c, cfg), val.max_premium(inputs, c, cfg)
                if lbo and lbo["equity_pct"] < 0.30:
                    notes.append(f"The LBO has only {lbo['equity_pct']:.0%} equity. Lenders would not accept that, lower the leverage.")
            except ValueError as e:
                notes.append(f"No LBO: {e}.")

    comps = val.comps(c, loaded, cfg)
    dropped = [r["name"] for r in comps["rows"] if r["unused"] & set(comps["keys"])]
    if dropped:
        notes.append(f"Multiples left out because profit is close to zero or the price is extreme: {', '.join(dropped)}.")
    if not comps["implied"]:
        notes.append("No peer valuation: it needs at least two usable peers. Set them under [peers] or with --peers.")

    field = rivals(c, loaded, tax)
    table = assumption_table(c, inputs, cfg, field) if dcf else []
    judged = {"growth_start", "ebit_margin", "margin_long"} & set(c.overrides)
    if dcf and not judged:
        notes.append(f"Nobody has judged this DCF yet. Growth and margin come from formulas. Set your own in the blue cells of the Excel file.")
    rival = [r["margin"] for r in field[1:] if not np.isnan(r["margin"])]
    if dcf and len(rival) > 1 and inputs.margin_long > max(rival):
        notes.append(f"The DCF keeps a {inputs.margin_long:.1%} margin for ever, above every competitor (best {max(rival):.1%}). "
                     "What stops them catching up?")
    betas = []
    for p in loaded:
        _, b = market.benchmark(provider, cfg, p.quote_major)
        betas.append((p, market.beta(market.adjusted(p.prices), b, cfg["valuation"]["beta_range"])[0]))
    peer_beta = capital.peer_betas(c, betas, inputs.cap["tax"]) if inputs else None
    pos = report = None
    if with_options:
        report = earn.history(provider.earnings(c.ticker), c.prices)
        pos = positioning(provider, c, cfg, history, report["next"])
        if report["next"] and report["days"] <= cfg.get("earnings", {}).get("warn_days", 21):
            notes.append(f"Reports results in {report['days']} days. Decide what you do with the position before then.")
        report["cost"] = (earn.event_cost(pos["options"]["chain"], pos["options"]["spot"], report["next"])
                          if report["next"] and pos["options"] else None)

    methods = {"dcf": max(0.0, dcf["per_share"]) if dcf else np.nan, "payout": pay["per_share"] if pay else np.nan, "ddm": ddm["per_share"] if ddm else np.nan, "peers": comps["per_share"] if np.isnan(comps["per_share"]) else max(0.0, comps["per_share"])}
    fair, used = val.blend(methods, weights)
    values = [methods[k] for k in used]
    if len(values) > 1 and min(values) > 0 and max(values) / min(values) > 1.5:
        notes.append(f"The methods are {max(values) / min(values):.1f}x apart. Explain why before you use the blended value.")
    if len(values) == 1:
        notes.append("Only one method gave a value, so nothing confirms it.")
    if any(not 0.4 < v / c.price < 2.5 for v in values):
        notes.append("At least one method is too far from the price to read as a mispricing. Either the assumptions do not fit this company "
                     "or the price rests on something past accounts cannot show. Set your own numbers before using it.")
    m = score.fundamentals(c, tax)
    m["roic_spread"] = m["roic"] - wacc
    m["upside"] = fair / c.price - 1
    if len(values) > 1:
        m["method_gap"] = max(values) / min(values) if min(values) > 0 else np.inf
    trend = market.trend(c.prices, bench)
    precision = market.beta_precision(market.adjusted(c.prices), bench)
    sim = simulate.run(c, cfg, inputs if dcf else None, pay, comps, used, precision["se"] if precision else np.nan)
    ke = pay["ke"] if pay else inputs.cap["ke"] if inputs else np.nan
    tg = cfg["terminal_growth"].get(c.fin_ccy, np.nan)
    basics = ratios.fundamentals(c, ke, tg) if not np.isnan(ke) else None
    weighted = None
    if scen and not any(np.isnan(v) for v in scen.values()):
        odds = cfg["probabilities"]
        weighted = sum(odds[k] * max(0, scen[k]) for k in ("bear", "base", "bull")) / sum(odds.values())
    band = test = None
    try:
        band = ranges.forecast(c.prices, cfg)
        test = ranges.backtest(c.prices, cfg) if with_options else None
    except ValueError as e:
        notes.append(f"No trading range: {e}.")
    liq = None
    try:
        inv = cfg["investor"]
        minor = MINOR_UNITS.get(c.quote_ccy, (None, 1))[1]
        liq = market.liquidity(c.prices, fx(provider, c.quote_major, base) / minor, inv["position_size"], inv["participation"])
        m["adv"], m["high_low_spread"] = liq["adv"], liq["high_low"]
    except ValueError as e:
        notes.append(f"No liquidity measures: {e}.")

    quant = None
    if pos and pos["options"] and band:
        o = pos["options"]
        rate = cfg["rates"].get(pos["currency"], 0.03)
        quant = smile.analyse(o, rate, lambda days: ranges.vol_over(band, days), report["next"] if report else None)
    big = None
    if with_options:
        big = moves.big_moves(c.prices, bench, cfg)
        if big:
            def look(d):
                return provider.headlines(c.ticker, c.name, *moves.window(d)) if cfg["moves"].get("google_news") else []
            moves.explain(big["rows"], provider.events(c.ticker), provider.earnings(c.ticker), c.prices.index, look, c.ticker)
    s = score.score(m, trend, liq, c.is_financial, cfg)
    checks, verdict = score.check_rules(m, trend, s["total"], c.is_financial, cfg)
    result = dict(c=c, inputs=inputs, dcf=dcf, grid=grid, scenarios=scen, implied=implied, comps=comps, lbo=lbo,
                max_premium=premium, fair=fair, payout=pay, needs=needs, methods=methods, used=used, metrics=m, trend=trend, liquidity=liq, risk=market.risk(c.prices),
                score=s, checks=checks, verdict=verdict, notes=notes, beta_note=beta_note, rivals=field,
                assumptions=table, positioning=pos, earnings=report, gaps=gaps(c, comps, pos, report), benchmark=bench_name, wacc=wacc,
                ddm=ddm, reality=stages.reality(c, inputs, dcf, cfg) if dcf else None, quant=quant, big_moves=big, averages=moves.averages(c.prices),
                simulation=sim, basics=basics, weighted=weighted, range=band, range_test=test, range_bound=ranges.range_bound(c.prices),
                beta_precision=precision, football=football(c, scen, sim, comps, band, quant),
                peer_beta=peer_beta, raw_beta=market.raw_beta(market.adjusted(c.prices), bench))
    result["model_checks"] = model_checks.run(result, cfg)
    return result


def screen(provider, tickers: list[str], cfg: dict, progress=print) -> tuple[pd.DataFrame, list[str]]:
    rows, failed = [], []
    for t in tickers:
        progress(f"  {t}")
        try:
            a = analyse(provider, t, cfg, with_options=False)
        except DataError as e:
            failed.append(str(e))
            continue
        c, m = a["c"], a["metrics"]
        rows.append({
            "Ticker": t, "Name": c.name, "Type": kinds.LABEL[c.kind], "Verdict": a["verdict"], "Score": a["score"]["total"], "Price": c.price,
            "Ccy": c.quote_ccy, "DCF": a["methods"]["dcf"], "Payout": a["methods"]["payout"], "DDM": a["methods"]["ddm"], "Peers": a["methods"]["peers"], "Fair value": a["fair"], "Value low": a["simulation"]["table"]["blend"][0] if a["simulation"] else np.nan,
            "Value high": a["simulation"]["table"]["blend"][-1] if a["simulation"] else np.nan,
            "1 month low": a["range"]["bands"][21][1] if a["range"] else np.nan, "1 month high": a["range"]["bands"][21][5] if a["range"] else np.nan, "Upside": m["upside"], "EV/EBITDA": a["comps"]["own"]["ev_ebitda"],
            "P/E": a["comps"]["own"]["pe"], "ROIC-WACC": m["roic_spread"], "ND/EBITDA": m["net_debt_ebitda"],
            "Trend": f"{a['trend']['passed']}/{len(a['trend']['checks'])}", "Stage": a["trend"]["stage"], "Missing data": ", ".join(a["gaps"]) or "none",
        })
    df = pd.DataFrame(rows)
    if len(df):
        order = {"PASS": 0, "WATCH": 1, "FAIL": 2}
        df = df.sort_values(by=["Verdict", "Score"], key=lambda s: s.map(order) if s.name == "Verdict" else -s)
    return df.reset_index(drop=True), failed


def portfolio(provider, path: Path, cfg: dict) -> dict:
    """Risk of what you hold, in base currency. File: ticker,shares per line."""
    base = cfg["investor"]["base_currency"]
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = [r for r in csv.DictReader(f) if (r.get("ticker") or "").strip()]
    if not lines:
        raise DataError(f"{path.name} has no holdings. It needs a header line: ticker,shares")
    shares: dict[str, float] = {}
    for r in lines:
        t = r["ticker"].strip()
        try:
            shares[t] = shares.get(t, 0) + float(r["shares"])
        except (TypeError, ValueError, KeyError):
            raise DataError(f"{path.name}: '{r.get('shares')}' is not a number of shares for {t}") from None

    values, rets = {}, {}
    for t, n in shares.items():
        raw = provider.raw(t)
        quote = raw["info"].get("currency") or base
        major, minor = MINOR_UNITS.get(quote, (quote, 1))
        rate = fx_series(provider, major, base)
        s = market.adjusted(raw["prices"])
        last = raw["prices"]["Close"].dropna().iloc[-1]
        values[t] = n * last / minor * (rate if isinstance(rate, float) else rate.iloc[-1])
        rets[t] = market.weekly(s if isinstance(rate, float) else (s * rate.reindex(s.index).ffill()).dropna())
    v = pd.Series(values)
    w = v / v.sum()
    r = pd.DataFrame(rets).dropna().iloc[-156:]
    if len(r) < 30:
        raise DataError("The holdings share under 30 weeks of price history")
    cov = r.cov() * 52
    vol = float(np.sqrt(w @ cov @ w))
    p = r @ w
    wealth = (1 + p).cumprod()
    return dict(base=base, value=v, weight=w, vol=pd.Series(np.sqrt(np.diag(cov)), cov.index), total_vol=vol,
                contribution=w * (cov @ w) / vol ** 2, corr=r.corr(), effective=float(1 / (w ** 2).sum()),
                var95=float(-np.percentile(p, 5)), drawdown=float((wealth / wealth.cummax() - 1).min()), weeks=len(r))


def backtest(provider, tickers: list[str], cfg: dict, progress=print) -> tuple[pd.DataFrame, list[str]]:
    """Tests the trading range on several stocks. The last rows pool them."""
    rows, failed = [], []
    for t in tickers:
        progress(f"  {t}")
        try:
            got = ranges.backtest(provider.raw(t)["prices"], cfg)
        except DataError as e:
            failed.append(str(e))
            continue
        if got is None:
            failed.append(f"{t}: under three years of prices")
            continue
        rows += [{"Ticker": t, "Horizon": ranges.HORIZONS[d], **x} for d, x in got.items()]
    df = pd.DataFrame(rows)
    if df["Ticker"].nunique() > 1 if len(df) else False:
        pooled = []
        for h, g in df.groupby("Horizon", sort=False):
            w = g["tests"] / g["tests"].sum()
            pooled.append({"Ticker": "All", "Horizon": h, "tests": int(g["tests"].sum()), "separate": int(g["separate"].sum()),
                           **{k: float((g[k] * w).sum()) for k in ("in80", "in50", "naive80", "better")}})
        df = pd.concat([df, pd.DataFrame(pooled)], ignore_index=True)
    return df, failed
