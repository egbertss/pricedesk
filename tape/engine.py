"""Collects everything about one ticker, or ranks a list."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from desk import moves, ranges
from desk.data import DataError, MINOR_UNITS, fx, load

from . import insiders, mood, risk, rules, signals, styles
from .source import clean


def benchmark(source, currency: str) -> tuple[str, pd.Series | None]:
    for t in (("SPY",) if currency == "USD" else ("^STOXX", "EXSA.DE", "SPY")):
        try:
            return t, clean(source.bars(t))["Adj Close"]
        except DataError:
            continue
    return "none", None


def look(source, ticker: str, cfg: dict, news: bool = True, filings=None, progress=lambda x: None) -> dict:
    d, notes = clean(source.bars(ticker)), []
    if len(d) < 260:
        raise DataError(f"{ticker}: only {len(d)} trading days of prices. It needs about a year.")
    company = None
    try:
        company = load(source, ticker)
    except DataError as e:
        notes.append(f"No company accounts, so only the price is judged ({e}).")
    except Exception as e:  # odd accounts should not hide the price
        notes.append(f"The accounts could not be read ({type(e).__name__}), so only the price is judged.")
    currency = company.quote_ccy if company else "USD"
    major, minor = MINOR_UNITS.get(currency, (currency, 1))
    if not company and "." in ticker:
        notes.append("The currency is unknown, so the position size treats the price as US dollars.")
    try:
        to_base = fx(source, major, cfg["investor"]["base_currency"]) / minor
    except DataError:
        to_base = 1.0 / minor
        notes.append("No exchange rate, so the position size treats the currency as your own.")
    bench_name, bench = benchmark(source, major)
    if bench_name == ticker:
        bench = None
    weather = mood.read(source)
    reports = source.earnings(ticker) if company else []
    snap = signals.snapshot(d, bench)
    inside = None
    if filings and company and ("." not in ticker or ticker.startswith("ALPHA")):
        try:
            inside = insiders.judge(insiders.get(filings, source, ticker, progress=progress), d)
            if inside["why"]:
                notes.append(f"Insider trades come from Yahoo, and other SEC filings are missing. {inside['why']}")
        except DataError as e:
            notes.append(str(e))
        except Exception as e:  # the rest of the page is still useful
            notes.append(f"No insider trades ({type(e).__name__}).")
    try:
        to_usd = fx(source, major, "USD") / minor
    except DataError:
        to_usd = 1.0 / minor
    big = moves.big_moves(d, bench, cfg)
    if big and news:
        def headlines(day):
            return source.headlines(ticker, company.name if company else ticker, *moves.window(day)) if cfg["moves"].get("google_news") else []
        events = source.events(ticker) if company else dict(filings=[], ratings=[], news=[])
        moves.explain(big["rows"], events, reports, d.index, headlines, ticker)
        for r in big["rows"]:  # say what the 8-K was about
            about = [o["what"] for o in (inside["other"] + inside["news"] if inside else []) if o["form"].startswith("8-K") and -3 <= (date.fromisoformat(o["date"]) - r["date"]).days <= 1]
            if about:
                r["why"] = [w for w in r["why"] if not w.startswith("8-K")] + ["8-K: " + ", ".join(dict.fromkeys(about)).lower()]
            if r["fits"] and not any(w.startswith("Earnings") for w in r["why"]):  # a headline says more than a filing code
                r["why"] = ["See headlines"] + r["why"]
    band = None
    try:
        band = ranges.forecast(d, cfg)["bands"][21]
    except ValueError:
        pass
    bond = cfg["rates"].get(company.fin_ccy if company else "USD", 0.04)
    ahead = sorted(x["date"] for x in reports if x.get("actual") is None and x["date"] >= str(d.index[-1].date()))
    out = dict(ticker=ticker, name=company.name if company else ticker, currency=currency, company=company, bars=d, bench=bench, bench_name=bench_name, snap=snap, trend=signals.trend(d, bench),
               levels=signals.levels(d), setups=signals.today(d), plan=signals.plan(d, cfg, to_base), base=cfg["investor"]["base_currency"], mood=weather, big=big, band=band,
               next_report=ahead[0] if ahead else None, notes=notes, rules=rules.run(d.iloc[-252 * 20 - 253:], cfg["trade"]["cost"]),
               styles=styles.everything(d, bench, weather["up"], company, reports, bond, snap["traded"] * to_base))
    out["insiders"] = inside
    out["risk"] = risk.measure(d, out["plan"]["value"])
    out["flags"] = styles.flags(company, styles.numbers(company, d, reports) if company else None, snap, to_usd, inside, int((d["Close"] * to_usd < 1)[::-1].cumprod().sum()))
    soon = [x for x in ahead if (date.fromisoformat(x) - date.today()).days <= 7]
    if soon:
        out["flags"].insert(0, f"Earnings report around {soon[0]}, within a week. The price can jump past any stop.")
    out["soon"] = bool(soon)
    out["verdict"] = verdict(out)
    return out


MARKET = {"SPY": "the S&P 500", "^STOXX": "the European market", "EXSA.DE": "the European market"}


def verdict(a: dict) -> list[str]:
    """Plain sentences, worst news included. It sums up, it does not tell you to buy."""
    s, t = a["snap"], a["trend"]
    out = [f"{t['label']}: {t['score']} of {len(t['checks'])} trend questions are a yes. " + ("The price is close to its high of the last year." if s["from_high"] > -0.01 else f"The price is {abs(s['from_high']):.0%} below its high of the last year.")]
    if "ahead" in s and not np.isnan(s["ahead"]):
        out.append(f"Over six months it did {abs(s['ahead']):.0%} {'better' if s['ahead'] > 0 else 'worse'} than {MARKET.get(a['bench_name'], a['bench_name'])}. The market itself is: {a['mood']['label'].lower()}.")
    fits = [x["name"] for x in a["styles"] if x["fit"] == "Fits" and x["name"] != "Short seller"]
    out.append("Fits the style of " + ", ".join(fits) + "." if fits else "It fits none of the investor styles below.")
    trouble = next((x for x in a["styles"] if x["name"] == "Short seller"), None)
    if trouble and any(ok is False for _, _, ok in trouble["checks"]):
        out.append("Warning signs in the accounts: " + ", ".join(styles.WARNING[k] for k, _, ok in trouble["checks"] if ok is False) + ".")
    c = a["company"]
    if c and c.ev < 0 and not c.is_financial:
        out.append("On Yahoo's figures its cash minus debt is worth more than all its shares. The market expects that cash to be spent. Check the balance sheet first.")
    if a["insiders"]:
        out.append(f"{a['insiders']['label']}. {a['insiders']['text']}")
    beat = [r["rule"] + (" (in the share now)" if r["now"] > 0 else " (out of the share now)") for r in a["rules"][1:] if r["sharpe"] > a["rules"][0]["sharpe"] and min(r["halves"]) > 0 and r.get("t", 0) > 2.7] if a["rules"] else []
    if a["rules"]:
        out.append(f"Trading rules that clearly beat holding it, after costs: {', '.join(beat)}." if beat else "No trading rule clearly beat simply holding it, after costs.")
    if a["next_report"] and not a["soon"]:
        out.append(f"Next earnings report around {a['next_report']}. A stop does not protect against a jump on that day.")
    buffett = next((x for x in a["styles"] if x["name"] == "Warren Buffett"), None)
    doubt = a["insiders"] and any(o["code"] == "4.02" for o in a["insiders"]["alarms"])
    if buffett and buffett["passed"] >= 4 and not doubt:
        out.append(f"The business itself looks strong, so here a DCF is worth the time: python price.py value {a['ticker']}")
    return out


def scan(source, tickers: list[str], cfg: dict, progress=lambda x: None) -> tuple[pd.DataFrame, list[str]]:
    rows, failed = [], []
    try:
        bench = clean(source.bars("SPY"))["Adj Close"]
    except DataError:
        bench = None
    for t in dict.fromkeys(tickers):
        progress(f"  {t}")
        try:
            d = clean(source.bars(t))
            if len(d) < 260:
                raise DataError(f"{t}: under a year of prices")
        except DataError as e:
            failed.append(str(e))
            continue
        s, tr = signals.snapshot(d, bench if t != "SPY" else None), signals.trend(d, bench if t != "SPY" else None)
        m = next(x for x in styles.price_styles(d, bench, None, None) if x["name"] == "Mark Minervini")
        rows.append({"Ticker": t, "Price": s["price"], "Day": s["day"], "Month": s["month"], "3 months": s["quarter"], "Year": s["year"], "From high": s["from_high"], "strength": s["strength"],
                     "Trend": f"{tr['label']} {tr['score']}/{len(tr['checks'])}", "Minervini": f"{sum(bool(ok) for _, _, ok in m['checks'])}/8", "Vol": s["vol_year"], "RSI": s["rsi"],
                     "Setup": "; ".join(x["name"].split(":")[0].split(" (")[0] for x in signals.today(d)), "score": tr["score"] / len(tr["checks"])})
    df = pd.DataFrame(rows)
    if len(df):
        df.insert(1, "Rank", (df.pop("strength").rank(pct=True) * 99).round().astype(int))
        df = df.sort_values(["score", "Rank"], ascending=False).drop(columns="score").reset_index(drop=True)
    return df, failed
