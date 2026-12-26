"""Markdown output. Open in VS Code and press Cmd+Shift+V for the preview."""
from __future__ import annotations

from datetime import date

import re
import numpy as np

from . import kinds, ranges, ratios
from .config import rates_age_days


def pct(x, sign=False):
    return "n/a" if x is None or np.isnan(x) else f"{x:+.1%}" if sign else f"{x:.1%}"


def mult(x):
    return "n/a" if x is None or np.isnan(x) else f"{x:.1f}x"


def num(x, d=2):
    return "n/a" if x is None or np.isnan(x) else f"{x:,.{d}f}"


def used(row, key):
    return mult(row[key]) + (" (left out)" if key in row.get("unused", ()) else "")


def mln(x):
    return "n/a" if x is None or np.isnan(x) else f"{x/1e6:,.0f}"


def table(head: list, rows: list) -> str:
    out = ["| " + " | ".join(head) + " |", "|" + "|".join(["---"] + ["---:"] * (len(head) - 1)) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]) + "\n"


def company(a: dict, cfg: dict, pictures: dict | None = None) -> str:
    c, m, q = a["c"], a["metrics"], a["c"].quote_ccy
    base = cfg["investor"]["base_currency"]
    o = [f"# {c.name} ({c.ticker})", "",
         f"{date.today():%d %B %Y}. {c.sector}, {c.industry}. Accounts in {c.fin_ccy} to {c.years[-1]}, price in {q}.", ""]
    o += [f"**{a['verdict']}** against your rules, score {num(a['score']['total'], 0)} out of 100. "
          f"Price {num(c.price)}, blended fair value {num(a['fair'])} ({pct(m['upside'], True)}).", ""]
    pictures = pictures or {}
    if a["simulation"]:
        t = a["simulation"]["table"]["blend"]
        o += [f"**Fair value range: {num(t[0])} to {num(t[-1])}** (80% of {a['simulation']['runs']:,} simulated values). "
              f"{pct(a['simulation']['above'])} of them lie above the price.", ""]
    if a["range"]:
        b = a["range"]["bands"][21]
        o += [f"**Likely trading range, next month: {num(b[1])} to {num(b[5])}** (80%). This says how far the price may move, not in which direction.", ""]
    if "value" in pictures:
        o += [f"![What each view says]({pictures['value']})", ""]

    weights = ", ".join(f"{k.upper() if k == 'dcf' else k} {w:.0%}" for k, w in a["used"].items()) or "none worked"
    o += [f"**Type: {kinds.LABEL[c.kind]}**, because {c.kind_reason}. {kinds.METHODS[c.kind]} Weights used: {weights}.", ""]
    o += [f"Missing from the free data: {', '.join(a['gaps']) or 'nothing'}.", ""]
    o += ["## Your rules", "", table(["Rule", "Result", ""], [
        (label, detail, {True: "pass", False: "fail", None: "unknown"}[ok]) for _, label, detail, ok in a["checks"]])]
    o += [table(["Pillar", "Score", "Weight"], [
        (k.replace("_", " ").capitalize(), num(v, 0), cfg["weights"].get(k, 0)) for k, v in a["score"]["pillars"].items()])]

    if a["notes"] or rates_age_days(cfg) > 90:
        o += ["## Check before you rely on this", ""] + [f"- {n}" for n in a["notes"]]
        if rates_age_days(cfg) > 90:
            o += [f"- The yields in strategy.toml are {rates_age_days(cfg)} days old. Update [rates]."]
        o += [""]

    o += ["## Data and model checks", "", table(["Check", "Result", ""], [
        (label, text, {True: "fine", False: "**look**", None: "not tested"}[ok]) for label, text, ok in a["model_checks"]])]

    o += ["## Value", ""]
    rows = []
    if a["dcf"]:
        s = a["scenarios"]
        rows += [(f"DCF {k}", num(s[k]), pct(s[k] / c.price - 1, True)) for k in ("bear", "base", "bull") if k in s]
    names = {"ev_ebitda": "Peers EV/EBITDA", "pe": "Peers P/E", "pb": "Peers P/B", "ev_sales": "Peers EV/Sales", "pffo": "Peers P/FFO"}
    if a["payout"]:
        rows += [("Dividend model" if c.kind == "property" else "Payout model", num(a["payout"]["per_share"]), pct(a["payout"]["per_share"] / c.price - 1, True))]
    if a["ddm"]:
        rows += [(f"Dividend discount model, {a['ddm']['stages']}", num(a["ddm"]["per_share"]), pct(a["ddm"]["per_share"] / c.price - 1, True))]
    rows += [(f"{names[k]} at {mult(a['comps']['median'][k])}", num(v), pct(v / c.price - 1, True))
             for k, v in a["comps"]["implied"].items()]
    rows += [("**Blended**", f"**{num(a['fair'])}**", f"**{pct(m['upside'], True)}**")]
    if a["weighted"] is not None:
        odds = cfg["probabilities"]
        rows.insert(3, (f"DCF weighted {odds['bear']:.0%} / {odds['base']:.0%} / {odds['bull']:.0%}", num(a["weighted"]), pct(a["weighted"] / c.price - 1, True)))
    o += [table(["Method", f"Per share, {q}", "Versus price"], rows)]
    shares = [(n, x) for n, x in (("DCF", a["dcf"]), ("Payout model", a["payout"]), ("Dividend discount model", a["ddm"])) if x]
    if shares:
        o += ["### How much sits in the terminal value", "", table(["Method", "Of enterprise value", "Of equity value"], [
            (n, pct(x["tv_share"]) if n == "DCF" else "n/a", pct(x["tv_equity"]) if n == "DCF" else pct(x["tv_share"])) for n, x in shares]),
              "This part comes from the years after the forecast. For a DCF it can pass 100% of equity value, because debt is paid out of it as well.", ""]
    if a["simulation"]:
        s, names = a["simulation"], {"dcf": "DCF", "payout": "Payout model", "peers": "Peers", "blend": "**All methods**"}
        o += ["### Fair value as a range", "", table(["Simulated value", "10% low", "25%", "Middle", "75%", "10% high"],
              [[names[k]] + [num(x) for x in v] for k, v in s["table"].items()])]
        if s["spreads"]:
            o += [f"Typical error used: growth {pct(s['spreads']['growth'])}, margin {pct(s['spreads']['margin'])}, WACC {pct(s['spreads']['wacc'])}. "
                  "The first two come from the company's own swings, the last from how precise its beta is. Growth, margins and risk move together. "
                  "Capex may settle anywhere between its long-run level and today's.", ""]
        if "simulation" in pictures:
            o += [f"![Simulated fair values]({pictures['simulation']})", ""]

    if a["dcf"]:
        i, d, g = a["inputs"], a["dcf"], a["implied"]
        o += [f"### DCF ({c.fin_ccy} m)", "",
              f"WACC {pct(i.wacc)}: risk-free {pct(i.rf)}, premium {pct(i.erp)}, beta {num(i.beta)} ({a['beta_note']}), "
              f"cost of debt {pct(i.kd)}. Terminal growth {pct(i.terminal_growth)}. EBIT margin {pct(i.ebit_margin)}{'' if i.margin_long == i.ebit_margin else ' moving to ' + pct(i.margin_long)}, "
              f"tax {pct(i.tax_rate)}, D&A {pct(i.da_pct)}, capex {pct(i.capex_pct)}{'' if i.capex_long == i.capex_pct else ' moving to ' + pct(i.capex_long)}, trade working capital "
              f"{pct(i.nwc_pct)} of revenue.", ""]
        w = i.cap
        o += ["### WACC at market values", "", table(["", f"Market value, {c.fin_ccy} m", "Weight", "Cost", "Contribution"], [
            ("Common equity", mln(c.mcap), pct(w["we"]), pct(w["ke"]), pct(w["we"] * w["ke"])),
            ("Debt, after tax", mln(w["debt"]), pct(w["wd"]), pct(w["kd"] * (1 - w["tax"])), pct(w["wd"] * w["kd"] * (1 - w["tax"]))),
            ("Preferred shares", mln(c.preferred), pct(w["wp"]), pct(w["kp"]) if c.preferred > 0 else "none", pct(w["wp"] * w["kp"])),
            ("**WACC**", mln(w["total"]), "100.0%", "", f"**{pct(w['raw'])}**")]),
              f"Cost of equity = {pct(w['rf'])} + {num(w['beta'])} x {pct(w['erp'])}. "
              f"Cost of debt before tax is {pct(w['kd'])}. EBIT covers interest {'n/a' if not w['interest'] > 0 else mult(w['cover'])}, which fits a {w['rating']} rating "
              f"and a spread of {w['spread']:.2%}. It pays {pct(w['kd_paid'])} on its debt today. The debt has a book value of {mln(c.debt)} and is priced as a "
              f"{w['maturity']:g}-year bond at today's rate." + ("" if not a["peer_beta"] else f" The peers' beta, adjusted for debt, is {num(a['peer_beta']['relevered'])}."), ""]
        o += ["Who set each assumption:", "",
              table(["Assumption", "Used", "Own past, low to high", "Competitors, median", "Set by"], a["assumptions"])]
        head = [""] + [f"Year {k}" for k in range(1, len(d["fcf"]) + 1)]
        o += [table(head, [["Growth"] + [pct(x) for x in d["path"]], ["Revenue"] + [mln(x) for x in d["revenue"]],
                           ["EBIT"] + [mln(x) for x in d["ebit"]], ["Tax"] + [mln(-x) for x in d["tax"]],
                           ["D&A"] + [mln(x) for x in d["da"]], ["Capex"] + [mln(-x) for x in d["capex"]],
                           ["Working capital"] + [mln(-x) for x in d["nwc"]], ["**Free cash flow**"] + [mln(x) for x in d["fcf"]]])]
        o += [f"Enterprise value {mln(d['ev'])}, less net debt {mln(c.net_debt)} minorities {mln(c.minority)} and preferred shares {mln(c.preferred)}, "
              f"gives equity of {mln(d['equity'])}. Terminal value is {pct(d['tv_share'])} of the total and implies "
              f"an exit at {mult(d['exit_multiple'])} EBITDA.", ""]
        if np.isnan(g["market"]):
            o += ["No growth rate within reason explains today's price at these margins.", ""]
        else:
            o += [f"**What the price assumes:** revenue growth of {pct(g['market'])} a year for {i.years} years. "
                  f"Your base case has {pct(g['yours'])}.", ""]
        ws, gs, grid = a["grid"]
        o += [table(["WACC \\ terminal growth"] + [pct(x) for x in gs],
                    [[pct(w)] + [f"**{num(x)}**" if (r, k) == (2, 2) else num(x) for k, x in enumerate(grid[r])]
                     for r, w in enumerate(ws)])]

    if a["needs"]:
        i = a["inputs"]
        o += ["### What you need to believe to pay today's price", "",
              table(["If", f"Revenue growth a year, {i.years} years", f"Revenue in year {i.years}, {c.fin_ccy} bn"], [
                  (r["label"], pct(r["growth"]) if not np.isnan(r["growth"]) else "out of reach",
                   "n/a" if np.isnan(r["growth"]) else num(r["revenue"] / 1e9, 1)) for r in a["needs"]]),
              f"Revenue is {num(i.revenue / 1e9, 1)}bn now. Compare the growth with your base case and with the competitors.", ""]
    if a["payout"]:
        p = a["payout"]
        o += ["### " + ("Dividend model" if c.kind == "property" else "Payout model"), "",
              f"Cost of equity {pct(p['ke'])}. " + (f"Dividends of {mln(p['base'])}m" if p["roe"] is None else
              f"Profit of {mln(p['base'])}m, ROE {pct(p['roe'])}. The company keeps what growth needs and pays out the rest. Profit") +
              f" grows {pct(p['g0'])} at first and {pct(p['tg'])} in the long run.", ""]
    if a["ddm"]:
        x = a["ddm"]
        o += [f"### Dividend discount model, {x['stages']}", "",
              f"Today it returns {pct(x['now'])} of profit in dividends and buybacks. Growth starts at {pct(x['g0'])}" +
              (" and is already close to its long-run level" if not x["high"] else f", holds for {x['high']} years" + (f" and fades over {x['fade']} more" if x["fade"] else "")) +
              f", then {pct(x['tg'])} for ever. In the long run {pct(x['stable'])} of profit can be paid out, because ROE moves to {pct(x['stable_roe'])}. "
              f"Cost of equity {pct(x['ke'])}. Counting dividends without buybacks in the forecast years gives {num(x['dividends_only'])}.", ""]
    if a["reality"]:
        o += [reality(a)]
    div = c.f["dividends"]
    if kinds.dividends(c) > 0:
        ni, fcf = c.f["net_income"][-1], m["fcf"]
        o += ["### Dividend", "", table(["Measure", "Value"], [
            ("Dividend yield", pct(m["dividend_yield"])),
            ("Paid out of profit", pct(div[-1] / ni) if ni > 0 else "loss"),
            ("Paid out of free cash flow", "not meaningful" if c.is_financial else pct(div[-1] / fcf) if fcf > 0 else "no free cash flow"),
            (f"Total paid since {c.years[0]}", "cut at least once" if (np.diff(div[~np.isnan(div)]) < -0.02 * div[~np.isnan(div)][:-1]).any() else "never cut"),
            ("Buyback yield", pct(np.nan_to_num(c.f["buybacks"][-1]) / c.mcap))])]

    if a["comps"]["rows"]:
        o += ["### Peers", "", table(["Company", "EV/EBITDA", "P/E", "P/B", "P/FFO" if c.kind == "property" else "EV/Sales", "EBITDA margin"], [
            (f"**{r['name']}**" if r is a["comps"]["own"] else r["name"], used(r, "ev_ebitda"), used(r, "pe"),
             used(r, "pb"), used(r, "pffo" if c.kind == "property" else "ev_sales"), pct(r["margin"])) for r in [a["comps"]["own"]] + a["comps"]["rows"]])]

    if len(a["rivals"]) > 1:
        o += ["## Competition", "", table(
            ["Company", "Growth a year", "EBIT margin", "Margin change", "ROIC", "Net debt / EBITDA", "1 month", "3 months", "12 months"],
            [(f"**{r['name']}**" if k == 0 else r["name"], pct(r["growth"]), pct(r["margin"]), pct(r["margin_change"], True),
              pct(r["roic"]), mult(r["debt"]), pct(r["m1"], True), pct(r["m3"], True), pct(r["m12"], True))
             for k, r in enumerate(a["rivals"])]),
            "Price moves include dividends and are in each share's own currency.", ""]

    if a["basics"]:
        o += [basics(a)]
    o += ["## Business", ""]
    rows = [("Revenue growth a year", pct(m["revenue_cagr"])), ("Gross margin", pct(m["gross_margin"])),
            ("EBIT margin", pct(m["ebit_margin"])), (f"EBIT margin change since {c.years[0]}", pct(m["margin_change"], True)),
            ("ROIC", pct(m["roic"])), ("ROIC minus WACC", pct(m["roic_spread"], True)), ("ROE", pct(m["roe"])),
            ("FCF / net income, 3-year median", pct(m["fcf_conversion"])), ("FCF yield", pct(m["fcf_yield"])),
            ("Net debt / EBITDA", mult(m["net_debt_ebitda"])), ("EBIT / interest", mult(m["interest_cover"]))]
    o += [table(["Measure", "Value"], [r for r in rows if r[1] != "n/a"])]

    if a["lbo"]:
        o += [lbo(a, cfg)]

    o += [strength(c)]
    if a["averages"]:
        o += [trend_section(a, pictures)]
    if a["big_moves"]:
        o += [big_moves(a["big_moves"], pictures)]
    if a["range"]:
        o += [trading(a, pictures)]
    t, r, l = a["trend"], a["risk"], a["liquidity"]
    o += ["## Trend, risk and liquidity", "", f"Stage {t['stage']}. {t['passed']} of {len(t['checks'])} trend conditions met.", ""]
    if t["checks"]:
        o += [table(["Condition", ""], [(k, {True: "yes", False: "no", None: "no data"}[v]) for k, v in t["checks"].items()])]
    rows = [("Volatility, 1 year", pct(r["vol"])), (f"Worst fall, {r['years']:.1f} years", pct(r["max_drawdown"])),
            ("1-day 95% value at risk", pct(r["var95"]))]
    if l:
        rows += [(f"Average daily value, {base} m", num(l["adv"] / 1e6, 1)), ("ln(Amihud), per million", num(l["ln_amihud"])),
                 ("Roll spread", pct(l["roll"]) if not np.isnan(l["roll"]) else "undefined"),
                 ("High-low spread (Corwin-Schultz)", f"{l['high_low']:.2%}"),
                 (f"Estimated impact of {cfg['investor']['position_size']:,} {base}", f"{l['impact']*1e4:.1f} bp"),
                 ("Days to exit that position", "under 1" if l["days_to_exit"] < 1 else num(l["days_to_exit"], 1))]
    o += [table(["Measure", "Value"], rows)]
    if a["earnings"] and (a["earnings"]["past"] or a["earnings"]["next"]):
        o += [earnings(a["earnings"])]
    if a["positioning"]:
        o += [positioning(a["positioning"])]
    if a["quant"]:
        o += [quant(a)]
    o += ["---", "Yahoo Finance data, unofficial and sometimes wrong. Check key figures against the annual report. "
          "The verdict only says whether the stock meets the rules you typed in. It is not investment advice."]
    return "\n".join(o)


def earnings(e: dict) -> str:
    o = ["## Before the next earnings report", ""]
    if e["next"]:
        o += [f"Next report {e['next']:%d %b %Y}, in {e['days']} days. Yahoo's date can be an estimate, so confirm it with the company.", ""]
    rows = []
    if e["past"]:
        rows += [("Beat analysts", f"{e['beats']} of {e['judged']}"), (f"Average move, last {len(e['past'])} reports", f"+/- {pct(e['average'])}"),
                 ("Worst move", pct(e["worst"], True))]
    x = e.get("cost")
    if x:
        rows += [(f"Straddle to {x['expiry']}, % of price", pct(x["straddle"])),
                 ("Protective put, strike near 95% of the price", "n/a" if np.isnan(x["put_cost"]) else f"{pct(x['put_cost'])} of price, strike {x['put_strike']:g}")]
    if rows:
        o += [table(["Measure", "Value"], rows)]
    if x and not np.isnan(e["average"]):
        o += ["The straddle covers all days to expiry, not only the report. So some gap over "
              "the average move is normal. A price below it would be cheap.", ""]
    if e["past"]:
        o += [table(["Report", "Result", "Move"], [
            (f"{p['date']:%d %b %Y}", {True: "beat", False: "no beat", None: "n/a"}[p["beat"]], pct(p["move"], True)) for p in e["past"]])]
    return "\n".join(o)


def basics(a: dict) -> str:
    c, x, own, p = a["c"], a["basics"], a["comps"]["own"], a["beta_precision"]
    o = ["## What its own fundamentals say", "", table(["Measure", "Value", "What it means"], [
        ("Cost of equity, CAPM", pct(x["ke"]), "Used in this report"),
        ("Cost of equity from payouts", pct(x["ke_dividends"]), "Dividends and buybacks / market value + long-run growth"),
        ("Justified P/E", mult(x["pe"]), f"(1 - g / ROE) / (ke - g), against {mult(own['pe'])} today"),
        ("Justified P/B", mult(x["pb"]), f"(ROE - g) / (ke - g), against {mult(own['pb'])} today"),
        ("Price paid for growth", pct(x["pvgo"]), "PVGO: share of the price that a no-growth company would not have"),
        ("Growth it can fund itself", pct(x["sustainable"]), "ROE x share of profit kept"),
        ("Earnings per share, normal year", num(x["normal_eps"]), f"Average ROE x book value, against {num(x['eps'])} over the last 12 months"),
        ("Book value per share", num(x["book"]), "Floor in a break-up, without goodwill and intangibles: " + num(x["tangible"]))])]
    if p:
        o += [f"The raw beta is {num(p['beta'])}, but with {p['weeks']} weeks it could be anywhere from {num(p['low'])} to {num(p['high'])} (95%). "
              f"The market explains {pct(p['r2'])} of the share's moves.", ""]
    return "\n".join(o)


def reality(a: dict) -> str:
    x, q = a["reality"], a["c"].quote_ccy
    rows = [("Sales per unit of new capital", num(x["sales_to_capital"]), f"Now {num(x['sales_to_capital_now'])}. Much higher in the forecast means growth looks too cheap"),
            (f"Return on capital in year {x['years']}", pct(x["roic_end"]), f"Now {pct(x['roic_now'])}, cost of capital {pct(x['wacc'])}. A rise needs a reason"),
            (f"Value if the advantage ends after year {x['years']}, {q}", num(x["no_moat"]), "Return on new capital falls to the cost of capital, so later growth adds nothing")]
    if not np.isnan(x["roic_rd"]):
        rows.append(("Return on capital with R&D as investment", pct(x["roic_rd"]), f"R&D is {pct(x['rd_share'])} of revenue. Four years of data, so this is rough"))
    if x["failure"] > 0.10:
        rows.append(("Chance of default in ten years", pct(x["failure"]), f"From its credit spread, which overstates it somewhat. DCF after that risk: {num(x['after_failure'])}"))
    return "\n".join(["### Does the DCF hang together?", "", table(["Question", "Answer", "How to read it"], rows),
                      "These checks follow Damodaran: growth has to be paid for, and high returns attract competitors.", ""])


def trend_section(a: dict, pictures: dict) -> str:
    x = a["averages"]
    o = ["## Trend and moving averages", ""]
    if "moves" in pictures:
        o += [f"![Price, averages and big moves]({pictures['moves']})", ""]
    o += [table(["Average", "Level", "Price above or below", "Change in the average, one month"], [
        (f"{r['days']} days", num(r["level"]), pct(r["gap"], True), pct(r["slope"], True)) for r in x["rows"]])]
    k = x["cross"]
    o += [("The 50-day average last crossed " + ("above" if k["golden"] else "below") + f" the 200-day average on {k['date']:%d %b %Y}. " if k else "")
          + f"RSI (14 days) is {num(x['rsi'], 0)}. The share returned {pct(x['momentum'], True)} over the twelve months that ended a month ago.", ""]
    r = x["rule"]
    if r:
        clear = "This gap is larger than chance usually gives." if abs(r["t"]) > 1.96 else "A gap this size can easily be chance."
        o += [f"**Does the 200-day average help with this share?** Over {r['days']:,} days, the next month returned {pct(r['above'], True)} on average after a close above it and "
              f"{pct(r['below'], True)} after a close below it (t {num(r['t'], 1)}). {clear} "
              "Across 20 large US stocks from 1991 to 2022 the average did not help (docs/trend_test.md).", ""]
    return "\n".join(o)


def plain(text: str) -> str:
    """For the terminal: no pictures and no link addresses. The saved report keeps them."""
    text = re.sub(r"^!\[.*\n\n?", "", text, flags=re.M)
    return re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)


def big_moves(b: dict, pictures: dict) -> str:
    o = ["## Days it moved a lot, and why", ""]
    if not b["rows"]:
        return "\n".join(o + [f"No day in this period passed {b['threshold']:g} standard deviations after taking out the market.", ""])
    rows = []
    for k, r in enumerate(b["rows"], 1):
        why = ". ".join(r["why"]) or ("See headlines" if r["fits"] else f"Unclear, no headline mentions a {'rise' if r['move'] > 0 else 'fall'}" if r["news"] else "No public reason found")
        rows.append((k, f"{r['date']:%d %b %Y}", pct(r["move"], True), pct(r["market"], True), "n/a" if np.isnan(r["volume"]) else f"{r['volume']:.1f}x", why, pct(r["after"], True)))
    o += [table(["No.", "Day", "Move", "Due to market", "Volume", "Likely reason", "Next 20 days"], rows)]
    for k, r in enumerate(b["rows"], 1):
        for n in r["news"]:
            o += [f"- No. {k}: " + (f"[{n['title']}]({n['url']})" if n["url"] else n["title"]) + (f", {n['source']}" if n["source"] else "")]
    o += ["", "The reason is what happened around that day, matched by date. It is a lead to check, not proof. Next 20 days is without the market's part."]
    if b["count"] > 4:
        o += [f"After {b['count']} such days in the last four years, the share moved on in the same direction by {pct(b['follow'], True)} on average (t {num(b['t'], 1)})."
              + (" That is not distinguishable from chance." if abs(b["t"]) < 1.96 else " This rests on few days, and a test on 20 large US stocks found no such pattern (docs/trend_test.md).")]
    return "\n".join(o + [""])


def quant(a: dict) -> str:
    x, spot = a["quant"], a["positioning"]["options"]["spot"]
    o = ["## What option prices imply", ""]
    d = x["density"]
    if d:
        v = d["levels"]
        o += [table([f"Price in {d['days']} days", "10% low", "25%", "Middle", "75%", "10% high"], [
            ["From option prices"] + [num(v[k]) for k in (10, 25, 50, 75, 90)]]),
              f"Options put the chance of a fall of more than 10% at {pct(d['low10'])} and of a rise of more than 10% at {pct(d['up10'])}. "
              "These chances include the extra that buyers pay for protection, so they overstate crashes.", ""]
    else:
        o += ["Too few clean quotes to draw a distribution.", ""]
    if x["term"]:
        o += [table(["Expiry", "Days", "Implied volatility", "This tool expects", "Options are"], [
            (t["expiry"], t["days"], pct(t["iv"]), pct(t["own"]), f"{pct(t['iv'] / t['own'] - 1, True)}") for t in x["term"]])]
        o += [(f"The curve is {x['shape']}. " if x["shape"] else "") + "Options normally cost more than the volatility that follows. "
              "They look cheap when the last column is negative, unless a report or other event is not in the past data.", ""]
    if x["event"]:
        e = x["event"]
        past = a["earnings"]["average"] if a["earnings"] else np.nan
        o += [f"**Next report:** the jump in implied volatility between {e['before']} and {e['after']} prices in a move of about +/- {pct(e['move'])} on the report alone"
              + ("." if np.isnan(past) else f", against an average of {pct(past)} on past reports."), ""]
    return "\n".join(o)


def strength(c) -> str:
    rows = []
    for name, v in ratios.yearly(c).items():
        if np.isnan(v).all() or (c.is_financial and name not in ("Net margin", "Asset turnover", "Equity multiplier", "ROE")):
            continue
        f = pct if name in ("Net margin", "ROE") else (lambda z: num(z, 0)) if "ays" in name else lambda z: num(z)
        rows.append([name] + [f(z) for z in v])
    return "\n".join(["## Ratios by year", "", table(["DuPont, liquidity, efficiency"] + [str(y) for y in c.years], rows),
                      "ROE = net margin x asset turnover x equity multiplier. A rise that comes from the multiplier is debt, not skill.", ""])


def trading(a: dict, pictures: dict) -> str:
    r, t, w, x = a["range"], a["range_test"], a["range_bound"], a["positioning"]
    o = ["## Likely trading range", ""]
    if "range" in pictures:
        o += [f"![Likely trading range]({pictures['range']})", ""]
    o += [table(["Period", "10% low", "25%", "Middle", "75%", "10% high"], [
        [ranges.HORIZONS[d]] + [num(r["bands"][d][k]) for k in (1, 2, 3, 4, 5)] for d in ranges.HORIZONS]),
          f"Volatility is {pct(r['vol_now'])} a year now and {pct(r['vol_long'])} on average. "
          "The range replays the share's own past shocks at today's volatility (GARCH, filtered historical simulation).", ""]
    if x and x["options"] and not np.isnan(x["options"]["move"]) and x["source"] == a["c"].ticker:
        k, s = x["options"], x["options"]["spot"]
        o += [f"The options market implies {num(s * np.exp(-1.2816 * k['move']))} to {num(s * np.exp(1.2816 * k['move']))} over {k['days']} days (80%).", ""]
    if t:
        o += ["### Did this range work before?", "", table(
            ["Period", "Tests", "Inside the 80% range", "Inside the 50% range", "Simple range, 80%", "Better than simple"],
            [(ranges.HORIZONS[d], v["tests"], pct(v["in80"]), pct(v["in50"]), pct(v["naive80"]), pct(v["better"], True)) for d, v in t.items()]),
              "Every test saw only earlier prices. Good is close to 80% and 50%. Below that the range was too narrow, above it too wide. "
              f"Tests overlap, so three months has only about {t[63]['separate'] if 63 in t else 0} separate periods. "
              "The simple range is last year's volatility with a normal curve. Better than simple compares width and misses together.", ""]
    if w:
        o += [f"**Does it trade in a range?** Over two years, {w['verdict']} (variance ratio {num(w['vr'])}, z {num(w['z'], 1)}). "
              f"In the last 60 days it moved between {num(w['low'])} and {num(w['high'])} and now sits at {pct(w['place'])} of that band.", ""]
    return "\n".join(o)


def backtest(df, failed: list) -> str:
    o = [f"# Test of the trading range, {date.today():%d %B %Y}", "",
         table(["Ticker", "Period", "Tests", "Inside 80%", "Inside 50%", "Simple range, 80%", "Better than simple"],
               [(r["Ticker"], r["Horizon"], r["tests"], pct(r["in80"]), pct(r["in50"]), pct(r["naive80"]), pct(r["better"], True)) for _, r in df.iterrows()]) if len(df) else "Nothing to test.", "",
         "Walk-forward: each forecast saw only earlier prices. Tests overlap and stocks move together, so there is less evidence here than the number of tests suggests."]
    return "\n".join(o + ["", *[f"- {f}" for f in failed]])


def _contracts(df, extra: str, label: str) -> str:
    return table(["Contract", label, "Open interest", "Volume"], [
        (f"{r['expiry']} {r['type']} {r['strike']:g}", num(r[extra], 2 if extra == "mid" else 0),
         num(r["openInterest"], 0), num(r["volume"], 0)) for _, r in df.iterrows()])


def positioning(p: dict) -> str:
    o, x, s = ["## Options and short positions", ""], p["options"], p["short"]
    o += [f"Source listing: {p['source']}.", ""]
    if s:
        when = f" on {s['date']:%d %b %Y}" if s["date"] else ""
        o += [f"**Sold short{when}:** {s['shares']/1e6:,.1f}m shares, {pct(s['float_pct'])} of the free float, "
              f"{pct(s['change'], True)} on the month before. Buying it all back would take {num(s['days'], 1)} days of normal volume.", ""]
    else:
        o += ["**Short interest:** not on Yahoo for this listing. For EU shares look up the regulator's public "
              "register of net short positions of 0.5% and more (AFM, AMF, CONSOB, Bundesanzeiger).", ""]
    if not x:
        return "\n".join(o + [f"**Options:** none. {p['why']}.", ""])
    if x["stale"] > 0.5:
        o += [f"{pct(x['stale'])} of contracts have no live quote, so last trades were used. Run this while New York is open.", ""]
    o += [table(["Measure", "Value"], [
        ("Put/call, volume today", num(x["pc_volume"])), ("Put/call, open interest", num(x["pc_oi"])),
        (f"Implied volatility, {x['days']} days", pct(x["iv"])), ("Actual volatility, last 30 trading days", pct(x["realised"])),
        (f"Typical move priced in over {x['days']} days", "n/a" if np.isnan(x["move"]) else f"+/- {pct(x['move'])}"),
        ("Skew: 90% put minus 110% call", "n/a" if np.isnan(x["skew"]) else f"{x['skew']*100:+.1f} points")])]
    m = p["moves"]
    if m:
        o += [f"### Movement since {m['since']}", "",
              f"Open calls {m['calls']:+,.0f}, open puts {m['puts']:+,.0f} contracts, same expiries both times.", ""]
        if len(m["top"]):
            o += [table(["Contract", "Change in open interest"], [
                (f"{r['expiry']} {r['type']} {r['strike']:g}", f"{r['change']:+,.0f}") for _, r in m["top"].iterrows()])]
    else:
        o += ["No earlier chain to compare with yet. Changes in open interest appear once you have run this on two different days.", ""]
    if len(x["unusual"]):
        o += ["### Unusual volume today (at least 500 contracts and over twice the open interest)", "",
              _contracts(x["unusual"], "premium", "Premium traded")]
    o += ["### Largest open positions", "", _contracts(x["biggest"], "mid", "Price")]
    o += ["Volume does not show who started the trade. A heavy put day can be a fund insuring shares it owns, "
          "or someone selling puts because they are happy to buy. None of this enters the score.", ""]
    return "\n".join(o)


def lbo(a: dict, cfg: dict) -> str:
    from . import valuation as val
    x, c, i = a["lbo"], a["c"], a["inputs"]
    o = [f"## Paper LBO ({c.fin_ccy} m)", "",
         f"Buy at a {pct(x['premium'])} premium, {mult(x['entry_multiple'])} EBITDA. Debt {mult(x['debt'] / c.ttm['ebitda'])} "
         f"at {pct(x['rate'])}, equity {pct(x['equity_pct'])} of the total. Sell in year {x['years']} at {mult(x['exit_multiple'])}.", "",
         f"**IRR {pct(x['irr'])}, MOIC {x['moic']:.2f}x.** Equity goes from {mln(x['equity'])} to {mln(x['exit_equity'])}.", ""]
    p = a["max_premium"]
    target = pct(cfg["lbo"]["target_irr"])
    if np.isnan(p):
        o += [f"No premium between -50% and +300% gives exactly {target}.", ""]
    elif p < 0:
        o += [f"A sponsor needing {target} could not pay today's price. It would have to be {pct(-p)} lower.", ""]
    else:
        o += [f"A sponsor needing {target} could pay a premium of up to {pct(p)}.", ""]
    o += [table([""] + [f"Year {r['year']}" for r in x["rows"]],
                [["EBITDA"] + [mln(r["ebitda"]) for r in x["rows"]], ["Interest"] + [mln(r["interest"]) for r in x["rows"]],
                 ["Cash for debt"] + [mln(r["fcf"]) for r in x["rows"]], ["Net debt"] + [mln(r["net_debt"]) for r in x["rows"]],
                 ["Net debt / EBITDA"] + [mult(r["leverage"]) for r in x["rows"]],
                 ["EBITDA / interest"] + ["no debt" if np.isinf(r["cover"]) else mult(r["cover"]) for r in x["rows"]]])]
    b = x["bridge"]
    o += [table(["Where the gain comes from", c.fin_ccy + " m"], [
        ("EBITDA growth", mln(b["growth"])), ("Multiple", mln(b["multiple"])), ("Debt paydown", mln(b["deleveraging"])),
        ("Fees", mln(b["fees"])), ("**Total**", mln(sum(b.values())))])]
    prem, exits = [0, 0.1, 0.2, 0.3, 0.4], [x["exit_multiple"] + k for k in (-2, -1, 0, 1, 2)]

    def cell(pr, ex):
        try:
            return pct(val.lbo(i, c, cfg, premium=pr, exit_multiple=ex)["irr"])
        except ValueError:
            return "n/a"
    o += [table(["IRR: premium \\ exit multiple"] + [mult(e) for e in exits],
                [[pct(pr)] + [cell(pr, e) for e in exits] for pr in prem])]
    return "\n".join(o)


def watchlist(df, failed: list) -> str:
    o = [f"# Watchlist, {date.today():%d %B %Y}", ""]
    if len(df):
        fmt = {"Score": lambda v: num(v, 0), "Price": num, "DCF": num, "Payout": num, "DDM": num, "Peers": num, "Value low": num, "Value high": num, "1 month low": num, "1 month high": num, "Fair value": num, "Upside": lambda v: pct(v, True),
               "EV/EBITDA": mult, "P/E": mult, "ROIC-WACC": lambda v: pct(v, True), "ND/EBITDA": mult}
        o += [table(list(df.columns), [[fmt.get(k, str)(v) for k, v in r.items()] for _, r in df.iterrows()])]
    if failed:
        o += ["## Could not load", ""] + [f"- {f}" for f in failed] + [""]
    o += ["PASS meets every rule. WATCH is a sound business that misses on price, score or data. FAIL breaks a business rule."]
    return "\n".join(o)


def portfolio(p: dict) -> str:
    v = p["value"]
    o = [f"# Portfolio risk, {date.today():%d %B %Y}", "",
         f"Value {p['base']} {v.sum():,.0f}. Yearly volatility {pct(p['total_vol'])}. Weekly 95% value at risk {pct(p['var95'])}. "
         f"Worst fall {pct(p['drawdown'])} over {p['weeks']} weeks at today's weights. "
         f"By size it behaves like {p['effective']:.1f} equal positions.", "",
         table(["Holding", f"Value, {p['base']}", "Weight", "Volatility", "Share of risk"],
               [(t, f"{v[t]:,.0f}", pct(p["weight"][t]), pct(p["vol"][t]), pct(p["contribution"][t]))
                for t in p["contribution"].sort_values(ascending=False).index]),
         "## Correlation of weekly returns", "",
         table([""] + list(p["corr"].columns), [[t] + [num(x) for x in r] for t, r in zip(p["corr"].index, p["corr"].values)])]
    return "\n".join(o)
