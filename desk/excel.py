"""Workbook with live formulas: change a blue cell and everything recalculates."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.properties import PageSetupProperties
from openpyxl.utils import get_column_letter as L

from .ranges import HORIZONS

HEAD, SUB, KEY = (PatternFill("solid", fgColor=c) for c in ("1F4E79", "D9E1F2", "BDD7EE"))
PCT, MLN, X, PX = "0.0%", '#,##0;(#,##0);"-"', '0.0"x"', "#,##0.00"


class Sheet:
    def __init__(self, ws, first=44, other=13):
        self.ws = ws
        ws.sheet_view.showGridLines = False
        ws.page_setup.orientation, ws.page_setup.fitToHeight = "landscape", 0
        ws.sheet_properties.pageSetUpPr = PageSetupProperties(fitToPage=True)
        ws.column_dimensions["A"].width = first
        for k in range(2, 15):
            ws.column_dimensions[L(k)].width = other

    def put(self, ref, value, fmt=None, bold=False, key=False, source=None):
        cell = self.ws[ref]
        cell.value = value
        typed = isinstance(value, (int, float))
        link = isinstance(value, str) and value.startswith("=") and "!" in value and not any(s in value for s in "*/+(")
        cell.font = Font(name="Arial", size=10, bold=bold or key, color="0000FF" if typed else "008000" if link else "000000")
        if fmt:
            cell.number_format = fmt
        if key:
            cell.fill = KEY
        if source:
            self.ws[f"C{cell.row}"].value = source
            self.ws[f"C{cell.row}"].font = Font(name="Arial", size=9, italic=True, color="7F7F7F")

    def band(self, row, text, last=8):
        for k in range(1, last + 1):
            self.ws.cell(row, k).fill = HEAD
        self.ws.cell(row, 1, text).font = Font(name="Arial", size=10, bold=True, color="FFFFFF")

    def heads(self, row, values, start=2, fmt=None):
        for k, v in enumerate(values, start):
            cell = self.ws.cell(row, k, v)
            cell.font = Font(name="Arial", size=10, bold=True)
            cell.fill = SUB
            cell.alignment = Alignment(horizontal="right", wrap_text=True)
            if fmt:
                cell.number_format = fmt


BLUE = Font(name="Arial", size=10, color="0000FF")
A, W, D = "'Assumptions'!", "'WACC'!", "'DCF'!"
# Row of each assumption on the sheet: key, label, format, the scenario setting that moves it
ROWS = [("growth_start", "Growth, year 1", PCT, "growth"), ("terminal_growth", "Growth, long run", PCT, "terminal"),
        ("ebit_margin", "EBIT margin, year 1", PCT, "margin"), ("margin_long", "EBIT margin, long run", PCT, "margin"),
        ("capex_pct", "Capex / revenue, year 1", PCT, None), ("capex_long", "Capex / revenue, long run", PCT, None),
        ("da_pct", "D&A / revenue", PCT, None), ("nwc_pct", "Working capital / extra revenue", PCT, None),
        ("tax_rate", "Tax rate", PCT, None), ("add", "Added to WACC", "0.0%", "wacc")]


def _note(ws, ref, text):
    ws[ref].value = text
    ws[ref].font = Font(name="Arial", size=9, italic=True, color="7F7F7F")


def _choice(ws, ref, options):
    dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(ref)
    ws[ref].fill = KEY
    ws[ref].font = Font(name="Arial", size=10, bold=True, color="0000FF")


def _assumptions(wb, a, cfg):
    c, i = a["c"], a["inputs"]
    s = Sheet(wb.create_sheet("Assumptions"), other=12)
    ws, n = s.ws, i.years
    ws.column_dimensions["F"].width = ws.column_dimensions["H"].width = 30
    ws.column_dimensions["G"].width = 14
    s.band(1, f"{c.name}: play with the blue cells, everything else follows", max(8, n + 1))
    s.put("A4", "Scenario (pick from the list)", bold=True)
    s.put("B4", "Base")
    _choice(ws, "B4", ["Bear", "Base", "Bull"])
    s.put("D4", "DCF value", bold=True)
    s.put("E4", f"={D}B31", PX, key=True)
    s.put("F4", "Upside against the price", bold=True)
    s.put("G4", f"={D}B32", PCT, key=True)
    _note(ws, "A5", "What does the price need? Data, What-If Analysis, Goal Seek: set G4 to 0 by changing D7.")
    s.heads(6, ["In use", "Bear", "Base", "Bull", "Own past", "Competitors", "Base set by"])
    s.put("A6", "Assumption", bold=True)
    told = {row[0]: row for row in a["assumptions"]}
    match = {"growth_start": "Growth, year 1", "terminal_growth": "Terminal growth", "ebit_margin": "EBIT margin", "margin_long": "EBIT margin, long run",
             "capex_pct": "Capex / revenue", "capex_long": "Capex, long run", "tax_rate": "Tax rate"}
    for r, (key, label, fmt, move) in enumerate(ROWS, 7):
        s.put(f"A{r}", label)
        s.put(f"B{r}", f'=IF($B$4="Bear",C{r},IF($B$4="Bull",E{r},D{r}))', fmt, key=True)
        base = 0.0 if key == "add" else float(getattr(i, key))
        for col, name in (("C", "bear"), ("D", None), ("E", "bull")):
            shift = cfg["scenarios"].get(name, {}).get(move, 0) if name and move else 0
            s.put(f"{col}{r}", base + shift, fmt)
        row = told.get(match.get(key, ""))
        _note(ws, f"F{r}", row[2] if row else "")
        _note(ws, f"G{r}", row[3] if row else "")
        _note(ws, f"H{r}", row[4] if row else "strategy.toml" if key == "add" else "Yahoo Finance accounts")
    s.band(18, f"Facts, {c.fin_ccy} m unless stated", max(8, n + 1))
    f, ov = c.f, c.overrides
    for r, (key, label, value, fmt, src) in enumerate([
        ("price", f"Share price, {c.quote_ccy}", c.price, PX, "Yahoo Finance"), (None, f"{c.quote_ccy} per 1 {c.fin_ccy}", c.per_unit, "0.0000", "Yahoo Finance"),
        ("shares", "Shares, m", c.shares / 1e6, "#,##0.0", "Market cap / price"), (None, "Revenue, base year", i.revenue / 1e6, MLN, "Last twelve months"),
        ("debt", "Debt, book value, with leases", c.debt / 1e6, MLN, "Latest balance sheet"), ("cash", "Cash and short-term investments", c.cash / 1e6, MLN, "Latest balance sheet"),
        ("minority", "Minorities", c.minority / 1e6, MLN, f"FY{c.years[-1]}"), ("preferred", "Preferred shares", c.preferred / 1e6, MLN, f"FY{c.years[-1]}"),
        (None, "EBIT, last year", i.cap["ebit"] / 1e6, MLN, f"FY{c.years[-1]}"), (None, "Interest, last year", i.cap["interest"] / 1e6, MLN, f"FY{c.years[-1]}"),
        (None, "Preferred dividends, last year", i.cap["pref_paid"] / 1e6, MLN, f"FY{c.years[-1]}"),
        (None, "Debt in the same accounts as the interest", i.cap["debt_accounts"] / 1e6, MLN, "The latest figure above can include more leases")], 19):
        s.put(f"A{r}", label)
        s.put(f"B{r}", float(value), fmt, source="Your override file" if key in ov else src)
    s.band(31, "Year by year. The path is a straight line. Type over any year to set your own.", max(8, n + 1))
    s.put("A32", "Year", bold=True)
    s.heads(32, list(range(1, n + 1)))
    for r, (label, first, last) in enumerate([("Revenue growth", 7, 8), ("EBIT margin", 9, 10), ("Capex / revenue", 11, 12), ("D&A / revenue", 13, 13),
                                              ("Working capital / extra revenue", 14, 14), ("Tax rate", 15, 15)], 33):
        s.put(f"A{r}", label)
        for k in range(2, n + 2):
            q = L(k)
            s.put(f"{q}{r}", f"=$B${first}" if first == last else f"=$B${first}+($B${last}-$B${first})*({q}$32-1)/({n}-1)", PCT)
    ws.freeze_panes = "B7"


def _wacc(wb, a, cfg):
    c, w, v, ov = a["c"], a["inputs"].cap, cfg["valuation"], a["c"].overrides
    s = Sheet(wb.create_sheet("WACC"), other=14)
    ws, lo, hi = s.ws, *v["beta_range"]
    m, table, peers = c.fin_ccy, cfg["credit"]["spreads"], a["peer_beta"]
    end = 4 + len(table)
    s.band(1, f"{c.name}: cost of capital at market values, {m} m", 13)
    s.band(3, "Cost of equity (CAPM)", 7)
    raw, young = a["raw_beta"], c.kind in ("growth", "unprofitable")
    fixed = "beta" in ov
    for r, label, value, fmt, note in [
        (4, "Risk-free rate", float(w["rf"]), "0.00%", f"10-year government bond in {m}, {cfg['rates']['as_of']:%d %b %Y}"),
        (5, "Equity risk premium", float(w["erp"]), "0.00%", "Damodaran, implied. See strategy.toml"),
        (6, "Beta from prices", None if raw != raw else float(raw), "0.00", f"Two years of weekly returns against {a['benchmark']}"),
        (7, "Adjusted beta", float(ov["beta"]) if fixed else f"=IF(ISNUMBER(B6),MIN({hi},MAX({lo},0.67*B6+0.33)),1)", "0.00",
         "Your override file" if fixed else "One third towards 1 (Blume), kept in the range of strategy.toml"),
        (8, "Young company, average with 1?", "yes" if young and not fixed else "no", None, "A company that matures loses its extra risk"),
        (9, "Own beta", '=IF(B8="yes",(MAX(1,B7)+1)/2,B7)', "0.00", None),
        (10, "Peers' beta with this company's debt", None if not peers else f"=B{53 + len(peers['rows'])}", "0.00", "See the table below" if peers else "Needs two peers"),
        (11, "Which beta?", "Own", None, "Pick Own or Peers"),
        (12, "Beta in use", '=IF(AND(B11="Peers",ISNUMBER(B10)),B10,B9)', "0.00", None),
        (13, "Extra premium", float(w["premium"]), "0.00%", "Size or country, zero unless you have a reason"),
        (14, "Cost of equity", "=B4+B12*B5+B13", "0.00%", "Risk-free + beta x premium + extra")]:
        s.put(f"A{r}", label)
        s.put(f"B{r}", value, fmt, key=r == 14, source=note)
    _choice(ws, "B8", ["yes", "no"])
    _choice(ws, "B11", ["Own", "Peers"])
    s.band(16, "Cost of debt", 7)
    for r, label, value, fmt, note in [
        (17, "EBIT", f"={A}B27", MLN, None), (18, "Interest", f"={A}B28", MLN, None),
        (19, "Interest cover", "=IF(B18>0,B17/B18,4)", X, "EBIT / interest. 4x is assumed when there is no interest figure"),
        (20, "Rating that fits", f"=LOOKUP(B19,$J$5:$J${end},$K$5:$K${end})", None, "From the table on the right"),
        (21, "Spread", f"=LOOKUP(B19,$J$5:$J${end},$L$5:$L${end})", "0.00%", None),
        (22, "Cost of debt from rating", f"=B4+MIN(B21,{cfg['credit'].get('max_spread', 0.10)})", "0.00%", "What it would pay on new debt"),
        (23, "Interest paid on current debt", f'=IF(AND({A}B30>0,B18>0),B18/{A}B30,"none")', "0.00%", "On the debt in the annual accounts, only for comparison"),
        (24, "Yield on its bonds, if you know it", None if "kd" not in ov else float(ov["kd"]), "0.00%", "Type it here. It replaces the rating"),
        (25, "Cost of debt in use, before tax", "=IF(ISNUMBER(B24),B24,B22)", "0.00%", None), (26, "Tax rate", f"=IF(B17>0,{A}B15,0)", PCT, "Zero for a loss-maker, which has no profit to deduct interest from"),
        (27, "Cost of debt after tax", "=B25*(1-B26)", "0.00%", "Interest is deductible")]:
        s.put(f"A{r}", label)
        s.put(f"B{r}", value, fmt, key=r == 27, source=note)
    ws["B24"].fill = SUB
    s.band(29, "Preferred shares", 7)
    s.put("A30", "Value")
    s.put("B30", f"={A}B26", MLN, source="Balance sheet. Use the market value if they are listed")
    s.put("A31", "Dividends")
    s.put("B31", f"={A}B29", MLN)
    s.put("A32", "Cost of preferred")
    s.put("B32", "=IF(AND(B30>0,B31>0),MIN(B14,B31/B30),B25+1%)", "0.00%", key=True, source="Dividend / value, otherwise cost of debt + 1 point")
    s.band(34, "Weights at market value", 7)
    s.heads(35, ["Book value", "Market value", "Weight", "Cost", "Contribution"])
    s.put("A36", "Common equity")
    s.put("B36", float(c.book[-1]) / 1e6, MLN)
    s.put("C36", f"={A}B19/{A}B20*{A}B21", MLN)
    s.put("A37", "Debt")
    s.put("B37", f"={A}B23", MLN)
    s.put("C37", "=IF(B37<=0,0,IF(NOT(ISNUMBER(B23)),B37,MIN(1.2*B37,MAX(0.6*B37,B23*B37*(1-(1+B25)^-B41)/B25+B37/(1+B25)^B41))))", MLN)
    s.put("A38", "Preferred shares")
    s.put("B38", "=B30", MLN)
    s.put("C38", "=B30", MLN)
    for r, cost in ((36, "=B14"), (37, "=B27"), (38, "=B32")):
        s.put(f"D{r}", f"=C{r}/$C$39", PCT)
        s.put(f"E{r}", cost, "0.00%")
        s.put(f"F{r}", f"=D{r}*E{r}", "0.00%")
    s.put("A39", "Total", bold=True)
    for q, fmt in (("B", MLN), ("C", MLN), ("D", PCT), ("F", "0.00%")):
        s.put(f"{q}39", f"=SUM({q}36:{q}38)", fmt, bold=True)
    for r, label, value, fmt, note in [
        (41, "Average maturity of the debt, years", float(w["maturity"]), "0.0", "Used to price the debt as one bond. The annual report has the real figure"),
        (42, "WACC from the formula", "=F39", "0.00%", None), (43, "Floor", float(w["floor"]), "0.00%", "strategy.toml"),
        (44, "Your own WACC (empty = formula)", None if "wacc" not in ov else float(ov["wacc"]), "0.00%", "Type it here to overrule everything"),
        (45, "Scenario", f"={A}B16", "0.00%", "Added in bear and bull"),
        (46, "WACC in use", "=IF(ISNUMBER(B44),B44,MAX(B43,B42))+B45", "0.00%", None)]:
        s.put(f"A{r}", label)
        s.put(f"B{r}", value, fmt, key=r == 46, source=note)
    ws["B44"].fill = SUB
    if peers:
        s.band(49, "Peers' beta without their debt", 7)
        s.heads(50, ["Beta", "Debt", "Market cap", "Without debt"])
        for r, p in enumerate(peers["rows"], 51):
            s.put(f"A{r}", p["name"])
            s.put(f"B{r}", float(p["beta"]), "0.00")
            s.put(f"C{r}", float(p["debt"]) / 1e6, MLN)
            s.put(f"D{r}", float(p["mcap"]) / 1e6, MLN)
            s.put(f"E{r}", f"=B{r}/(1+(1-$B$26)*C{r}/D{r})", "0.00")
        last = 50 + len(peers["rows"])
        s.put(f"A{last + 2}", "Median without debt")
        s.put(f"B{last + 2}", f"=MEDIAN(E51:E{last})", "0.00")
        s.put(f"A{last + 3}", "With this company's debt")
        s.put(f"B{last + 3}", f"=B{last + 2}*(1+(1-B26)*{A}B23/C36)", "0.00", key=True)
        _note(ws, f"A{last + 4}", "Each peer's debt and market cap are in its own reporting currency, m.")
    for k, t in enumerate(["Cover from", "Rating", "Spread"], 10):
        s.heads(4, [t], k)
    for r, (cover, grade, spread) in enumerate(table, 5):
        s.put(f"J{r}", float(cover), "#,##0.00")
        s.put(f"K{r}", grade)
        s.put(f"L{r}", float(spread), "0.00%")
    _note(ws, f"J{end + 1}", "Damodaran, large non-financial companies, January 2026")


def _dcf(wb, a, cfg):
    c, i, v = a["c"], a["inputs"], cfg["valuation"]
    s = Sheet(wb.create_sheet("DCF"))
    n = i.years
    end, wide = L(n + 2), max(8, n + 2)
    s.band(1, f"{c.name} ({c.ticker}): DCF, {c.fin_ccy} m unless stated", wide)
    s.put("A2", f'="Scenario: "&{A}B4&". Change inputs on the sheets Assumptions and WACC."')
    s.put("A3", "Year", bold=True)
    s.heads(3, list(range(0, n + 1)))
    for r, t in enumerate(["Growth", "Revenue", "EBIT margin", "EBIT", "Tax", "D&A", "Capex", "Working capital", "Free cash flow",
                           "Discount period, mid-year", "Discount factor", "Present value"], 4):
        s.put(f"A{r}", t, bold=t == "Free cash flow")
    s.put("B5", f"={A}B22", MLN)
    for k in range(3, n + 3):
        q, p, y = L(k), L(k - 1), L(k - 1)  # y: the column of the same year on Assumptions
        for r, formula, fmt in [
            (4, f"={A}{y}33", PCT), (5, f"={p}5*(1+{q}4)", MLN), (6, f"={A}{y}34", PCT), (7, f"={q}5*{q}6", MLN),
            (8, f"=-MAX(0,{q}7)*{A}{y}38", MLN), (9, f"={q}5*{A}{y}36", MLN), (10, f"=-{q}5*{A}{y}35", MLN),
            (11, f"=-({q}5-{p}5)*{A}{y}37", MLN), (12, f"=SUM({q}7:{q}11)", MLN), (13, f"={q}3-0.5", "0.0"),
            (14, f"=1/(1+$B$19)^{q}13", "0.000"), (15, f"={q}12*{q}14", MLN)]:
            s.put(f"{q}{r}", formula, fmt, bold=r == 12)
    z = L(n + 1)  # last year on Assumptions
    s.band(17, "Terminal value and bridge to share price", wide)
    fcf = (f"({end}5*(1+{{g}})*(({A}${z}$34+{A}${z}$36-$B$20)*(1-{A}${z}$38)+$B$20-{A}${z}$35)-{end}5*{{g}}*{A}${z}$37)").replace(f"{end}5", f"${end}$5")
    for r, (label, formula, fmt) in enumerate([
        ("Long-run growth", f"={A}B8", PCT), ("WACC", f"={W}B46", "0.00%"), ("Terminal D&A, capped at capex", f"=MIN({A}{z}36,{A}{z}35)", PCT),
        ("Terminal free cash flow", "=" + fcf.format(g="$B$18"), MLN), ("Terminal value", "=B21/(B19-B18)", MLN),
        ("Present value of terminal value", f"=B22*{end}14", MLN), ("Present value of cash flows", f"=SUM(C15:{end}15)", MLN),
        ("Enterprise value", "=B23+B24", MLN), ("Less debt", f"=-{A}B23", MLN), ("Plus cash", f"={A}B24", MLN), ("Less minorities", f"=-{A}B25", MLN),
        ("Less preferred shares", f"=-{A}B26", MLN), ("Equity value", "=SUM(B25:B29)", MLN),
        (f"Value per share, {c.quote_ccy}", f"=B30/{A}B21*{A}B20", PX), ("Upside", f"=B31/{A}B19-1", PCT),
        ("Terminal value, % of enterprise value", "=B23/B25", PCT), ("Implied exit EV/EBITDA", f"=B22*(1+B19)^0.5/({end}7+{end}9)", X),
        ("Terminal value, % of equity value", '=IF(B30>0,B23/B30,"n/a")', PCT)], 18):
        s.put(f"A{r}", label)
        s.put(f"B{r}", formula, fmt, key=label.startswith("Value per share"))
    s.band(36, f"Value per share, {c.quote_ccy}: WACC down, long-run growth across. The yearly path stays the same.", wide)
    for k in range(5):
        s.heads(37, [f"=$B$18+({k - 2})*{v['growth_step']}"], 2 + k, PCT)
        s.put(f"A{38 + k}", f"=$B$19+({k - 2})*{v['wacc_step']}", "0.00%", bold=True)
    for r in range(38, 43):
        for k in range(2, 7):
            w, g = f"$A{r}", f"{L(k)}$37"
            pv = f"SUMPRODUCT($C$12:${end}$12/(1+{w})^$C$13:${end}$13)"
            s.put(f"{L(k)}{r}", f'=IF({w}>{g},({pv}+{fcf.format(g=g)}/({w}-{g})/(1+{w})^${end}$13+SUM($B$26:$B$29))/{A}$B$21*{A}$B$20,"n/a")',
                  PX, key=(r, k) == (40, 4))


def _history(wb, a):
    c, f = a["c"], a["c"].f
    s = Sheet(wb.create_sheet("History"))
    n = len(c.years)
    s.band(1, f"{c.name}: accounts, {c.fin_ccy} m. Yahoo Finance, check against the annual report", n + 1)
    s.heads(2, c.years)
    names = [("revenue", "Revenue"), ("gross_profit", "Gross profit"), ("ebit", "EBIT"), ("da", "D&A"), ("interest", "Interest"), ("tax", "Tax"),
             ("net_income", "Net income"), ("cfo", "Cash from operations"), ("capex", "Capex"), ("dividends", "Dividends"), ("buybacks", "Buybacks"),
             ("cash", "Cash"), ("debt", "Debt"), ("equity", "Equity"), ("preferred", "Preferred shares"), ("minority", "Minorities"), ("assets", "Total assets"), ("current_assets", "Current assets"),
             ("current_liabilities", "Current liabilities"), ("receivables", "Receivables"), ("inventory", "Inventory"), ("payables", "Payables"), ("cost", "Cost of revenue")]
    row = {}
    for r, (key, label) in enumerate(names, 3):
        row[key] = r
        s.put(f"A{r}", label)
        for k in range(n):
            x = f[key][k]
            if x == x:
                s.put(f"{L(k + 2)}{r}", float(x) / 1e6, MLN)
    top = 4 + len(names)
    s.band(top, "Ratios", n + 1)
    for r, (label, num, den) in enumerate([("Gross margin", "gross_profit", "revenue"), ("EBIT margin", "ebit", "revenue"), ("D&A / revenue", "da", "revenue"),
                                           ("Capex / revenue", "capex", "revenue"), ("Return on equity", "net_income", "equity"),
                                           ("DuPont: net margin", "net_income", "revenue"), ("DuPont: asset turnover", "revenue", "assets"),
                                           ("DuPont: equity multiplier", "assets", "equity"), ("Current ratio", "current_assets", "current_liabilities"),
                                           ("Dividends / net income", "dividends", "net_income"), ("Interest / debt", "interest", "debt")], top + 1):
        s.put(f"A{r}", label)
        for k in range(n):
            q = L(k + 2)
            s.put(f"{q}{r}", f'=IFERROR({q}{row[num]}/{q}{row[den]},"")', "0.00" if "turnover" in label or "multiplier" in label or "ratio" in label else PCT)
    top = r - 7
    s.put(f"A{top + 10}", "Cash cycle, days")
    for k in range(n):
        q = L(k + 2)
        s.put(f"{q}{top + 10}", f'=IFERROR(365*{q}{row["receivables"]}/{q}3+365*N({q}{row["inventory"]})/{q}{row["cost"]}-365*{q}{row["payables"]}/{q}{row["cost"]},"")', "0")
    s.put(f"A{top + 8}", "Revenue growth")
    s.put(f"A{top + 9}", "Free cash flow / net income")
    for k in range(n):
        q = L(k + 2)
        if k:
            s.put(f"{q}{top + 8}", f'=IFERROR({q}3/{L(k + 1)}3-1,"")', PCT)
        s.put(f"{q}{top + 9}", f'=IFERROR(({q}{row["cfo"]}-{q}{row["capex"]})/{q}{row["net_income"]},"")', PCT)


def _ranges(wb, a, cfg, pictures):
    s = Sheet(wb.create_sheet("Ranges"))
    ws, c, r = s.ws, a["c"], 3
    s.band(1, f"{c.name}: value and price as ranges, {c.quote_ccy} per share")
    if a["weighted"] is not None:
        s.heads(r, ["Bear", "Base", "Bull", "Weighted"])
        s.put(f"A{r}", "DCF by scenario, change the chances", bold=True)
        s.put(f"A{r + 1}", "Value when the report was made")
        s.put(f"A{r + 2}", "Chance")
        for k, name in zip("BCD", ("bear", "base", "bull")):
            s.put(f"{k}{r + 1}", float(max(0, a["scenarios"][name])), PX)
            s.put(f"{k}{r + 2}", float(cfg["probabilities"][name]), "0%")
        s.put(f"E{r + 1}", f"=SUMPRODUCT(B{r + 1}:D{r + 1},B{r + 2}:D{r + 2})/E{r + 2}", PX, key=True)
        s.put(f"E{r + 2}", f"=SUM(B{r + 2}:D{r + 2})", "0%")
        r += 4
    if a["simulation"]:
        s.put(f"A{r}", f"Fair value, {a['simulation']['runs']:,} simulations", bold=True)
        s.heads(r, ["10% low", "25%", "Middle", "75%", "10% high"])
        names = {"dcf": "DCF", "payout": "Payout model", "peers": "Peers", "blend": "All methods"}
        for k, v in a["simulation"]["table"].items():
            r += 1
            s.put(f"A{r}", names[k], bold=k == "blend")
            for q, x in zip("BCDEF", v):
                s.put(f"{q}{r}", float(x), PX)
        r += 2
    if a["range"]:
        s.put(f"A{r}", "Likely trading range", bold=True)
        s.heads(r, ["10% low", "25%", "Middle", "75%", "10% high"])
        for d, label in HORIZONS.items():
            r += 1
            s.put(f"A{r}", label)
            for q, x in zip("BCDEF", a["range"]["bands"][d][1:6]):
                s.put(f"{q}{r}", float(x), PX)
        r += 2
    if a["range_test"]:
        s.put(f"A{r}", "Did it work before?", bold=True)
        s.heads(r, ["Tests", "Inside 80%", "Inside 50%", "Simple, 80%", "Better by"])
        for d, v in a["range_test"].items():
            r += 1
            s.put(f"A{r}", HORIZONS[d])
            for q, x, fmt in (("B", v["tests"], "0"), ("C", v["in80"], PCT), ("D", v["in50"], PCT), ("E", v["naive80"], PCT), ("F", v["better"], PCT)):
                s.put(f"{q}{r}", x if fmt == "0" else float(x), fmt)
        r += 2
    _note(ws, f"A{r}", "The simulated ranges are a snapshot. They do not follow changes on the other sheets.")
    r += 2
    if pictures:
        from openpyxl.drawing.image import Image
        for path in pictures:
            im = Image(str(path))
            im.width, im.height = 720, int(720 * im.height / im.width)
            ws.add_image(im, f"A{r}")
            r += im.height // 20 + 2


def _checks(wb, a):
    s = Sheet(wb.create_sheet("Checks"), first=52, other=16)
    s.ws.column_dimensions["B"].width = 34
    s.band(1, "Checks", 4)
    r = 3
    if a["dcf"]:
        best = float(np.nanmax(a["c"].f["ebit"] / a["c"].f["revenue"]))
        s.put("A2", "Live: these follow your changes", bold=True)
        for label, value, fmt, test in [
            ("Capital weights add up to 100%", f"={W}D39", PCT, "ABS({x}-1)<0.0001"), ("WACC minus long-run growth, at least 3 points", f"={D}B19-{D}B18", PCT, "{x}>=0.03"),
            ("Long-run growth minus risk-free rate, not above zero", f"={D}B18-{W}B4", PCT, "{x}<=0"), ("Terminal value, under 80% of the DCF", f"={D}B33", PCT, "AND({x}>0,{x}<0.8)"),
            (f"Long-run margin, not above the best year ({best:.1%})", f"={A}B10", PCT, f"{{x}}<={best + 0.005!r}"),
            ("Long-run capex / D&A, about 1 or more", f"={A}B12/{A}B13", '0.00"x"', "{x}>=0.95"),
            ("Middle of the grid minus the model, zero", f"=ROUND({D}D40-{D}B31,6)", "0.00", "{x}=0"),
            ("Cost of debt minus interest paid, under 3 points", f'=IF(ISNUMBER({W}B23),{W}B25-{W}B23,0)', PCT, "ABS({x})<0.03")]:
            s.put(f"A{r}", label)
            s.put(f"B{r}", value, fmt)
            s.put(f"C{r}", f'=IF({test.format(x=f"B{r}")},"fine","look")', bold=True)
            r += 1
        r += 1
    s.put(f"A{r}", "When the report was made", bold=True)
    for label, text, ok in a["model_checks"]:
        r += 1
        s.put(f"A{r}", label)
        s.put(f"B{r}", text)
        s.put(f"C{r}", {True: "fine", False: "look", None: "not tested"}[ok], bold=True)


def _comps(wb, a):
    c, cm = a["c"], a["comps"]
    s = Sheet(wb.create_sheet("Peers"))
    s.band(1, f"Peer multiples, trailing. Implied values in {c.quote_ccy} per share")
    s.put("A2", "Company", bold=True)
    cols = [("ev_ebitda", "EV/EBITDA"), ("pe", "P/E"), ("pb", "P/B"), ("pffo", "P/FFO") if c.kind == "property" else ("ev_sales", "EV/Sales")]
    s.heads(2, [t for _, t in cols])
    rows = cm["rows"]
    for r, p in enumerate(rows, 3):
        s.put(f"A{r}", p["name"])
        for k, (key, _) in enumerate(cols, 2):
            s.put(f"{L(k)}{r}", None if p[key] != p[key] else "left out" if key in p["unused"] else float(p[key]), X)
    r = 3 + len(rows)
    for k, t in enumerate(["Median", c.name, f"Own EBITDA, profit, book, {'FFO' if c.kind == 'property' else 'sales'}, {c.fin_ccy} m",
                           "Net debt, minorities, preferred", "Implied value per share", "Used"]):
        s.put(f"A{r + k}", t, bold=k in (0, 4))
    used = []
    for k, (key, _) in enumerate(cols, 2):
        q, own, base = L(k), cm["own"][key], cm["base"][key]
        if not any(p[key] == p[key] and key not in p["unused"] for p in rows):
            continue
        s.put(f"{q}{r}", f"=MEDIAN({q}3:{q}{r - 1})", X, bold=True)
        s.put(f"{q}{r + 1}", None if own != own else float(own), X)
        if base > 0:
            s.put(f"{q}{r + 2}", float(base) / 1e6, MLN)
            s.put(f"{q}{r + 3}", float(c.claims) / 1e6 if key.startswith("ev_") else 0, MLN)
            s.put(f"{q}{r + 4}", f"=({q}{r}*{q}{r + 2}-{q}{r + 3})/{float(c.shares / 1e6)!r}*{float(c.per_unit)!r}", PX, bold=True)
        s.put(f"{q}{r + 5}", "yes" if key in cm["implied"] else "no")
        if key in cm["implied"]:
            used.append(f"{q}{r + 4}")
    if not used:
        return None
    s.put(f"A{r + 6}", "Peer value per share", bold=True)
    s.put(f"B{r + 6}", f"=AVERAGE({','.join(used)})", PX, key=True)
    return f"'Peers'!B{r + 6}"


def _ddm(wb, a):
    x, c = a["ddm"], a["c"]
    s = Sheet(wb.create_sheet("DDM"))
    n = len(x["growth"])
    end = L(n + 1)
    s.band(1, f"{c.name}: dividend discount model, {x['stages']}, {c.fin_ccy} m", max(8, n + 1))
    s.band(3, "Inputs", max(8, n + 1))
    for r, (label, value, fmt, note) in enumerate([
        ("Profit, last twelve months", x["base"] / 1e6, MLN, "Yahoo Finance"), ("Growth now", x["g0"], PCT, "Average of past growth and what kept profit can fund"),
        ("Growth, long run", x["tg"], PCT, "strategy.toml"), ("Share of profit returned now", x["now"], PCT, "Dividends and buybacks"),
        ("Return on equity, long run", x["stable_roe"], PCT, "Between today's ROE and the cost of equity"), ("Cost of equity", x["ke"], "0.00%", "Same as in the other models"),
        ("Shares, m", c.shares / 1e6, "#,##0.0", None), (f"{c.quote_ccy} per 1 {c.fin_ccy}", c.per_unit, "0.0000", None),
        ("Share returned, long run", "=MIN(1,MAX(0.1,1-B6/B8))", PCT, "1 - growth / ROE")], 4):
        s.put(f"A{r}", label)
        s.put(f"B{r}", value if isinstance(value, str) else float(value), fmt, source=note)
    last = "B4"
    if n:
        s.put("A15", "Year", bold=True)
        s.heads(15, list(range(1, n + 1)))
        for r, t in enumerate(["Growth", "Profit", "Share returned", "Returned to shareholders", "Present value"], 16):
            s.put(f"A{r}", t)
        for k in range(1, n + 1):
            q, before = L(k + 1), "$B$4" if k == 1 else f"{L(k)}17"
            step = max(0, k - x["high"]) / (x["fade"] + 1)
            s.put(f"{q}16", f"=$B$5+($B$6-$B$5)*{step!r}", PCT)
            s.put(f"{q}17", f"={before}*(1+{q}16)", MLN)
            s.put(f"{q}18", f"=$B$7+($B$12-$B$7)*{step!r}", PCT)
            s.put(f"{q}19", f"={q}17*{q}18", MLN)
            s.put(f"{q}20", f"={q}19/(1+$B$9)^{q}15", MLN)
        last = f"{end}17"
    for r, (label, formula, fmt) in enumerate([
        ("Terminal value", f"={last}*(1+B6)*B12/(B9-B6)", MLN), ("Present value of terminal value", f"=B22/(1+B9)^{n}", MLN),
        ("Equity value", f"=SUM(B20:{end}20)+B23" if n else "=B23", MLN), (f"Value per share, {c.quote_ccy}", "=B24/B10*B11", PX),
        ("Terminal value, % of equity value", "=B23/B24", PCT)], 22):
        s.put(f"A{r}", label)
        s.put(f"B{r}", formula, fmt, key=r == 25)
    return "'DDM'!B25"


def _payout(wb, a):
    p, c = a["payout"], a["c"]
    s = Sheet(wb.create_sheet("Payout"))
    s.band(1, f"{c.name}: value of what shareholders can be paid, {c.fin_ccy} m")
    s.band(3, "Inputs")
    plain = p["roe"] is None
    for r, (label, value, fmt, note) in enumerate([
        ("Dividends, last year" if plain else "Profit, last twelve months", float(p["base"]) / 1e6, MLN, "Yahoo Finance"),
        ("Return on equity", None if plain else p["roe"], PCT, "Not used" if plain else "3-year median, capped"),
        ("Growth, year 1", p["g0"], PCT, "Past growth, capped"), ("Growth, long run", p["tg"], PCT, "strategy.toml"),
        ("Risk-free rate", p["rf"], "0.00%", "strategy.toml"), ("Equity risk premium", p["erp"], "0.00%", "strategy.toml"),
        ("Beta", p["beta"], "0.00", "Weekly, two years"), ("Cost of equity floor", p["floor"], PCT, "strategy.toml"),
        ("Shares, m", float(c.shares) / 1e6, "#,##0.0", "Market cap / price"),
        (f"{c.quote_ccy} per 1 {c.fin_ccy}", float(c.per_unit), "0.0000", "Yahoo Finance"),
        ("Cost of equity", "=MAX(B11,B8+B10*B9)", "0.00%", None)], 4):
        s.put(f"A{r}", label)
        s.put(f"B{r}", None if value is None else value if isinstance(value, str) else float(value), fmt, source=note)
    n = len(p["path"])
    end = L(n + 1)
    s.band(16, "Forecast", n + 1)
    s.put("A17", "Year", bold=True)
    s.heads(17, list(range(1, n + 1)))
    for r, t in enumerate(["Growth", "Dividends" if plain else "Profit", "Share paid out", "Paid to shareholders", "Present value"], 18):
        s.put(f"A{r}", t)
    for k in range(2, n + 2):
        q, before = L(k), "$B$4" if k == 2 else f"{L(k - 1)}19"
        for r, formula, fmt in [(18, f"=$B$6+($B$7-$B$6)*({q}17-1)/({n}-1)", PCT), (19, f"={before}*(1+{q}18)", MLN),
                                (20, "=1" if plain else f"=MAX(0,MIN(1,1-{q}18/$B$5))", PCT), (21, f"={q}19*{q}20", MLN),
                                (22, f"={q}21/(1+$B$14)^({q}17-0.5)", MLN)]:
            s.put(f"{q}{r}", formula, fmt)
    for r, (label, formula, fmt) in enumerate([
        ("Terminal value", f"={end}19*(1+B7)*{'1' if plain else '(1-B7/B5)'}/(B14-B7)", MLN),
        ("Present value of terminal value", f"=B24/(1+B14)^({n}-0.5)", MLN), ("Equity value", f"=SUM(B22:{end}22)+B25", MLN),
        (f"Value per share, {c.quote_ccy}", "=B26/B12*B13", PX), ("Terminal value, % of equity value", "=B25/B26", PCT)], 24):
        s.put(f"A{r}", label)
        s.put(f"B{r}", formula, fmt, key=r == 27)
    return "'Payout'!B27"


def _lbo(wb, a, cfg):
    x, c, i = a["lbo"], a["c"], a["inputs"]
    s = Sheet(wb.create_sheet("LBO"))
    n = x["years"]
    end = L(2 + n)
    s.band(1, f"{c.name}: paper LBO, {c.fin_ccy} m")
    s.band(3, "Deal")
    for r, (label, value, fmt, note) in enumerate([
        ("Market cap", f"={W}C36", MLN, None), ("Net debt, minorities, preferred", f"={A}B23-{A}B24+{A}B25+{A}B26", MLN, None),
        ("Trailing revenue", c.ttm["revenue"] / 1e6, MLN, "Yahoo Finance"),
        ("Trailing EBITDA", c.ttm["ebitda"] / 1e6, MLN, "Yahoo Finance"),
        ("Premium", x["premium"], PCT, "strategy.toml"), ("New debt / EBITDA", cfg["lbo"]["leverage"], X, "strategy.toml"),
        ("Spread over risk-free", cfg["lbo"]["spread"], "0.00%", "strategy.toml"),
        ("Fees, % of enterprise value", cfg["lbo"]["fees"], PCT, "strategy.toml"),
        ("Exit multiple", float(x["exit_multiple"]), X, "strategy.toml, else today's multiple")], 4):
        s.put(f"A{r}", label)
        s.put(f"B{r}", value, fmt, source=note)
    s.band(14, "Sources and uses")
    for r, (label, formula, fmt) in enumerate([
        ("Purchase enterprise value", "=B4*(1+B8)+B5", MLN), ("Fees", "=B15*B11", MLN), ("Total uses", "=B15+B16", MLN),
        ("New debt", "=B9*B7", MLN), ("Sponsor equity", "=B17-B18", MLN), ("Equity, % of total", "=B19/B17", PCT),
        ("Entry EV/EBITDA", "=B15/B7", X), ("Interest rate", f"={W}B4+B10", "0.00%")], 15):
        s.put(f"A{r}", label)
        s.put(f"B{r}", formula, fmt)
    s.band(24, "Cash flow and debt", max(8, n + 2))
    s.put("A25", "Year", bold=True)
    s.heads(25, list(range(0, n + 1)))
    for r, t in zip(range(26, 37), ["Growth", "Revenue", "EBITDA", "D&A", "Interest on opening debt", "Tax", "Capex",
                                    "Working capital", "Cash for debt", "Net debt", "Net debt / EBITDA"]):
        s.put(f"A{r}", t, bold=t == "Cash for debt")
    for ref, formula, fmt in [("B27", "=B6", MLN), ("B28", "=B7", MLN), ("B35", "=B18", MLN), ("B36", "=B35/B28", X)]:
        s.put(ref, formula, fmt)
    for k in range(3, n + 3):
        q, p = L(k), L(k - 1)
        for r, formula, fmt in [
            (26, f"={D}{q}4" if k - 2 <= i.years else f"={A}$B$8", PCT), (27, f"={p}27*(1+{q}26)", MLN),
            (28, f"={q}27*$B$7/$B$6", MLN), (29, f"=-{q}27*{A}$B$13", MLN), (30, f"=-{p}35*$B$22", MLN),
            (31, f"=-MAX(0,{q}28+{q}29+{q}30)*{A}$B$15", MLN), (32, f"=-{q}27*{A}{p}35" if k - 2 <= i.years else f"=-{q}27*{A}$B$12", MLN),
            (33, f"=-({q}27-{p}27)*{A}$B$14", MLN), (34, f"={q}28+{q}30+{q}31+{q}32+{q}33", MLN),
            (35, f"={p}35-{q}34", MLN), (36, f"={q}35/{q}28", X)]:
            s.put(f"{q}{r}", formula, fmt, bold=r == 34)
    s.band(38, "Returns")
    for r, (label, formula, fmt) in enumerate([
        ("Exit enterprise value", f"={end}28*B12", MLN), ("Exit equity", f"=B39-{end}35", MLN),
        ("MOIC", "=B40/B19", '0.00"x"'), ("IRR", f"=IF(B41>0,B41^(1/{n})-1,-1)", PCT),
        ("Gain from EBITDA growth", f"=B21*({end}28-B28)", MLN), ("Gain from multiple", f"=(B12-B21)*{end}28", MLN),
        ("Gain from debt paydown", f"=B35-{end}35", MLN), ("Fees", "=-B16", MLN),
        ("Check: gains equal change in equity (0 = correct)", "=ROUND(SUM(B43:B46)-(B40-B19),4)", "0")], 39):
        s.put(f"A{r}", label)
        s.put(f"B{r}", formula, fmt, key=label in ("MOIC", "IRR"))


def write(a: dict, cfg: dict, path: Path, pictures: list | None = None) -> None:
    from .kinds import LABEL
    wb = Workbook()
    c = a["c"]
    s = Sheet(wb.active)
    s.ws.title = "Summary"
    refs = {}
    if a["dcf"]:
        _assumptions(wb, a, cfg)
        _wacc(wb, a, cfg)
        _dcf(wb, a, cfg)
        refs["dcf"] = "MAX(0,'DCF'!B31)"
    if a["payout"]:
        refs["payout"] = _payout(wb, a)
    if a["ddm"]:
        refs["ddm"] = _ddm(wb, a)
    if a["comps"]["rows"]:
        refs["peers"] = f"MAX(0,{_comps(wb, a)})"
    if a["lbo"] and a["dcf"]:
        _lbo(wb, a, cfg)
    _ranges(wb, a, cfg, pictures)
    _history(wb, a)
    _checks(wb, a)

    s.band(1, f"{c.name} ({c.ticker})")
    for r, (label, value, fmt) in enumerate([
        ("Type of company", LABEL[c.kind], None), ("Verdict when created", a["verdict"], None),
        ("Score when created", float(a["score"]["total"]), "0"), (f"Price, {c.quote_ccy}", f"={A}B19" if a["dcf"] else float(c.price), PX)], 3):
        s.put(f"A{r}", label)
        s.put(f"B{r}", value, fmt)
    s.heads(8, ["Per share", "Weight"])
    s.put("A8", "Method", bold=True)
    names = {"dcf": "DCF", "payout": "Payout model", "ddm": "Dividend discount model", "peers": "Peers"}
    r = 9
    for k in a["used"]:
        s.put(f"A{r}", names[k])
        s.put(f"B{r}", f"={refs[k]}", PX)
        s.put(f"C{r}", float(a["used"][k]), "0%")
        r += 1
    if r > 9:
        s.put(f"A{r}", "Fair value")
        s.put(f"B{r}", f"=SUMPRODUCT(B9:B{r - 1},C9:C{r - 1})/SUM(C9:C{r - 1})", PX, key=True)
        s.put(f"A{r + 1}", "Upside")
        s.put(f"B{r + 1}", f"=B{r}/B6-1", PCT, key=True)
        r += 2
    if a["lbo"] and a["dcf"]:
        for label, formula, fmt in [("LBO IRR", "='LBO'!B42", PCT), ("LBO MOIC", "='LBO'!B41", '0.00"x"')]:
            s.put(f"A{r}", label)
            s.put(f"B{r}", formula, fmt)
            r += 1
    s.band(r + 1, "Check before you rely on this")
    for k, note in enumerate(a["notes"] or ["Nothing flagged."], r + 2):
        s.put(f"A{k}", note)
    if a["dcf"]:
        s.put("D3", "Scenario in use", bold=True)
        s.put("E3", f"={A}B4", key=True)
        _note(s.ws, "D4", "Change it on the sheet Assumptions, cell B4.")
        s.put("D6", "WACC")
        s.put("E6", f"={W}B46", "0.00%")
        s.ws.column_dimensions["D"].width = 18
    wb.calculation.fullCalcOnLoad = True
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
