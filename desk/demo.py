"""Invented companies, shaped like Yahoo's answers. For the tests and for a first run without internet."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from .data import DataError
from .options import bs

FX = {"GBPEUR=X": 1.15, "USDGBP=X": 0.80, "USDEUR=X": 0.92}
#        name, sector, quote, fin, price, shares m, revenue m, growth, ebit%, da%, capex%, debt m, cash m, drift, shares traded a day
SPEC = {
    "ALPHA.AS": ("Alpha Instruments (invented)", "Industrials", "EUR", "EUR", 60, 100, 2400, .06, .18, .04, .045, 900, 400, .22, 900_000),
    "BRAVO.L": ("Bravo Consumer (invented)", "Consumer Defensive", "GBp", "USD", 1500, 500, 9000, .03, .15, .04, .04, 3500, 900, .05, 2_000_000),
    "CHARLIE.PA": ("Charlie Equipment (invented)", "Industrials", "EUR", "EUR", 40, 120, 2100, .04, .16, .05, .05, 1500, 200, .10, 600_000),
    "DELTA.MI": ("Delta Telecom (invented)", "Communication Services", "EUR", "EUR", 3, 900, 4000, -.02, .10, .18, .16, 9000, 500, -.25, 9_000_000),
    "ECHO.AS": ("Echo Bank (invented)", "Financial Services", "EUR", "EUR", 30, 400, 6000, .03, .35, .02, .02, 40000, 30000, .12, 1_500_000),
}


# Types that need a history of their own: revenue (m) and EBIT margin, oldest first, plus details that differ from the default.
MORE = {
    "FOX.AS": dict(name="Foxtrot Software (invented)", industry="Software - Application", price=90, shares=200, revenue=[500, 700, 1000, 1450],
                   margin=[-.05, .06, .15, .28], ttm=(1800, .34), cash=1500, debt=100, growth=.45, drift=.5, volume=2_000_000),
    "GOLF.AS": dict(name="Golf Biotools (invented)", industry="Medical Devices", price=12, shares=150, revenue=[80, 130, 210, 320],
                    margin=[-.9, -.6, -.4, -.25], ttm=(380, -.18), cash=600, debt=150, growth=.4, drift=-.1, volume=1_000_000),
    "HOTEL.AS": dict(name="Hotel Properties (invented)", sector="Real Estate", industry="REIT - Retail", price=50, shares=300,
                     revenue=[1500, 1560, 1620, 1700], margin=[.45, .45, .46, .46], da=.28, debt=7000, cash=200, paid=820, drift=.02,
                     volume=900_000, equity=1.0e4),
    "INDIA.AS": dict(name="India Foods (invented)", sector="Consumer Defensive", industry="Packaged Foods", price=40, shares=500,
                     revenue=[9000, 9200, 9500, 9700], margin=[.17, .17, .175, .17], debt=6000, cash=900, paid=760, drift=.04, volume=1_200_000),
    "JULIET.AS": dict(name="Juliet Chemicals (invented)", sector="Basic Materials", industry="Specialty Chemicals", price=45, shares=200,
                      revenue=[6000, 4500, 4800, 6500], margin=[.18, .03, .06, .20], debt=2000, cash=600, drift=.15, volume=1_000_000),
}


class Demo:
    def _noise(self, seed: int, n: int = 1300):
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
        market = np.random.default_rng(1).normal(0.0003, 0.008, n)
        return idx, market, np.random.default_rng(seed)

    def series(self, ticker: str) -> pd.Series:
        idx, mk, _ = self._noise(0)
        if ticker in FX:
            return pd.Series(FX[ticker], idx)
        if ticker in ("^STOXX", "^GSPC"):
            return pd.Series(100 * np.exp(np.cumsum(mk)), idx)
        raise DataError(f"{ticker}: not in the demo")

    def options(self, ticker: str, expiries: int, until=None) -> pd.DataFrame:
        """Alpha has options, priced at 25% volatility with dearer downside. The others have none."""
        if ticker != "ALPHA.AS":
            raise DataError(f"{ticker}: Yahoo has no options for it")
        rows, rng = [], np.random.default_rng(5)
        for days in (9, 30, 65)[:expiries]:
            for k in range(44, 78, 2):
                for kind in ("call", "put"):
                    p = bs(kind, 60, k, days / 365, 0.0322, 0.25 + 0.3 * max(0, 1 - k / 60))
                    oi = int(4000 * np.exp(-((k - 60) / 8) ** 2) * rng.uniform(.5, 1.5)) + 50
                    vol = 9000 if (days, k, kind) == (30, 54, "put") else int(oi * rng.uniform(0, .4))
                    rows.append(dict(expiry=str(date.today() + timedelta(days)), type=kind, strike=float(k), bid=p * .98,
                                     ask=p * 1.02, lastPrice=p, volume=vol, openInterest=oi))
        return pd.DataFrame(rows)

    def events(self, ticker: str) -> dict:
        t = date.today()
        return dict(filings=[], ratings=[], news=[dict(date=str(t), title="Invented headline", source="Demo", url="https://example.com")] if ticker == "ALPHA.AS" else [])

    def headlines(self, ticker, name, first, last) -> list[dict]:
        day = date.today() - timedelta(160)
        return [dict(date=str(day), title="Invented headline: large customer reviews its contract", source="Demo", url="https://example.com")] if ticker == "ALPHA.AS" and first <= day <= last else []

    def industry(self, key) -> list[tuple[str, str]]:
        return []

    def earnings(self, ticker: str) -> list[dict]:
        if ticker != "ALPHA.AS":
            return []
        t = date.today()
        out = [dict(date=str(t + timedelta(20)), estimate=1.0, actual=None)]
        return out + [dict(date=str(t - timedelta(71 + 91 * k)), estimate=1.0, actual=0.9 if k in (2, 5) else 1.1) for k in range(8)]

    def _prices(self, seed: int, price: float, drift: float, vol: float):
        idx, mk, rng = self._noise(seed)
        n = len(idx)
        own = rng.normal(0, 0.009, n)
        if seed == 10:  # Alpha: a miss, a beat and a rumour
            for days, shock in ((253, -0.09), (71, 0.07), (160, -0.055)):
                own[min(idx.searchsorted(pd.Timestamp(date.today() - timedelta(days))), n - 1)] = shock
        s = np.exp(np.cumsum(0.9 * (mk - mk.mean()) + own))
        s = s / np.linspace(1, s[-1], n) * np.exp(drift * (np.arange(n) - n + 1) / 252) * price
        wide = np.abs(rng.normal(0, 0.006, n)) + 0.002
        prices = pd.DataFrame({"Open": s, "High": s * (1 + wide), "Low": s * (1 - wide), "Close": s, "Adj Close": s,
                               "Volume": vol * rng.lognormal(0, 0.3, n)}, idx)
        return idx, prices

    def _typed(self, ticker: str) -> dict:
        d = MORE[ticker]
        idx, prices = self._prices(list(MORE).index(ticker) + 30, d["price"], d["drift"], d["volume"])
        cols = [pd.Timestamp(idx[-1].year - 1 - k, 12, 31) for k in range(4)]
        rev, margin = np.array(d["revenue"][::-1]) * 1e6, np.array(d["margin"][::-1])
        da, debt, cash = rev * d.get("da", .04), d["debt"] * 1e6, d["cash"] * 1e6
        interest = np.full(4, debt * .045)
        pre = rev * margin - interest
        tax = np.maximum(0, pre) * (0 if d.get("sector") == "Real Estate" else .24)
        paid = -np.array([d.get("paid", 0) * 1e6 / 1.03 ** k for k in range(4)])
        inc = pd.DataFrame([rev, rev * .5, rev * margin, pre, tax, pre - tax, interest], columns=cols, index=[
            "Total Revenue", "Gross Profit", "Operating Income", "Pretax Income", "Tax Provision", "Net Income Common Stockholders", "Interest Expense"])
        cfs = pd.DataFrame([da, -rev * d.get("da", .04), pre - tax + da, paid], columns=cols, index=[
            "Depreciation And Amortization", "Capital Expenditure", "Operating Cash Flow", "Cash Dividends Paid"])
        bal = pd.DataFrame([[debt] * 4, [cash] * 4, [d.get("equity", d["revenue"][-1] * .8) * 1e6] * 4, rev * 2, rev * .1], columns=cols, index=[
            "Total Debt", "Cash Cash Equivalents And Short Term Investments", "Stockholders Equity", "Total Assets", "Accounts Receivable"])
        t_rev, t_margin = d.get("ttm", (d["revenue"][-1], d["margin"][-1]))
        t_pre = t_rev * t_margin * 1e6 - interest[0]
        info = dict(longName=d["name"], sector=d.get("sector", "Technology"), industry=d["industry"], currency="EUR", financialCurrency="EUR",
                    currentPrice=d["price"], marketCap=d["price"] * d["shares"] * 1e6, sharesOutstanding=d["shares"] * 1e6, totalDebt=debt,
                    totalCash=cash, ebitda=t_rev * 1e6 * (t_margin + d.get("da", .04)), totalRevenue=t_rev * 1e6,
                    netIncomeToCommon=t_pre * (.76 if t_pre > 0 and d.get("sector") != "Real Estate" else 1), quoteType="EQUITY",
                    consensusGrowth=d.get("growth"))
        return dict(info=info, income=inc, balance=bal, cashflow=cfs, prices=prices)

    def raw(self, ticker: str) -> dict:
        if ticker in MORE:
            return self._typed(ticker)
        if ticker not in SPEC:
            raise DataError(f"{ticker}: not in the demo. Try {', '.join([*SPEC, *MORE])}")
        name, sector, quote, fin, price, sh, rev, g, em, da, cx, debt, cash, drift, vol = SPEC[ticker]
        idx, prices = self._prices(list(SPEC).index(ticker) + 10, price, drift, vol)
        cols = [pd.Timestamp(idx[-1].year - 1 - k, 12, 31) for k in range(4)]  # newest first, like Yahoo
        r = np.array([rev * 1e6 / (1 + g) ** k for k in range(4)])
        interest = np.full(4, debt * 1e6 * 0.04)
        pre = r * em - (0 if sector == "Financial Services" else interest)
        ni = pre * 0.75
        inc = pd.DataFrame([r, r * (em + .25), r * em, pre, pre * .25, ni, interest], columns=cols, index=[
            "Total Revenue", "Gross Profit", "Operating Income", "Pretax Income", "Tax Provision",
            "Net Income Common Stockholders", "Interest Expense"])
        if ticker == "CHARLIE.PA":
            inc.loc["Preferred Stock Dividends"] = 7.8e6
        cfs = pd.DataFrame([r * da, -r * cx, ni + r * da], columns=cols, index=[
            "Depreciation And Amortization", "Capital Expenditure", "Operating Cash Flow"])
        bal = pd.DataFrame([[debt * 1e6] * 4, [cash * 1e6] * 4, r * .7, r * .15, r * .10, r * .12, r * .01, r * (8 if sector == "Financial Services" else 1.5),
                            r * (7.29 if sector == "Financial Services" else .79),
                            [120e6 if ticker == "CHARLIE.PA" else 0.] * 4], columns=cols, index=[
            "Total Debt", "Cash Cash Equivalents And Short Term Investments", "Stockholders Equity",
            "Accounts Receivable", "Inventory", "Accounts Payable", "Minority Interest", "Total Assets",
            "Total Liabilities Net Minority Interest", "Preferred Stock Equity"])
        info = dict(longName=name, sector=sector, industry="Demo", currency=quote, financialCurrency=fin, currentPrice=price,
                    marketCap=price / (100 if quote == "GBp" else 1) * sh * 1e6, sharesOutstanding=sh * 1e6,
                    totalDebt=debt * 1e6, totalCash=cash * 1e6, ebitda=r[0] * (em + da), totalRevenue=r[0],
                    netIncomeToCommon=ni[0], quoteType="EQUITY")
        if ticker == "ALPHA.AS":
            info.update(sharesShort=3e6, sharesShortPriorMonth=2.5e6, shortRatio=3.3, shortPercentOfFloat=.034,
                        consensusGrowth=.05)
        return dict(info=info, income=inc, balance=bal, cashflow=cfs, prices=prices)
