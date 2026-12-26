"""Invented prices and funds, so everything runs without internet."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from desk.data import DataError
from desk.demo import Demo

FUNDS = {"^VIX": 16.0, "^VIX3M": 18.0}


class DemoSource(Demo):
    def bars(self, ticker: str) -> pd.DataFrame:
        idx, market, _ = self._noise(0)
        if ticker in ("SPY", "^STOXX"):
            s = 100 * np.exp(np.cumsum(market))
        elif ticker in FUNDS:
            s = np.full(len(idx), FUNDS[ticker])
        elif ticker.startswith("XL") or ticker in ("HYG", "IEF"):
            own = np.random.default_rng(sum(map(ord, ticker))).normal(0, 0.004, len(idx))
            s = 100 * np.exp(np.cumsum((0 if ticker == "IEF" else market) + own))
        else:
            d = self.raw(ticker)["prices"].copy()
            gap = np.random.default_rng(3).normal(0, 0.004, len(d))
            d["Open"] = (d["Close"].shift().fillna(d["Close"]) * (1 + gap)).to_numpy()
            return d
        return pd.DataFrame({**{k: s for k in ("Open", "High", "Low", "Close", "Adj Close")}, "Volume": 1e7}, idx)

    def averages(self, ticker: str) -> dict:
        d = self.bars(ticker)
        return dict(fifty=float(d["Close"].iloc[-50:].mean()), twohundred=float(d["Close"].iloc[-200:].mean()), high=float(d["High"].iloc[-252:].max()))

    def now(self, ticker: str) -> dict:
        d = self.bars(ticker).iloc[-2:]
        return dict(price=float(d["Close"].iloc[-1]), before=float(d["Close"].iloc[0]), high=float(d["High"].iloc[-1]), low=float(d["Low"].iloc[-1]), currency="EUR")


class DemoSec:
    def reports(self, cik: int, word: str, count: int = 2) -> list[dict]:
        if word not in ("berkshire", "citadel"):
            raise DataError(f"{word}: not in the demo")
        t = date.today()
        a = dict(shares=2e6, value=1.2e8, calls=0.0, puts=5e5 if word == "citadel" else 0.0)
        return [dict(period=str(t - timedelta(80)), filed=str(t - timedelta(40)), holdings={"ALPHA INSTRUMENTS INVENTED": a, "OTHER": dict(shares=1e6, value=3e8, calls=0.0, puts=0.0)}),
                dict(period=str(t - timedelta(170)), filed=str(t - timedelta(130)), holdings={"ALPHA INSTRUMENTS INVENTED": dict(a, shares=1e6)} if word == "berkshire" else {})]


class DemoFilings:
    """Two managers and a director of an invented company buy, one sells under a plan."""
    def number(self, ticker):
        return 1

    def recent(self, cik, days=400):
        t = date.today()
        ago = lambda k: str(t - timedelta(k))
        return [dict(form="4", acc=str(k), filed=ago(d - 2), doc="x.xml", items="") for k, d in enumerate((12, 20, 25, 140))] + [
            dict(form="8-K", acc="8", filed=ago(60), doc="", items="5.02,9.01"), dict(form="SCHEDULE 13G", acc="9", filed=ago(80), doc="", items="")]

    def form4(self, cik, x):
        k = int(x["acc"])
        who, role, buy, n, left = [("Ann Example", "Chief Executive Officer", True, 5000, 105000), ("Bob Example", "Chief Financial Officer", True, 2000, 22000), ("Cleo Example", "Director", True, 1500, 3000), ("Dan Example", "General Counsel", False, 9000, 41000)][k]
        return dict(issuer=1, who=who, role=role, others=0, trades=[dict(tax=False, plan=not buy, date=str(date.today() - timedelta((12, 20, 25, 140)[k])), buy=buy, shares=n, price=55.0, left=left)])
