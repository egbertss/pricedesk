"""Prices for shares, funds and indices. Long history, kept in cache/ for a few hours."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from desk.data import DataError, Yahoo

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


class Source(Yahoo):
    def bars(self, ticker: str) -> pd.DataFrame:
        """Daily bars, as far back as Yahoo goes. 'Adj Close' includes dividends."""
        path = self._dir(ticker) / "bars.csv"
        if self._fresh(path):
            df = pd.read_csv(path, index_col=0)
            df.index = pd.to_datetime(df.index)
            return df
        import yfinance as yf
        try:
            df = self._history(yf.Ticker(ticker), "max")
        except Exception as e:
            raise DataError(f"{ticker}: Yahoo did not answer ({type(e).__name__}: {e})") from e
        if df.empty:
            raise DataError(f"{ticker}: no prices on Yahoo. Check the ticker and the exchange suffix")
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path)
        return df

    def insiders(self, ticker: str) -> list[dict]:
        """Yahoo's own list of insider trades, for when the SEC does not answer. Sales under a plan are not marked."""
        path = self._dir(ticker) / "insiders.json"
        if self._fresh(path):
            return json.loads(path.read_text())
        import yfinance as yf
        try:
            df = yf.Ticker(ticker).insider_transactions
        except Exception as e:
            raise DataError(f"{ticker}: Yahoo has no insider trades ({type(e).__name__})") from e
        out = []
        for _, x in (df.iterrows() if df is not None else []):
            text, n, v = str(x.get("Text") or ""), pd.to_numeric(x.get("Shares"), errors="coerce"), pd.to_numeric(x.get("Value"), errors="coerce")
            if text.startswith(("Sale", "Purchase")) and n > 0 and v > 0:
                out.append(dict(date=str(pd.Timestamp(x["Start Date"]).date()), who=str(x.get("Insider") or "Unknown").title(), role=str(x.get("Position") or ""), buy=text.startswith("Purchase"), shares=float(n), value=float(v)))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def averages(self, ticker: str) -> dict:
        """Averages and the year's high as Yahoo works them out, to check ours."""
        self._dir(ticker)
        import yfinance as yf
        try:
            x = yf.Ticker(ticker).info
            return dict(fifty=float(x["fiftyDayAverage"]), twohundred=float(x["twoHundredDayAverage"]), high=float(x["fiftyTwoWeekHigh"]))
        except Exception as e:
            raise DataError(f"{ticker}: Yahoo gave no averages to compare with ({type(e).__name__})") from e

    def now(self, ticker: str) -> dict:
        """Latest price. Yahoo is live or 15 minutes late, depending on the exchange."""
        self._dir(ticker)
        import yfinance as yf
        try:
            f = yf.Ticker(ticker).fast_info
            return dict(price=float(f["lastPrice"]), before=float(f["previousClose"]), high=float(f["dayHigh"]), low=float(f["dayLow"]), currency=str(f["currency"]))
        except Exception as e:
            raise DataError(f"{ticker}: no live price ({type(e).__name__})") from e


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Usable bars only. Yahoo now and then has a zero, a gap or a high below the close."""
    d = df.dropna(subset=["Close"])
    d = d[d["Close"] > 0].copy()
    for k in ("Open", "High", "Low"):
        d[k] = d[k].where(d[k] > 0, d["Close"]) if k in d else d["Close"]
    d["High"] = d[["Open", "High", "Low", "Close"]].max(axis=1)
    d["Low"] = d[["Open", "High", "Low", "Close"]].min(axis=1)
    if "Volume" not in d:
        d["Volume"] = np.nan
    if "Adj Close" not in d:
        d["Adj Close"] = d["Close"]
    d["Adj Close"] = d["Adj Close"].fillna(d["Close"])
    return d[~d.index.duplicated(keep="last")].sort_index()
