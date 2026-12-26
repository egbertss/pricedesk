"""Market data. Yahoo Finance through yfinance: free, no key, no account.

Everything is converted to the company's REPORTING currency, because European
listings often trade in one currency and report in another (Shell: pence and
dollars). Yahoo's own ratios get this wrong, so multiples are rebuilt here.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import kinds
from .config import ROOT, overrides

MINOR_UNITS = {"GBp": ("GBP", 100), "GBX": ("GBP", 100), "ZAc": ("ZAR", 100), "ILA": ("ILS", 100)}
FRAMES = ("income", "balance", "cashflow", "prices")
INFO_KEYS = [
    "shortName", "longName", "sector", "industry", "country", "currency", "financialCurrency",
    "currentPrice", "regularMarketPrice", "marketCap", "sharesOutstanding", "impliedSharesOutstanding",
    "totalDebt", "totalCash", "ebitda", "totalRevenue", "netIncomeToCommon", "quoteType", "industryKey",
    "sharesShort", "sharesShortPriorMonth", "shortRatio", "shortPercentOfFloat", "dateShortInterest",
    "targetLowPrice", "targetMeanPrice", "targetHighPrice", "numberOfAnalystOpinions", "recommendationKey",
    "heldPercentInsiders", "heldPercentInstitutions",
]

ROWS = {  # our name: Yahoo row names, first match wins
    "revenue": ("income", ["Total Revenue", "Operating Revenue"]),
    "gross_profit": ("income", ["Gross Profit"]),
    "ebit": ("income", ["Operating Income", "Total Operating Income As Reported", "EBIT"]),
    "net_income": ("income", ["Net Income Common Stockholders", "Net Income"]),
    "tax": ("income", ["Tax Provision"]),
    "pretax": ("income", ["Pretax Income"]),
    "interest": ("income", ["Interest Expense", "Interest Expense Non Operating"]),
    "da": ("cashflow", ["Depreciation And Amortization", "Depreciation Amortization Depletion"]),
    "capex": ("cashflow", ["Capital Expenditure", "Purchase Of PPE"]),
    "cfo": ("cashflow", ["Operating Cash Flow", "Cash Flow From Continuing Operating Activities"]),
    "acquisitions": ("cashflow", ["Net Business Purchase And Sale", "Purchase Of Business"]),
    "debt": ("balance", ["Total Debt"]),
    "cash": ("balance", ["Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"]),
    "equity": ("balance", ["Stockholders Equity", "Common Stock Equity"]),
    "minority": ("balance", ["Minority Interest"]),
    "common": ("balance", ["Common Stock Equity"]),
    "preferred": ("balance", ["Preferred Stock Equity", "Preferred Stock"]),
    "liabilities": ("balance", ["Total Liabilities Net Minority Interest"]),
    "preferred_dividends": ("income", ["Preferred Stock Dividends"]),
    "assets": ("balance", ["Total Assets"]),
    "current_assets": ("balance", ["Current Assets"]),
    "current_liabilities": ("balance", ["Current Liabilities"]),
    "intangibles": ("balance", ["Goodwill And Other Intangible Assets", "Goodwill"]),
    "cost": ("income", ["Cost Of Revenue"]),
    "rd": ("income", ["Research And Development"]),
    "dividends": ("cashflow", ["Cash Dividends Paid", "Common Stock Dividend Paid"]),
    "buybacks": ("cashflow", ["Repurchase Of Capital Stock", "Common Stock Payments"]),
    "receivables": ("balance", ["Accounts Receivable", "Receivables"]),
    "inventory": ("balance", ["Inventory"]),
    "issued": ("balance", ["Ordinary Shares Number", "Share Issued"]),
    "payables": ("balance", ["Accounts Payable", "Payables"]),
}


class DataError(Exception):
    """The ticker cannot be analysed. The message says why."""


@dataclass
class Company:
    ticker: str
    name: str
    sector: str
    industry: str
    quote_ccy: str          # as quoted, e.g. GBp
    quote_major: str        # e.g. GBP
    fin_ccy: str            # reporting currency
    price: float            # in quote_ccy
    per_unit: float         # quote_ccy units per 1 unit of reporting currency
    shares: float
    debt: float
    cash: float
    minority: float
    preferred: float
    years: list
    f: dict                 # name -> array, oldest first, reporting currency
    ttm: dict               # revenue, ebitda, net_income
    prices: pd.DataFrame
    info: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    kind: str = "steady"
    kind_reason: str = ""

    @property
    def mcap(self) -> float:
        return self.price / self.per_unit * self.shares

    @property
    def net_debt(self) -> float:
        return self.debt - self.cash

    @property
    def ev(self) -> float:
        return self.mcap + self.claims

    @property
    def claims(self) -> float:
        """What others own before the common shareholders do."""
        return self.net_debt + self.minority + self.preferred

    @property
    def book(self) -> np.ndarray:
        """Equity of the common shareholders, per year."""
        return np.where(np.isnan(self.f["common"]), self.f["equity"] - np.nan_to_num(self.f["preferred"]), self.f["common"])

    @property
    def is_financial(self) -> bool:
        return self.kind in ("bank", "property")

    def to_quote(self, equity_value: float) -> float:
        """Equity value in reporting currency -> value per share as quoted."""
        return equity_value / self.shares * self.per_unit


class Yahoo:
    """Downloads once, then reads from cache/ until the files are too old."""

    def __init__(self, cache_hours: float = 12, folder: Path | None = None):
        self.max_age = cache_hours * 3600
        self.folder = folder or ROOT / "cache"

    def _dir(self, ticker: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9.^=\-]{1,20}", ticker) or ".." in ticker:
            raise DataError(f"'{ticker}' is not a valid Yahoo ticker")
        return self.folder / ticker

    def _fresh(self, path: Path) -> bool:
        return path.exists() and time.time() - path.stat().st_mtime < self.max_age

    def raw(self, ticker: str) -> dict:
        d = self._dir(ticker)
        saved = json.loads((d / "info.json").read_text()) if self._fresh(d / "info.json") else {}
        if "targetMeanPrice" in saved:  # older versions did not store it
            out = {"info": saved}
            for n in FRAMES:
                out[n] = pd.read_csv(d / f"{n}.csv", index_col=0)
            for n in FRAMES[:3]:
                out[n].columns = pd.to_datetime(out[n].columns)
            out["prices"].index = pd.to_datetime(out["prices"].index)
            return out
        import yfinance as yf
        t = yf.Ticker(ticker)
        try:
            info = t.info or {}
            out = {
                "info": {k: info.get(k) for k in INFO_KEYS},
                "income": t.income_stmt, "balance": t.balance_sheet, "cashflow": t.cashflow,
                "prices": self._history(t, "5y"),
            }
        except Exception as e:  # yfinance raises many types, all mean "no data"
            raise DataError(f"{ticker}: Yahoo did not answer ({type(e).__name__}: {e})") from e
        if out["prices"].empty:
            raise DataError(f"{ticker}: no prices on Yahoo. Check the ticker and the exchange suffix")
        if out["income"].empty or not out["info"].get("currency"):
            return out  # incomplete answer: use it if possible, but do not keep it
        try:  # analyst revenue growth for next year, nice to have
            out["info"]["consensusGrowth"] = float(t.revenue_estimate.at["+1y", "growth"])
        except Exception:
            out["info"]["consensusGrowth"] = None
        d.mkdir(parents=True, exist_ok=True)
        for n in FRAMES:
            out[n].to_csv(d / f"{n}.csv")
        (d / "info.json").write_text(json.dumps(out["info"], default=str))  # last: marks the set complete
        return out

    def options(self, ticker: str, expiries: int, until=None) -> pd.DataFrame:
        """Today's chain, one row per contract. Not cached: the history folder keeps it."""
        self._dir(ticker)  # checks the ticker
        import yfinance as yf
        t, parts = yf.Ticker(ticker), []
        try:
            dates = sorted(t.options)
            later = [e for e in dates[expiries:] if until and e > until.isoformat()]
            if until and not any(e > until.isoformat() for e in dates[:expiries]):
                later = later[:1]  # reach past the next earnings report
            else:
                later = []
            for e in dates[:expiries] + later:
                chain = t.option_chain(e)
                parts += [df.assign(expiry=e, type=k) for k, df in (("call", chain.calls), ("put", chain.puts)) if df is not None]
        except Exception as e:
            raise DataError(f"{ticker}: Yahoo did not return options ({type(e).__name__}: {e})") from e
        if not parts:
            raise DataError(f"{ticker}: Yahoo has no options for it")
        return pd.concat(parts, ignore_index=True)

    def industry(self, key: str | None) -> list[tuple[str, str]]:
        """Largest listed companies of an industry as (ticker, name), biggest first. Mostly US listings."""
        if not key or not re.fullmatch(r"[a-z0-9-]+", key):
            return []
        path = self.folder / f"industry_{key}.json"
        if self._fresh(path):
            return [tuple(x) for x in json.loads(path.read_text())]
        import yfinance as yf
        try:
            df = yf.Industry(key).top_companies
            out = [(str(t), str(r.get("name", t))) for t, r in df.iterrows()]
        except Exception:
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def events(self, ticker: str) -> dict:
        """SEC filings, analyst changes and Yahoo's latest headlines. Each part may be empty."""
        path = self._dir(ticker) / "events.json"
        if self._fresh(path):
            return json.loads(path.read_text())
        import yfinance as yf
        t, out = yf.Ticker(ticker), dict(filings=[], ratings=[], news=[])
        try:
            out["filings"] = [dict(date=str(x["date"]), type=str(x.get("type", "")), title=str(x.get("title", ""))) for x in t.sec_filings or []]
        except Exception:
            pass
        try:
            for d, x in t.upgrades_downgrades.iterrows():
                if x.get("Action") in ("up", "down", "init"):
                    out["ratings"].append(dict(date=str(d.date()), firm=str(x["Firm"]), **{"from": str(x["FromGrade"] or "")}, to=str(x["ToGrade"])))
        except Exception:
            pass
        try:
            for x in t.get_news(count=100):
                n = x.get("content") or {}
                url = (n.get("canonicalUrl") or n.get("clickThroughUrl") or {}).get("url", "")
                if n.get("title") and n.get("pubDate"):
                    out["news"].append(dict(date=str(n["pubDate"])[:10], title=str(n["title"]), source=str((n.get("provider") or {}).get("displayName", "")), url=str(url)))
        except Exception:
            pass
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def headlines(self, ticker: str, name: str, first, last) -> list[dict]:
        """Headlines between two dates from Google News, for days that Yahoo no longer lists. Kept once found."""
        path = self._dir(ticker) / f"headlines_{first}.json"
        if path.exists():
            return json.loads(path.read_text())
        import requests
        import xml.etree.ElementTree as ET
        from email.utils import parsedate_to_datetime
        short = re.sub(r",? (Inc|Corp|Corporation|Company|Co|plc|N\.V|S\.A|SE|AG|Ltd|Limited|Holdings?|Group|Incorporated)\.?(?= |$)", "", name.replace(" (The)", "")).strip(" ,.")
        out = []
        try:
            got = requests.get("https://news.google.com/rss/search", timeout=10, params={
                "q": f'"{short}" (stock OR shares) after:{first} before:{last}', "hl": "en-US", "gl": "US", "ceid": "US:en"})
            got.raise_for_status()
            for x in ET.fromstring(got.content[:2_000_000]).iter("item"):
                title, source = x.findtext("title", ""), x.findtext("source", "")
                out.append(dict(date=str(parsedate_to_datetime(x.findtext("pubDate", "")).date()), title=title.removesuffix(f" - {source}"), source=source, url=x.findtext("link", "")))
        except Exception:
            return []
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out[:40]))
        return out[:40]

    def earnings(self, ticker: str) -> list[dict]:
        """Past and coming report dates with EPS. An empty list when Yahoo has none."""
        path = self._dir(ticker) / "earnings.json"
        if self._fresh(path):
            return json.loads(path.read_text())
        import yfinance as yf
        try:
            df = yf.Ticker(ticker).get_earnings_dates(limit=16)
        except Exception:  # scraped page, breaks now and then
            return []
        if df is None or df.empty:
            return []

        def n(x):
            v = _num(x)
            return None if np.isnan(v) else v
        rows = {str(d.date()): dict(date=str(d.date()), estimate=n(r.get("EPS Estimate")), actual=n(r.get("Reported EPS")))
                for d, r in df.iterrows()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(list(rows.values())))
        return list(rows.values())

    @staticmethod
    def _history(t, period: str) -> pd.DataFrame:
        h = t.history(period=period, auto_adjust=False)
        if h is None or h.empty:
            return pd.DataFrame()
        h.index = pd.to_datetime([d.date() for d in h.index])
        return h[[c for c in ("Open", "High", "Low", "Close", "Adj Close", "Volume") if c in h]]

    def series(self, ticker: str) -> pd.Series:
        """Adjusted closes for an index, fund or currency pair."""
        path = self._dir(ticker) / "series.csv"
        if self._fresh(path):
            s = pd.read_csv(path, index_col=0).iloc[:, 0]
            s.index = pd.to_datetime(s.index)
            return s
        import yfinance as yf
        try:
            h = self._history(yf.Ticker(ticker), "5y")
        except Exception as e:
            raise DataError(f"{ticker}: Yahoo did not answer ({type(e).__name__}: {e})") from e
        if h.empty:
            raise DataError(f"{ticker}: no prices on Yahoo")
        s = h["Adj Close" if "Adj Close" in h else "Close"].dropna()
        path.parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(path)
        return s


def fx_series(provider, src: str, dst: str) -> pd.Series | float:
    return 1.0 if src == dst else provider.series(f"{src}{dst}=X")


def fx(provider, src: str, dst: str) -> float:
    s = fx_series(provider, src, dst)
    return s if isinstance(s, float) else float(s.iloc[-1])


def _num(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _last(a) -> float:
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(a[-1]) if len(a) else np.nan


def _first(*values) -> float:
    """First value that is a real number."""
    return next((v for v in map(_num, values) if not np.isnan(v)), np.nan)


def load(provider, ticker: str, override_folder: Path | None = None) -> Company:
    raw = provider.raw(ticker)
    info, prices = raw["info"], raw["prices"].dropna(subset=["Close"])
    if info.get("quoteType") not in (None, "EQUITY"):
        raise DataError(f"{ticker}: this is a {info['quoteType']}, not a share")
    ov, warn = overrides(ticker, override_folder), []

    income = raw["income"]
    rev_row = next((r for r in ROWS["revenue"][1] if r in income.index), None)
    if rev_row is None:
        raise DataError(f"{ticker}: Yahoo has no annual income statement for it")
    cols = sorted(c for c in income.columns if not np.isnan(_num(income.at[rev_row, c])))

    f = {}
    for name, (frame, labels) in ROWS.items():
        df = raw[frame]
        row = next((r for r in labels if r in df.index), None)
        f[name] = np.array([_num(df.at[row, c]) if row and c in df.columns else np.nan for c in cols])
    for name in ("capex", "interest", "da", "dividends", "buybacks", "preferred_dividends", "rd"):
        f[name] = np.abs(f[name])
    f["ebitda"] = f["ebit"] + f["da"]

    quote = info.get("currency") or "EUR"
    major, minor = MINOR_UNITS.get(quote, (quote, 1))
    fin = info.get("financialCurrency") or major
    market_price = _first(info.get("currentPrice"), info.get("regularMarketPrice"), prices["Close"].iloc[-1])
    price = _first(ov.get("price"), market_price)

    listed = _first(info.get("impliedSharesOutstanding"), info.get("sharesOutstanding"))
    mcap = _num(info.get("marketCap"))
    # Market cap / price copes with ADRs and with companies that have two share classes.
    shares = _first(ov.get("shares"), mcap / (market_price / minor) if mcap > 0 else np.nan, listed)
    if not shares > 0:
        raise DataError(f"{ticker}: Yahoo has no share count. Add 'shares' to overrides/{ticker}.toml")
    if "shares" not in ov and listed > 0 and not 0.8 < shares / listed < 1.25:
        warn.append(f"Share count unclear: market cap implies {shares/1e6:,.0f}m, Yahoo lists {listed/1e6:,.0f}m. "
                    "Normal for ADRs and dual share classes, otherwise check it.")

    debt = _first(ov.get("debt"), info.get("totalDebt"), _last(f["debt"]))
    cash = _first(ov.get("cash"), info.get("totalCash"), _last(f["cash"]))
    if np.isnan(debt) or np.isnan(cash):
        warn.append("Debt or cash missing on Yahoo and treated as zero. Add it to the override file.")

    ttm = {
        "revenue": _first(info.get("totalRevenue"), _last(f["revenue"])),
        "ebitda": _first(info.get("ebitda"), _last(f["ebitda"])),
        "net_income": _first(info.get("netIncomeToCommon"), _last(f["net_income"])),
    }
    fy = _last(f["ebitda"])
    if fy > 0 and not 0.65 < ttm["ebitda"] / fy < 1.5:
        warn.append(f"Trailing EBITDA ({ttm['ebitda']/1e6:,.0f}m) is far from the last annual figure ({fy/1e6:,.0f}m). "
                    "Look for one-offs or a Yahoo error.")
    if len(cols) < 3:
        warn.append(f"Only {len(cols)} annual accounts available, so averages mean little.")
    if np.nanmean(np.r_[0, np.abs(f["acquisitions"]) / f["revenue"]]) > 0.02:
        warn.append("Acquisitive company: past growth is partly bought, and the DCF does not charge for future deals.")

    c = Company(
        ticker=ticker, name=info.get("longName") or info.get("shortName") or ticker,
        sector=info.get("sector") or "Unknown", industry=info.get("industry") or "Unknown",
        quote_ccy=quote, quote_major=major, fin_ccy=fin, price=price,
        per_unit=fx(provider, fin, major) * minor, shares=shares,
        debt=np.nan_to_num(debt), cash=np.nan_to_num(cash),
        minority=np.nan_to_num(_first(ov.get("minority"), _last(f["minority"]))),
        preferred=np.nan_to_num(_first(ov.get("preferred"), _last(f["preferred"]))),
        years=[c.year for c in cols], f=f, ttm=ttm, prices=prices, info=info, overrides=ov, warnings=warn,
    )
    c.kind, c.kind_reason = (ov["kind"], "you said so") if "kind" in ov else kinds.classify(c)
    return c
