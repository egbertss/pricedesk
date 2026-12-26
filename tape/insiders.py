"""What directors, managers and 10% owners bought and sold, and the filings that should worry you. Straight from the SEC, no key.

A Form 4 has to be filed within two business days of a trade. Only trades on the open market say something:
grants, option exercises and shares withheld for tax are left out. Sales have many reasons, buying has one.
"""
from __future__ import annotations

import io
import json
import re
import time
from datetime import date, timedelta

import numpy as np
import pandas as pd

from desk.data import DataError

from .funds import Refused

ALARM = {"1.03": "Bankruptcy", "3.01": "Warning from the exchange about its listing", "4.02": "Old accounts can no longer be trusted", "4.01": "Change of auditor", "2.04": "Debt has to be repaid early"}
NOTE = {"5.02": "A director or top manager came or left", "8.01": "Other news", "7.01": "News for investors", "2.01": "Bought or sold a business", "2.05": "Restructuring", "2.06": "Write-down", "3.02": "Sold shares privately",
        "1.01": "Important contract", "5.03": "Change in its rules or share structure"}
OFFERING = {"424B5": "Sale of new securities", "424B4": "Sale of new securities", "424B3": "Prospectus", "S-1": "Plans to sell shares", "S-3": "Can sell new securities", "S-3ASR": "Can sell new securities"}
OWNERS = ("SC 13D", "SCHEDULE 13D")
TAX = re.compile(r"(cover|satisfy|pay)[^.]{0,60}\btax|tax withholding obligation|sell[- ]to[- ]cover", re.I)
PLAN = re.compile(r"10b5-1", re.I)


def _text(node, path: str) -> str:
    x = node.find(path) if node is not None else None
    return (x.text or "").strip() if x is not None else ""


def _figure(node, path: str) -> float:
    try:
        return float(_text(node, path).replace(",", ""))
    except ValueError:
        return float("nan")


def parse(raw: bytes) -> dict:
    """The open-market trades in one Form 4."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(raw)
    for e in root.iter():
        e.tag = e.tag.rsplit("}", 1)[-1]
    people, roles, yes = [], [], ("1", "true")
    for o in root.findall("reportingOwner"):
        r = o.find("reportingOwnerRelationship")
        people.append(_text(o, "reportingOwnerId/rptOwnerName").title())
        title = _text(r, "officerTitle")
        if title.lower().strip(". ") in ("see remarks", "see remark"):
            title = re.sub(r"^\W*(officer'?s? )?title\W+", "", _text(root, "remarks"), flags=re.I)
            title = re.split(r"(?<=[a-z])\.\s|\n|;", title)[0].strip(" .") or "Officer"
        roles.append(title[:60] or _text(r, "otherText")[:60] or ("Director" if _text(r, "isDirector").lower() in yes else "10% owner" if _text(r, "isTenPercentOwner").lower() in yes else "Officer" if _text(r, "isOfficer").lower() in yes else "Other"))
    planned = _text(root, "aff10b5One").lower() in yes
    notes = {n.get("id"): "".join(n.itertext()) for n in root.findall("footnotes/footnote")}
    trades = []
    for t in root.findall("nonDerivativeTable/nonDerivativeTransaction"):
        code = _text(t, "transactionCoding/transactionCode")
        n, p = _figure(t, "transactionAmounts/transactionShares/value"), _figure(t, "transactionAmounts/transactionPricePerShare/value")
        if code in ("P", "S") and n > 0 and p > 0:
            left = _figure(t, "postTransactionAmounts/sharesOwnedFollowingTransaction/value")
            said = " ".join(notes.get(n.get("id"), "") for n in t.iter("footnoteId"))
            trades.append(dict(date=_text(t, "transactionDate/value")[:10], buy=code == "P", tax=code == "S" and bool(TAX.search(said)), plan=bool(PLAN.search(said)), shares=n, price=p, left=None if np.isnan(left) else left))
    if planned and not any(t["plan"] for t in trades):  # the box is ticked but no note says for which trades
        for t in trades:
            t["plan"] = True
    return dict(issuer=int(_text(root, "issuer/issuerCik") or 0), who=people[0] if people else "Unknown", role=roles[0] if roles else "", others=len(people) - 1, trades=trades)


class Filings:
    """Company filings, on top of the same SEC connection as the funds."""

    def __init__(self, sec):
        self.sec, self.folder = sec, sec.folder

    def _saved(self, name: str, hours: float, url: str) -> dict:
        path = self.folder / name
        if path.exists() and time.time() - path.stat().st_mtime < hours * 3600:
            return json.loads(path.read_text())
        raw = self.sec._get(url)
        got = json.loads(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got))
        return got

    def number(self, ticker: str) -> int:
        """The SEC's own number for a company."""
        all_ = self._saved("tickers.json", 24 * 7, "https://www.sec.gov/files/company_tickers.json")
        hit = next((x["cik_str"] for x in all_.values() if x["ticker"].upper() == ticker.upper()), None)
        if hit is None:
            raise DataError(f"{ticker}: not registered at the SEC, so there are no insider reports. That is normal for shares outside the US.")
        return int(hit)

    def recent(self, cik: int, days: int = 400) -> list[dict]:
        f = self._saved(f"filings_{cik}.json", 3, f"https://data.sec.gov/submissions/CIK{cik:010d}.json")["filings"]["recent"]
        start = str(date.today() - timedelta(days))
        blank = [""] * len(f["form"])
        return [dict(form=a, acc=b, filed=c, doc=d, items=e) for a, b, c, d, e in zip(f["form"], f["accessionNumber"], f["filingDate"], f.get("primaryDocument", blank), f.get("items", blank)) if c >= start]

    def form4(self, cik: int, x: dict) -> dict:
        path = self.folder / "form4d" / f"{x['acc']}.json"
        if path.exists():
            return json.loads(path.read_text())
        doc = re.sub(r"^xsl[^/]*/", "", x["doc"])  # the listed address shows a web page, the plain file sits next to it
        got = parse(self.sec._get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{x['acc'].replace('-', '')}/{doc}"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got))
        return got


def link(cik: int, acc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}-index.htm"


def read(filings: Filings, ticker: str, days: int = 365, most: int = 150, progress=lambda x: None) -> dict:
    """Trades (one row per person, day and direction) and the other filings that matter."""
    cik = filings.number(ticker)
    every = filings.recent(cik, days)
    forms = [x for x in every if x["form"] == "4" and x["doc"].lower().endswith(".xml")]
    rows, missed = {}, 0
    if len(forms) > 20:
        progress(f"  {min(len(forms), most)} insider reports to read, only the first time")
    for x in forms[:most]:
        try:
            f = filings.form4(cik, x)
        except Refused:
            raise
        except Exception:
            missed += 1
            continue
        if f["issuer"] != cik:  # the company reporting its own trades in another company
            continue
        for t in f["trades"]:
            key = (f["who"], t["date"], t["buy"], t["tax"])
            r = rows.setdefault(key, dict(date=t["date"], filed=x["filed"], who=f["who"], role=f["role"], buy=t["buy"], shares=0.0, value=0.0, left=None, planned=t["plan"], tax=t["tax"], url=link(cik, x["acc"]), acc=x["acc"], seen=set()))
            piece = (x["acc"], t["shares"], t["price"], t["left"])
            if piece in r["seen"]:
                continue
            r["seen"].add(piece)
            r["planned"] = r["planned"] and t["plan"]
            r["shares"] += t["shares"]
            r["value"] += t["shares"] * t["price"]
            r["left"] = t["left"] if r["left"] is None or t["left"] is None else (max if t["buy"] else min)(r["left"], t["left"])
    trades, twins = [], set()
    for r in sorted(rows.values(), key=lambda r: r["date"], reverse=True):
        r.pop("seen")
        twin = (r["date"], r["buy"], round(r["shares"]), round(r["value"]))  # a fund and its manager both report the same trade
        if twin in twins:
            continue
        twins.add(twin)
        trades.append(dict(r, price=r["value"] / r["shares"]))
    other = []
    for x in every:
        if x["form"].startswith("8-K"):
            codes = [c.strip() for c in x["items"].split(",")]
            for c in codes:
                if c in ALARM or c in NOTE:
                    other.append(dict(date=x["filed"], what=ALARM.get(c) or NOTE[c], form=x["form"], alarm=c in ALARM, code=c, url=link(cik, x["acc"]), acc=x["acc"]))
        elif x["form"] in OFFERING:
            other.append(dict(date=x["filed"], what=OFFERING[x["form"]], form=x["form"], alarm=False, code="offer", url=link(cik, x["acc"]), acc=x["acc"]))
        elif x["form"].startswith(OWNERS):
            other.append(dict(date=x["filed"], what="Owner of over 5% that may want influence", form=x["form"], alarm=False, code="13D", url=link(cik, x["acc"]), acc=x["acc"]))
        elif x["form"].startswith("NT 10"):
            came = min((y["filed"] for y in every if y["form"] in ("10-Q", "10-K") and y["filed"] >= x["filed"]), default=None)
            other.append(dict(date=x["filed"], what=f"Accounts were late, they came on {came}" if came else "Accounts are late and not in yet", form=x["form"], alarm=True, code="late", url=link(cik, x["acc"]), acc=x["acc"]))
    news = [o for o in other if o["code"] in ("7.01", "8.01")]
    other = [o for o in other if o not in news]
    return dict(cik=cik, trades=trades, other=other, news=news, reports=len(forms), read=min(len(forms), most), missed=missed, days=days,
                until=forms[most - 1]["filed"] if len(forms) > most else None, planned_sales=sum(x["form"] == "144" for x in every))


def from_yahoo(source, ticker: str, days: int, why: str) -> dict:
    start = str(date.today() - timedelta(days))
    trades = [dict(r, filed=r["date"], left=None, planned=None, tax=False, price=r["value"] / r["shares"], url=None, acc=f"y{r['date']}{r['who']}{r['shares']:.0f}")
              for r in source.insiders(ticker) if r["date"] >= start]
    trades.sort(key=lambda r: r["date"], reverse=True)
    return dict(cik=None, trades=trades, other=[], news=[], reports=len(trades), read=len(trades), missed=0, days=days, until=None, planned_sales=0, via="Yahoo", why=why)


def get(filings: Filings, source, ticker: str, days: int = 365, progress=lambda x: None) -> dict:
    """The SEC first. Yahoo's shorter list if the SEC does not answer."""
    try:
        return dict(read(filings, ticker, days, progress=progress), via="SEC", why=None)
    except Refused as e:
        why = str(e)
    except DataError:
        raise
    except Exception as e:
        why = f"The SEC did not answer ({type(e).__name__})."
    return from_yahoo(source, ticker, days, why)


def judge(x: dict, bars: pd.DataFrame | None = None, now: date | None = None) -> dict:
    """Adds up the last 90 days and says in words what it amounts to."""
    now = now or date.today()
    for r in x["trades"]:
        before = r["left"] - r["shares"] if r["buy"] and r["left"] is not None else r["left"] + r["shares"] if r["left"] is not None else None
        r["part"] = r["shares"] / before if before and before > 0 else None
        r["since"] = None
        if bars is not None:
            k = bars.index.searchsorted(pd.Timestamp(r["date"]))
            if k < len(bars):
                r["since"] = float(bars["Adj Close"].iloc[-1] / bars["Adj Close"].iloc[k] - 1)
    late = [r for r in x["trades"] if r["date"] >= str(now - timedelta(90))]
    buys, sells = [r for r in late if r["buy"]], [r for r in late if not r["buy"] and not r["tax"]]
    taxed = sum(r["value"] for r in late if r["tax"])
    free = [r for r in sells if not r["planned"]]
    people = {r["who"] for r in buys}
    cluster = 0
    for r in buys:
        first = str(date.fromisoformat(r["date"]) - timedelta(30))
        cluster = max(cluster, len({q["who"] for q in buys if first <= q["date"] <= r["date"]}))
    bought, sold = sum(r["value"] for r in buys), sum(r["value"] for r in sells)
    if cluster >= 3:
        label, text = "Several insiders are buying", f"{cluster} people bought within 30 days, {bought / 1e6:,.2f}m in total. Several buyers at once is rarer than one, but it is no promise."
    elif buys and bought >= 100_000:
        label = "Insider buying" if bought > sold else "Mixed: some buy, more is sold"
        text = f"{' and '.join(sorted(people)) if len(people) < 3 else f'{len(people)} people'} bought for {bought / 1e6:,.2f}m in 90 days" + (", under a plan made earlier." if all(r["planned"] for r in buys) else ".")
    elif buys:
        label, text = "A little buying", f"Insiders bought for {bought:,.0f} in 90 days. That is too small to say much."
    elif sells:
        label = "Only selling"
        plan = "" if any(r["planned"] is None for r in sells) else f", {1 - sum(r['value'] for r in free) / sold:.0%} of it under a plan made earlier"
        text = f"{len({r['who'] for r in sells})} insiders sold for {sold / 1e6:,.1f}m in 90 days{plan}. Selling is common where staff are paid in shares, so it says little."
    else:
        label, text = "No open-market trades", "Insiders neither bought nor sold on the open market in 90 days."
    if buys and sells:
        free_sold = sum(r["value"] for r in free)
        text += f" {len({r['who'] for r in sells})} sold for {sold / 1e6:,.2f}m" + ("." if sells[0]["planned"] is None else ", all under plans made earlier." if not free else f", of which {free_sold / 1e6:,.2f}m outside a plan.")
    if taxed:
        text += f" Another {taxed / 1e6:,.1f}m was sold only to pay tax on shares they received, which says nothing."
    worst = ["1.03", "4.02", "3.01", "late", "2.04", "4.01"]
    recent = sorted((o for o in x["other"] if o["alarm"]), key=lambda o: worst.index(o["code"]))  # newest first within each kind
    offers = [o for o in x["other"] if o["code"] == "offer" and o["form"].startswith("424B5") and o["date"] >= str(now - timedelta(365))]
    return dict(x, label=label, text=text, bought=bought, sold=sold, cluster=cluster, alarms=recent, offers=len(offers))


def fresh(x: dict, seen: set) -> list[str]:
    """One line for everything not shown before: trades, alarms and large owners."""
    out = []
    for r in x["trades"]:
        if r["acc"] not in seen and (r["buy"] or (r["value"] >= 1e6 and not r["tax"])):
            out.append(f"{'BOUGHT' if r['buy'] else 'sold':7} {r['date']}  {r['who']} ({r['role']})  {r['shares']:,.0f} at {r['price']:,.2f}, worth {r['value']:,.0f}" + (", for tax" if r["tax"] else ", planned" if r["planned"] else ""))
    for o in x["other"]:
        if o["acc"] not in seen and (o["alarm"] or o["code"] in ("5.02", "offer", "13D", "2.01")):
            out.append(f"{'ALARM' if o['alarm'] else 'filing':7} {o['date']}  {o['what']} ({o['form']})")
    return out
