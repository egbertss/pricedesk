"""What well-known funds own, from their quarterly 13F reports at the SEC. Free, no key.

A 13F shows US shares held long, plus options, up to 45 days after the quarter ended. It never shows shorts,
cash, bonds or foreign shares. A big position at a hedge fund can be half of a pair whose other half you cannot see.
"""
from __future__ import annotations

import io
import json
import re
import time
from pathlib import Path

from desk.config import ROOT
from desk.data import DataError

ENDINGS = r"\b(INC|INCORPORATED|CORP|CORPORATION|CO|COMPANY|COS|LTD|LIMITED|PLC|NV|SA|AG|SE|LP|LLC|HOLDINGS?|HLDGS?|GROUP|GRP|THE|NEW|DEL|DELAWARE|COM|CLASS|CL|ADR|TR|TRUST|N V|S A)\b"
SHORT = {"TECHNOLOGIES": "TECH", "TECHNOLOGY": "TECH", "INTERNATIONAL": "INTL", "FINANCIAL": "FINL", "PLATFORMS": "PLATFORM", "SYSTEMS": "SYS", "MACHINES": "MACHS", "AMERICAN": "AMERN", "AMERICA": "AMER",
         "COMMUNICATIONS": "COMMUNICATION", "MANAGEMENT": "MGMT", "SERVICES": "SVCS", "MANUFACTURING": "MFG", "PHARMACEUTICALS": "PHARMA", "LABORATORIES": "LABS", "NATIONAL": "NATL", "INDUSTRIES": "INDS", "MOTORS": "MTRS"}


def plain(name: str) -> str:
    """MICROSOFT CORP and Microsoft Corporation must give the same word."""
    x = re.sub(r"\.COM\b", "", name.upper()).replace("&", " AND ")
    x = re.sub(r"[^A-Z0-9 ]", "", re.sub(r"[/\-,]", " ", x))
    x = " ".join(SHORT.get(w, w) for w in x.split())
    x = re.sub(ENDINGS, " ", x)
    return " ".join(w for w in x.split() if w != "AND")


def parse(stream) -> dict:
    """Adds up the lines of one information table: {name: {shares, value, calls, puts}}. Reads piece by piece, some files are huge."""
    import xml.etree.ElementTree as ET
    out = {}
    for _, e in ET.iterparse(stream):
        if e.tag.rsplit("}", 1)[-1] != "infoTable":
            continue
        x = {k.tag.rsplit("}", 1)[-1]: (k.text or "").strip() for k in e.iter()}
        row = out.setdefault(plain(x.get("nameOfIssuer", "")), dict(shares=0.0, value=0.0, calls=0.0, puts=0.0))
        kind, n, v = x.get("putCall", "").lower(), float(x.get("sshPrnamt") or 0), float(x.get("value") or 0)
        if kind in ("call", "put"):
            row[kind + "s"] += n
        elif x.get("sshPrnamtType", "SH") == "SH":
            row["shares"] += n
            row["value"] += v
        e.clear()
    return out


INDEX = re.compile(r"\b(ETF|ISHARES|SPDR|VANGUARD|PROSHARES|DIREXION|INVESCO QQQ|WISDOMTREE|INDEX|SELECT SECTOR)\b")


class Refused(DataError):
    """The SEC does not want to talk to us. The message says what to do."""


def good_contact(text: str) -> bool:
    """The SEC turns down addresses at GitHub, and made-up ones do not help it reach you."""
    return bool(re.fullmatch(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)+", text)) and not re.search(r"@(.*\.)?(github|example)\.com$", text.lower())


class Sec:
    def __init__(self, contact: str, folder: Path | None = None):
        self.head = {"User-Agent": f"Pricedesk {contact}", "Accept-Encoding": "gzip, deflate"}
        self.folder = folder or ROOT / "cache" / "sec"
        self.contact, self.refused = contact, None

    def _get(self, url: str) -> bytes:
        import requests
        if not good_contact(self.contact):
            raise Refused("The SEC wants a real e-mail address before it answers. Set yours once with: python price.py email")
        if self.refused:  # asking again only makes it worse
            raise Refused(self.refused)
        time.sleep(0.15)  # the SEC allows ten requests a second
        r = requests.get(url, headers=self.head, timeout=60)
        if r.status_code in (403, 429):
            self.refused = ("The SEC does not accept the contact address. Set another one with: python price.py email" if "Undeclared" in r.text
                            else "The SEC is refusing requests from this connection for now. Wait ten minutes, and switch off a VPN if you use one.")
            raise Refused(self.refused)
        r.raise_for_status()
        return r.content

    def reports(self, cik: int, word: str, count: int = 2) -> list[dict]:
        """The latest reports of one fund, newest first. Old reports never change, so they are read once."""
        path = self.folder / f"{cik}.json"
        if path.exists() and time.time() - path.stat().st_mtime < 24 * 3600:
            return json.loads(path.read_text())
        about = json.loads(self._get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))
        if word not in about["name"].lower():
            raise DataError(f"SEC number {cik} belongs to {about['name']}, not to a fund called '{word}'")
        f, out = about["filings"]["recent"], []
        for form, acc, period, filed in zip(f["form"], f["accessionNumber"], f["reportDate"], f["filingDate"]):
            if form == "13F-HR" and period not in [x["period"] for x in out]:
                out.append(dict(period=period, filed=filed, holdings=self._holdings(cik, acc)))
            if len(out) == count:
                break
        self.folder.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out))
        return out

    def _holdings(self, cik: int, acc: str) -> dict:
        path = self.folder / f"{cik}_{acc}.json"
        if path.exists():
            return json.loads(path.read_text())
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}"
        files = [x["name"] for x in json.loads(self._get(f"{base}/index.json"))["directory"]["item"]]
        table = [x for x in files if x.lower().endswith(".xml") and x.lower() != "primary_doc.xml"]
        if not table:
            raise DataError(f"no holdings table in {acc}")
        got = parse(io.BytesIO(self._get(f"{base}/{table[0]}")))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(got))
        return got


def _find(holdings: dict, name: str) -> dict | None:
    key = plain(name)
    if key in holdings:
        return holdings[key]
    flat = key.replace(" ", "")
    words = sorted(key.split())  # the SEC writes LILLY ELI and DISNEY WALT
    return next((v for k, v in holdings.items() if k.replace(" ", "") == flat or sorted(k.split()) == words), None)


def owners(sec: Sec, name: str, cfg: dict, progress=lambda x: None) -> tuple[list[dict], list[str]]:
    """One row per fund that holds the share or options on it, now or a quarter ago."""
    rows, failed = [], []
    for label, cik, word in cfg["funds"]["list"]:
        progress(f"  {label}")
        try:
            got = sec.reports(int(cik), word)
        except Refused as e:
            return [], [str(e)]
        except DataError as e:
            failed.append(str(e))
            continue
        except Exception as e:
            failed.append(f"{label}: the SEC did not answer ({type(e).__name__})")
            continue
        if not got:
            failed.append(f"{label}: no recent 13F")
            continue
        now, old = _find(got[0]["holdings"], name), _find(got[1]["holdings"], name) if len(got) > 1 else None
        if not now and not old:
            continue
        empty = dict(shares=0.0, value=0.0, calls=0.0, puts=0.0)
        now, had = now or empty, (old or empty)["shares"]
        total = sum(x["value"] for x in got[0]["holdings"].values())
        ranks = sorted((x["value"] for x in got[0]["holdings"].values()), reverse=True)
        what = "n/a" if len(got) < 2 else "Options only" if not now["shares"] and not had else "New" if now["shares"] and not had else "Sold out" if not now["shares"] else \
            "Unchanged" if abs(now["shares"] / had - 1) < .005 else f"{now['shares'] / had - 1:+.0%}"
        rows.append(dict(fund=label, period=got[0]["period"], filed=got[0]["filed"], shares=now["shares"], value=now["value"], weight=now["value"] / total if total else 0.0,
                         rank=ranks.index(now["value"]) + 1 if now["value"] else None, change=what, calls=now["calls"], puts=now["puts"]))
    return sorted(rows, key=lambda x: -x["weight"]), failed


def top(sec: Sec, label: str, cfg: dict, count: int = 15) -> dict:
    """The largest positions of one fund and what changed."""
    hit = next((x for x in cfg["funds"]["list"] if label.lower() in x[0].lower()), None)
    if hit is None:
        raise DataError(f"No fund called '{label}'. Known: " + ", ".join(x[0] for x in cfg["funds"]["list"]))
    try:
        got = sec.reports(int(hit[1]), hit[2])
    except DataError:
        raise
    except Exception as e:
        raise DataError(f"The SEC did not answer ({type(e).__name__})") from e
    if not got:
        raise DataError(f"{hit[0]}: no recent 13F")
    now, old = got[0]["holdings"], got[1]["holdings"] if len(got) > 1 else {}
    total = sum(x["value"] for x in now.values())

    def move(k):
        a, b = now.get(k, {}).get("shares", 0), old.get(k, {}).get("shares", 0)
        return "New" if a and not b else "Unchanged" if b and abs(a / b - 1) < .005 else f"{a / b - 1:+.0%}" if b else ""
    rows = [dict(name=k.title(), weight=v["value"] / total, value=v["value"], change=move(k)) for k, v in sorted(((k, v) for k, v in now.items() if not INDEX.search(k)), key=lambda x: -x[1]["value"])[:count] if v["value"]]
    gone = sorted((k for k, v in old.items() if v["shares"] and not now.get(k, {}).get("shares") and not INDEX.search(k)), key=lambda k: -old[k]["value"])[:8]
    return dict(fund=hit[0], period=got[0]["period"], filed=got[0]["filed"], total=total, count=sum(1 for v in now.values() if v["shares"]), rows=rows, gone=[k.title() for k in gone],
                index=sum(v["value"] for k, v in now.items() if INDEX.search(k)) / total if total else 0.0)
