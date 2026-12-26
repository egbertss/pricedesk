"""Runs every function on live data and compares key figures with a second source. For after an update, or before publishing."""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import time
from pathlib import Path

import numpy as np

from desk.data import DataError

from . import funds, insiders, mood, signals
from .source import clean

KINDS = [("PLTR", "a fast grower"), ("JPM", "a bank"), ("SPY", "a fund without accounts"), ("ASML.AS", "a European share")]


class Wrong(Exception):
    """It ran, but the result cannot be right."""


def need(ok, text: str) -> None:
    if not ok:
        raise Wrong(text)


def run(cli, source, sec, cfg, kinds=None, say=print) -> tuple[list[dict], str]:
    filings, log, rows = insiders.Filings(sec), [], []
    kinds = kinds or KINDS
    first = kinds[0][0]

    def step(name, work):
        out, start = io.StringIO(), time.time()
        try:
            with contextlib.redirect_stdout(out):
                note = work(out)
            state = "ok"
        except KeyboardInterrupt:
            raise
        except SystemExit as e:
            state, note = "FAIL", str(e)
        except (Wrong, DataError) as e:
            state, note = "FAIL", str(e)
        except Exception as e:
            state, note = "FAIL", f"{type(e).__name__}: {e}"
        rows.append(dict(name=name, state=state, note=note or "", seconds=time.time() - start))
        log.append(f"===== {name}: {state} {note or ''}\n{out.getvalue()}")
        say(f"  {state:5}{name:37}{note or ''}")

    def figures(out):
        """Yahoo works out these averages itself, so they test the prices and the arithmetic at once."""
        d, y = clean(source.bars(first)), source.averages(first)
        mine = dict(fifty=float(d["Close"].iloc[-50:].mean()), twohundred=float(d["Close"].iloc[-200:].mean()), high=float(d["High"].iloc[-252:].max()))
        for k, limit in (("fifty", .02), ("twohundred", .02), ("high", .03)):
            need(abs(mine[k] / y[k] - 1) < limit, f"{k}: {mine[k]:,.2f} here against {y[k]:,.2f} at Yahoo")
        return f"50-day {mine['fifty']:,.2f} against {y['fifty']:,.2f} at Yahoo, 200-day {mine['twohundred']:,.2f} against {y['twohundred']:,.2f}"

    def market(out):
        cli.do_market(source)
        m = mood.read(source)
        need(len(m["checks"]) == 5, f"only {len(m['checks'])} of 5 questions have data")
        need(len(m["sectors"]) >= 10, f"only {len(m['sectors'])} of 11 sectors have data")
        return f"{m['label']}, {len(m['sectors'])} sectors"

    def scan(out):
        names = [k for k, _ in kinds]
        cli.do_scan(source, cfg, names)
        text = out.getvalue()
        need("skipped" not in text, "a share was skipped, see the log")
        need(all(k in text for k in names), "a share is missing from the table")
        return f"{len(names)} shares ranked"

    def look(ticker):
        def work(out):
            cli.do_look(source, cfg, ticker, None, False, filings)
            page = max(cli.OUT.glob(f"{ticker}_*.html"), key=lambda p: p.stat().st_mtime)
            text = page.read_text(encoding="utf-8")
            need("/*DATA*/null" not in text and len(text) > 50_000, "the page is empty")
            s = signals.snapshot(clean(source.bars(ticker)))
            need(0 <= s["rsi"] <= 100 and s["atr"] > 0 and s["low"] <= s["price"] <= s["high"] * 1.001, "a figure is out of range")
            return f"{s['price']:,.2f} on {s['date']}, page of {len(text) // 1024} kB"
        return work

    def inside(out):
        cli.do_insiders(source, filings, first)
        x = insiders.get(filings, source, first)
        need(x["via"] == "SEC", f"it had to use Yahoo. {x['why']}")
        need(x["read"] > 0 and x["missed"] == 0, f"{x['missed']} of {x['read']} reports could not be read")
        d = clean(source.bars(first))
        for t in x["trades"]:  # a trade on the open market happens between the low and the high of its day
            if t["date"] in d.index:
                day = d.loc[t["date"]]
                need(day["Low"] * .97 <= t["price"] <= day["High"] * 1.03, f"{t['who']} at {t['price']:,.2f} on {t['date']}, but the share traded from {day['Low']:,.2f} to {day['High']:,.2f}")
        return f"{x['read']} reports, {len(x['trades'])} trades, all at prices the share had that day"

    def track(out):
        with tempfile.TemporaryDirectory() as folder:  # your own list of what is new stays as it is
            state = Path(folder) / "track.json"
            cli.do_track(source, filings, cfg, [first], state)
            before = out.getvalue()
            cli.do_track(source, filings, cfg, [first], state)
            again = out.getvalue()[len(before):]
            kept = json.loads(state.read_text()).get(first)
        need(kept, "no data came in, see the log")
        need("." in first or kept["via"] == "SEC", "it had to use Yahoo instead of the SEC")
        need("could not be read" not in before, "a share could not be read")
        need("BOUGHT" not in again and "sold  " not in again and "ALARM" not in again, "the second run repeats old news")
        return "news once, nothing repeated"

    def owners(out):
        cli.do_funds(sec, source, cfg, first)
        text = out.getvalue()
        need("skipped" not in text, "a fund was skipped, see the log")
        found, _ = funds.owners(sec, source.raw(first)["info"].get("longName") or first, cfg)
        need(found, "no fund found")
        return f"{len(found)} of {len(cfg['funds']['list'])} funds own it"

    def one_fund(out):
        cli.do_fund(sec, cfg, "berkshire")
        x = funds.top(sec, "berkshire", cfg)
        need(x["rows"] and 0 < sum(r["weight"] for r in x["rows"]) <= 1.0001, "the weights do not add up")
        return f"{x['count']} positions, largest {x['rows'][0]['name']} at {x['rows'][0]['weight']:.0%}"

    def watch(out):
        cli.do_watch(source, cfg, [first], every=0, rounds=1)
        x, last = source.now(first), float(clean(source.bars(first))["Close"].iloc[-1])
        need(abs(x["price"] / last - 1) < .25, f"live {x['price']:,.2f} against a last close of {last:,.2f}")
        return f"live {x['price']:,.2f}, last close {last:,.2f}"

    def value(out):
        cli.do_value(source, cfg, "MSFT" if first == KINDS[0][0] else first, None if first == KINDS[0][0] else [kinds[1][0]])
        import openpyxl
        book = openpyxl.load_workbook(max(cli.OUT.glob("*_value*.xlsx"), key=lambda p: p.stat().st_mtime))
        cells = [c.value for s in book for r in s.iter_rows() for c in r if isinstance(c.value, str) and c.value.startswith("=")]
        need(len(cells) > 100 and not any("#REF!" in c for c in cells), "the workbook has no working formulas")
        line = next((x for x in out.getvalue().splitlines() if "fair value" in x), "")
        need(line and "n/a" not in line, "no fair value")
        return f"{line.split(': ', 1)[-1]}, workbook with {len(cells)} formulas"

    step("prices against Yahoo's own figures", figures)
    step("market", market)
    step("scan", scan)
    for ticker, what in kinds:
        step(f"look {ticker}, {what}", look(ticker))
    step(f"insiders {first}", inside)
    step(f"track {first}", track)
    step(f"funds {first}", owners)
    step("fund berkshire", one_fund)
    step(f"watch {first}", watch)
    step("value, the DCF with Excel", value)
    return rows, "\n".join(log)
