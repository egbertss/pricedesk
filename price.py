#!/usr/bin/env python3
"""Pricedesk. Press Run in VS Code for the menu, or use the terminal:

    python price.py look PLTR          chart page: trend, setups, investor styles, news behind big moves
    python price.py look PLTR --funds  the same, plus which hedge funds own it (first time takes a minute)
    python price.py scan               ranks the watchlist, strongest first
    python price.py watch PLTR,MSFT    live prices, refreshed every minute
    python price.py market             is the market helping or not
    python price.py insiders PLTR      what directors and managers bought and sold (SEC Form 4)
    python price.py track              what is new since last time: insiders, filings, trend changes
    python price.py funds PLTR         which well-known funds own it
    python price.py fund berkshire     what one fund owns, and what it bought and sold
    python price.py value MSFT         DCF, peers and an Excel model, only when you need it
    python price.py email              gives the SEC your e-mail address, needed once for insiders and funds
    python price.py check              tries every function on live data and reports what fails
    python price.py demo               invented companies, no internet needed
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
import webbrowser
from datetime import date, datetime, timedelta

warnings.filterwarnings("ignore", message="urllib3 v2 only supports OpenSSL")  # harmless on the Python that ships with macOS

from desk import config, net  # noqa: E402
from desk.data import DataError  # noqa: E402
from tape import check, engine, funds, insiders, mood, page, signals  # noqa: E402
from tape.demo import DemoFilings, DemoSec, DemoSource  # noqa: E402
from tape.source import Source, clean  # noqa: E402

OUT = config.ROOT / "reports"
STATE = config.ROOT / "history" / "track.json"


def split(text: str | None) -> list[str]:
    return [t.strip().upper() for t in (text or "").split(",") if t.strip()]


def pct(x) -> str:
    return "n/a" if x is None or x != x else f"{x:+.1%}"


def do_look(source, cfg, ticker, sec=None, show=True, filings=None):
    print(f"Reading {ticker}...")
    a = engine.look(source, ticker, cfg, filings=filings, progress=print)
    if sec:
        print("Reading the funds' reports at the SEC...")
        a["funds"], failed = funds.owners(sec, a["name"], cfg, print)
        a["notes"] += failed
    s = a["snap"]
    print(f"\n{a['name']}  {s['price']:,.2f} {a['currency']}  {pct(s['day'])} on {s['date']:%d %b %Y}")
    for x in a["flags"]:
        print(f"  CAREFUL  {x}")
    for x in a["verdict"]:
        print(f"  {x}")
    for x in a["setups"]:
        after = f"next month {pct(x['after'])} on average after {x['count']} earlier cases, any month {pct(x['usual'])}" if x["count"] >= 5 else f"only {x['count']} earlier cases, too few to judge"
        print(f"  Setup  {x['name']}: {after}")
    p = a["plan"]
    print(f"  Size   {p['shares']} shares, stop {p['stop']:,.2f}, loss at the stop {p['loss']:,.0f} {a['base']}")
    x, fall = a["risk"]["rows"][0], a["risk"]["drawdown"]
    print(f"  Risk   one-day 95% value at risk {x['var']:.1%}, expected shortfall {x['es']:.1%}, maximum drawdown {fall['size']:.0%} ({fall['peak']} to {fall['low']})")
    print()
    for x in a["styles"]:
        misses = x["known"] - x["passed"]
        print(f"  {x['name']:38} {x['passed']}/{x['known']}  " + (x["fit"] if x["name"] != "Short seller" else f"{misses} warning sign{'s' if misses != 1 else ''}"))
    for x in a["notes"]:
        print(f"  note   {x}")
    path = OUT / f"{ticker}_{date.today()}.html"
    page.write(a, path)
    print(f"\nSaved reports/{path.name}")
    if show:
        webbrowser.open(path.as_uri())


def do_scan(source, cfg, tickers):
    df, failed = engine.scan(source, tickers or cfg["universe"]["watchlist"], cfg, print)
    if len(df):
        shown = df.copy()
        for k in ("Day", "Month", "3 months", "Year", "From high"):
            shown[k] = shown[k].map(pct)
        shown["Price"], shown["Vol"], shown["RSI"] = shown["Price"].map("{:,.2f}".format), shown["Vol"].map("{:.0%}".format), shown["RSI"].map("{:.0f}".format)
        print("\n" + shown.to_string(index=False))
        print("\nRank: 99 is the strongest price of this list over the last year, recent months counting double. It describes the past, not the future.")
        OUT.mkdir(exist_ok=True)
        df.to_csv(OUT / f"scan_{date.today()}.csv", index=False)
        print(f"Saved reports/scan_{date.today()}.csv")
    for x in failed:
        print(f"  skipped  {x}")


def do_market(source):
    m = mood.read(source)
    print(f"\nMarket: {m['label']}")
    for name, value, ok in m["checks"]:
        print(f"  {({True: 'yes', False: 'NO', None: '?'})[ok]:4}{name}: {value}")
    if m["sectors"]:
        print("\nSectors, strongest over six months first")
        for x in m["sectors"]:
            print(f"  {x['ticker']:5}{x['name']:20}{pct(x['half']):>8} six months {pct(x['month']):>8} month   {'above' if x['above'] else 'BELOW'} its 200-day average")


def do_email(sec=None, ask=input) -> bool:
    """The SEC has no key or account, but it wants to know who is asking."""
    print("The SEC wants a real e-mail address with every request, so it can write to you if the program misbehaves.")
    print("It is saved in strategy.local.toml, which stays on this computer and out of Git. It is sent to the SEC only.")
    text = ask("Your e-mail address (Enter to skip): ").strip()
    if not text:
        return False
    if not funds.good_contact(text):
        print("That does not look like an address the SEC accepts. GitHub addresses are refused.")
        return False
    config.save_local("funds", "contact", text)
    sec = sec or funds.Sec(text)
    sec.__init__(text, sec.folder)
    try:
        insiders.Filings(sec).number("MSFT")
        sec._get("https://data.sec.gov/submissions/CIK0000789019.json")
        print("Saved. The SEC answers.")
    except DataError as e:
        print(f"Saved, but: {e}")
    except Exception as e:
        print(f"Saved, but the SEC did not answer ({type(e).__name__}).")
    return True


def do_check(source, sec, cfg, kinds=None) -> bool:
    print("Trying every function on live data. This takes a few minutes, longer the first time.\n")
    rows, log = check.run(sys.modules[__name__], source, sec, cfg, kinds)
    bad = [r for r in rows if r["state"] != "ok"]
    path = OUT / f"check_{date.today()}.txt"
    OUT.mkdir(exist_ok=True)
    path.write_text(log, encoding="utf-8")
    print(f"\n{len(rows) - len(bad)} of {len(rows)} work." + (f" Not working: {', '.join(r['name'] for r in bad)}." if bad else ""))
    print(f"Everything the functions printed is in reports/{path.name}")
    return not bad


def do_insiders(source, filings, ticker):
    d = clean(source.bars(ticker))
    x = insiders.judge(insiders.get(filings, source, ticker, progress=print), d)
    print(f"\n{ticker}: {x['label']} (from {x['via']})\n  {x['text']}")
    if x["why"]:
        print(f"  note   {x['why']}")
    for r in x["trades"][:25]:
        part = "" if r["part"] is None else f"  {r['part']:.0%} of the holding"
        print(f"  {r['date']}  {'BOUGHT' if r['buy'] else 'sold  '}  {r['who'][:26]:26} {r['role'][:22]:22} {r['shares']:>12,.0f} at {r['price']:>9,.2f}  ${r['value']:>13,.0f}{part}{', for tax' if r['tax'] else ', planned' if r['planned'] else ''}")
    if len(x["trades"]) > 25:
        print(f"  and {len(x['trades']) - 25} older trades")
    for o in x["other"][:10]:
        print(f"  {o['date']}  {'ALARM ' if o['alarm'] else 'filing'}  {o['what']} ({o['form']})")
    if x["missed"]:
        print(f"  {x['missed']} reports could not be read")


def do_track(source, filings, cfg, tickers, state=None):
    """Shows only what changed since the last run. The first run shows the last 30 days."""
    state = state or STATE
    old = json.loads(state.read_text()) if state.exists() else {}
    quiet, why = [], None
    for t in tickers or cfg["universe"]["watchlist"]:
        print(f"  reading {t}", end="\r", flush=True)
        lines, before, via = [], old.get(t, {}), None
        try:
            d = clean(source.bars(t))
            tr = signals.trend(d)["label"]
            if before.get("trend") and before["trend"] != tr:
                lines.append(f"trend   {before['trend']} became {tr}")
            for s in signals.today(d, 1):
                lines.append(f"setup   {s['name']}")
            seen = set(before.get("seen", []))
            if "." not in t:
                x = insiders.judge(insiders.get(filings, source, t, days=100), d)
                via, why = x["via"], x["why"] or why
                if not before or before.get("via", via) != via:  # nothing to compare with yet
                    start = str(date.today() - timedelta(30))
                    seen = {r["acc"] for r in x["trades"] if r["filed"] < start} | {o["acc"] for o in x["other"] if o["date"] < start}
                lines += insiders.fresh(x, seen)
                if x["cluster"] >= 3:
                    lines.insert(0, f"BUYING  {x['cluster']} insiders within 30 days")
                seen |= {r["acc"] for r in x["trades"]} | {o["acc"] for o in x["other"]}
            old[t] = dict(trend=tr, via=via, seen=sorted(seen), run=str(date.today()))
        except DataError as e:
            lines.append(str(e))
        except Exception as e:
            lines.append(f"could not be read ({type(e).__name__}), so it is tried again next time")
        if lines:
            print(f"{t:<20}")
            for x in lines[:12]:
                print(f"    {x}")
        else:
            quiet.append(t)
        state.parent.mkdir(parents=True, exist_ok=True)  # saved after every share, so stopping halfway loses nothing
        state.write_text(json.dumps(old))
    print(" " * 30 + ("\nNothing new: " + ", ".join(quiet) if quiet else ""))
    if why:
        print(f"Insider trades came from Yahoo, without other SEC filings. {why}")


def do_funds(sec, source, cfg, ticker):
    name = source.raw(ticker)["info"].get("longName") or ticker
    print(f"{name.rstrip('.')}. The first run downloads a few large files.")
    rows, failed = funds.owners(sec, name, cfg, print)
    print()
    for x in rows:
        extra = "".join(f", {k} on {x[k]:,.0f} shares" for k in ("calls", "puts") if x[k])
        rank = f", number {x['rank']} in the fund" if x["rank"] else ""
        print(f"  {x['fund']:32} {x['shares']:>14,.0f} shares  {x['weight']:6.2%} of the fund{rank}  {x['change']}{extra}")
    missing = [x[0] for x in cfg["funds"]["list"] if x[0] not in [r["fund"] for r in rows]]
    if rows and not failed and missing:
        print("  Not reported by: " + ", ".join(missing))
    if not rows:
        print("  None of these funds reported it. If you expected one, the SEC may write the company name differently.")
    else:
        print(f"\nPositions on {rows[0]['period']}. Shorts, cash and foreign shares are never shown, so a holding can be half of a hedge.")
    for x in failed:
        print(f"  skipped  {x}")


def do_fund(sec, cfg, label):
    x = funds.top(sec, label, cfg)
    print(f"\n{x['fund']}: {x['count']:,} US shares worth ${x['total'] / 1e9:,.1f}bn on {x['period']}, reported {x['filed']}")
    for k, r in enumerate(x["rows"], 1):
        print(f"  {k:2}  {r['name'][:36]:36} {r['weight']:6.1%}  {r['change']}")
    if x["index"] > .001:
        print(f"  Index funds are left out of this list. They are {x['index']:.1%} of the total.")
    if x["gone"]:
        print("  Sold out: " + ", ".join(x["gone"]))


def do_watch(source, cfg, tickers, every=60, rounds=None):
    """Prints a line per ticker every minute and says when a price passes a level that matters. Ctrl+C stops it."""
    marks, seen, k, last, still = {}, set(), 0, None, 0
    for t in tickers or cfg["universe"]["watchlist"][:8]:
        try:
            d = clean(source.bars(t))
            d = d[d.index < str(date.today())]  # only finished days set the levels
            marks[t] = [("above its 55-day high", float(d["High"].iloc[-55:].max()), 1), ("below its 20-day low", float(d["Low"].iloc[-20:].min()), -1),
                        ("below its 200-day average", float(d["Close"].iloc[-200:].mean()), -1), float(signals.atr(d).iloc[-1])]
        except DataError as e:
            print(f"  skipped  {e}")
    if not marks:
        return
    print("Yahoo prices, live or up to 15 minutes late. Stop with Ctrl+C.")
    try:
        while rounds is None or k < rounds:
            print(f"\n{datetime.now():%H:%M}")
            prices = {}
            for t, m in marks.items():
                try:
                    x = source.now(t)
                except DataError as e:
                    print(f"  {e}")
                    continue
                prices[t] = x["price"]
                move = x["price"] - x["before"]
                note = [text for text, level, side in m[:3] if (x["price"] - level) * side > 0]
                if abs(move) > 1.5 * m[3]:
                    note.append(f"moved {abs(move) / m[3]:.1f} normal days")
                new = [n for n in note if (t, n.split(" normal")[0][:12]) not in seen]
                seen.update((t, n.split(" normal")[0][:12]) for n in note)
                print(f"  {t:8}{x['price']:>12,.2f} {pct(x['price'] / x['before'] - 1):>7}   {'NEW: ' + ', '.join(new) if new else ', '.join(note)}")
            still = still + 1 if prices and prices == last else 0
            last = prices
            if still >= 3:
                print("\nNo price has moved for three rounds, so the market is probably closed. Stopped.")
                return
            k += 1
            if rounds is None or k < rounds:
                time.sleep(every)
    except KeyboardInterrupt:
        print("\nStopped.")


def do_value(source, cfg, ticker, peers=None):
    """The full valuation from my stockdesk project."""
    from desk import charts, engine as deep, excel, report
    a = deep.analyse(source, ticker, cfg, peers or None)
    c = a["c"]
    print(f"\n{c.name}: price {report.num(c.price)} {c.quote_ccy}, fair value {report.num(a['fair'])} ({pct(a['metrics']['upside'])})")
    for k in a["used"]:
        print(f"  {k.upper():7} {report.num(a['methods'][k])}")
    for n in a["notes"]:
        print(f"  note  {n}")
    OUT.mkdir(exist_ok=True)
    stem = f"{ticker}_{date.today()}_value"
    pictures = charts.write(a, OUT, stem)
    (OUT / f"{stem}.md").write_text(report.company(a, cfg, pictures), encoding="utf-8")
    print(f"Saved reports/{stem}.md")
    if a["dcf"] or a["comps"]["rows"]:
        path, k = OUT / f"{stem}.xlsx", 1
        while path.exists():  # you may have worked in the last one
            k += 1
            path = OUT / f"{stem}_{k}.xlsx"
        excel.write(a, cfg, path, [OUT / x for x in pictures.values()])
        print(f"Saved reports/{path.name}")


def demo(cfg, show=True):
    source, sec = DemoSource(), DemoSec()
    do_scan(source, cfg, ["ALPHA.AS", "BRAVO.L", "CHARLIE.PA", "DELTA.MI", "ECHO.AS", "FOX.AS", "GOLF.AS", "INDIA.AS"])
    do_market(source)
    cfg = {**cfg, "funds": {**cfg["funds"], "list": [x for x in cfg["funds"]["list"] if x[2] in ("berkshire", "citadel")]}}
    do_look(source, cfg, "ALPHA.AS", sec, show, DemoFilings())


def menu(source, sec, cfg):
    print(__doc__.split("\n")[0])
    options = [("look", "Look at one share"), ("scan", "Rank the watchlist"), ("market", "Mood of the market"), ("watch", "Live prices"), ("insiders", "Insider trades"), ("track", "What is new on the watchlist"), ("funds", "Which funds own it"), ("value", "DCF and Excel")]
    for k, (_, text) in enumerate(options, 1):
        print(f"  {k}  {text}")
    pick = input("Number: ").strip()
    if pick not in map(str, range(1, len(options) + 1)):
        return print("Nothing chosen.")
    command = options[int(pick) - 1][0]
    ticker = "" if command in ("scan", "market", "track") else input("Ticker: ").strip().upper()
    if command in ("look", "insiders", "funds", "value") and not ticker:
        return print("No ticker given.")
    act(source, sec, cfg, command, ticker)


def act(source, sec, cfg, command, target, with_funds=False, show=True, peers=None):
    if command == "look":
        for t in split(target):
            do_look(source, cfg, t, sec if with_funds else None, show, insiders.Filings(sec))
    elif command == "scan":
        do_scan(source, cfg, split(target))
    elif command == "insiders":
        for t in split(target):
            do_insiders(source, insiders.Filings(sec), t)
    elif command == "track":
        do_track(source, insiders.Filings(sec), cfg, split(target))
    elif command == "watch":
        do_watch(source, cfg, split(target))
    elif command == "market":
        do_market(source)
    elif command == "funds":
        do_funds(sec, source, cfg, target.upper())
    elif command == "fund":
        do_fund(sec, cfg, target)
    elif command == "value":
        do_value(source, cfg, target.upper(), peers)
    elif command == "demo":
        demo(cfg, show)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", nargs="?", choices=["look", "scan", "insiders", "track", "email", "check", "watch", "market", "funds", "fund", "value", "demo"])
    ap.add_argument("ticker", nargs="?", default="", help="Yahoo ticker, or several with commas. For 'fund' the name of a fund")
    ap.add_argument("--funds", action="store_true", help="with look: also read the hedge funds' reports")
    ap.add_argument("--peers", help="with value: comma separated competitors")
    ap.add_argument("--fresh", action="store_true", help="ignore the cache and download again")
    ap.add_argument("--no-open", action="store_true", help="do not open the page in the browser")
    args = ap.parse_args()
    net.install()
    cfg = config.load()
    source, sec = Source(0 if args.fresh else cfg["data"]["cache_hours"]), funds.Sec(cfg["funds"]["contact"])
    if args.command in ("look", "insiders", "funds", "fund", "value") and not args.ticker:
        ap.error(f"{args.command} needs a {'fund' if args.command == 'fund' else 'ticker'}")
    try:
        if args.command is None:
            menu(source, sec, cfg)
        elif args.command == "email":
            do_email(sec)
        elif args.command == "check":
            sys.exit(0 if do_check(source, sec, cfg) else 1)
        else:
            if (args.command in ("insiders", "track", "funds", "fund") or args.funds) and not funds.good_contact(sec.contact) and sys.stdin.isatty():
                do_email(sec)
            act(source, sec, cfg, args.command, args.ticker, args.funds, not args.no_open, split(args.peers))
    except DataError as e:
        sys.exit(f"\n{e}")


if __name__ == "__main__":
    main()
