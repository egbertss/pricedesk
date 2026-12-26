"""Run with: python -m pytest"""
import importlib.util
import io
import json
import sys
import types
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from desk import config  # noqa: E402
from desk.data import DataError, load  # noqa: E402
from tape import engine, funds, insiders, mood, page, rules, signals, styles  # noqa: E402
from tape.demo import DemoFilings as DemoFilings_, DemoSec, DemoSource  # noqa: E402
from tape.source import Source, clean  # noqa: E402

CFG = config.load(local=False)
TABLE = b"""<?xml version="1.0"?><informationTable xmlns="http://www.sec.gov/edgar/document/thirteenf/informationtable">
<infoTable><nameOfIssuer>ALPHABET INC</nameOfIssuer><titleOfClass>CAP STK CL A</titleOfClass><value>300</value><shrsOrPrnAmt><sshPrnamt>3</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
<infoTable><nameOfIssuer>ALPHABET INC</nameOfIssuer><titleOfClass>CAP STK CL C</titleOfClass><value>200</value><shrsOrPrnAmt><sshPrnamt>2</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt></infoTable>
<infoTable><nameOfIssuer>ALPHABET INC</nameOfIssuer><value>900</value><shrsOrPrnAmt><sshPrnamt>9</sshPrnamt><sshPrnamtType>SH</sshPrnamtType></shrsOrPrnAmt><putCall>Put</putCall></infoTable>
</informationTable>"""


@pytest.fixture(scope="module")
def cli():
    spec = importlib.util.spec_from_file_location("price_cli", ROOT / "price.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def bars(close, start="2015-01-01"):
    s = pd.Series(np.asarray(close, float), pd.bdate_range(start, periods=len(close)))
    return pd.DataFrame({**{k: s for k in ("Open", "High", "Low", "Close", "Adj Close")}, "Volume": 1e6})


def walk(n=1500, seed=0, drift=0.0003):
    return bars(100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, 0.015, n))))


def test_indicators_on_known_cases():
    up = bars(np.arange(1, 301))
    assert signals.rsi(up["Close"]).iloc[-1] == 100 and signals.rsi(bars(np.arange(300, 0, -1))["Close"]).iloc[-1] == 0
    assert signals.atr(up).iloc[-1] == pytest.approx(1) and signals.adx(up).iloc[-1] == pytest.approx(100)
    d = bars([10, 10, 10])
    d["High"], d["Low"] = [11, 11, 15], [9, 9, 12]  # gap up: the range counts from the last close
    assert signals.atr(d, 1).tolist() == pytest.approx([2, 2, 5])


def test_trend_labels():
    assert signals.trend(bars(100 * 1.001 ** np.arange(400)))["label"] == "Uptrend"
    assert signals.trend(bars(100 * 0.999 ** np.arange(400)))["label"] == "Downtrend"
    assert signals.trend(bars(np.ones(100)))["score"] is None


def test_nothing_looks_ahead():
    """Signals and positions for a day must not change when later prices arrive."""
    d = walk()
    early = d.iloc[:1200]
    pd.testing.assert_frame_equal(signals.setups(d).iloc[:1200], signals.setups(early))
    now, before = rules.rules(d), rules.rules(early)
    for k in now:  # the last month of the short history is still running
        end = 1200 - 25
        np.testing.assert_allclose(now[k].iloc[:end], before[k].iloc[:end], err_msg=k)


def test_a_rule_earns_from_the_next_day_and_pays_costs():
    d = bars([100, 110, 121, 121])
    r, held = rules.returns(d, pd.Series([0, 1, 0, 0], d.index, dtype=float), 0.001)
    assert held.tolist() == [0, 0, 1, 0] and r.tolist() == pytest.approx([0, 0, 0.10 - 0.001, -0.001])


def test_no_rule_wins_on_random_prices():
    """Under pure chance the t-value should rarely pass 2.7."""
    t = [r["t"] for seed in range(12) for r in rules.run(walk(2000, seed), 0.0)[1:] if not np.isnan(r["t"])]
    assert np.mean(np.abs(t) > 2.7) < 0.06 and abs(np.mean(t)) < 0.6


def test_turtle_by_hand():
    d = bars([100] * 60 + [105, 106, 107, 90, 90])
    x = rules.turtle(d)
    assert x.iloc[59] == 0 and x.iloc[60:63].tolist() == [1, 1, 1] and x.iloc[63] == 0


def test_evidence_counts_separate_cases():
    d = bars(np.r_[np.full(300, 100.0), np.tile(np.r_[np.full(20, 100.0), np.full(20, 110.0)], 10)])
    flag = pd.Series(False, d.index)
    flag.iloc[[319 + 40 * k for k in range(9)]] = True
    x = signals.evidence(d, flag)
    assert x["count"] == 9 and x["after"] == pytest.approx(0.10) and x["up"] == 1


def test_position_size():
    d = bars(np.full(300, 50.0))
    d["High"], d["Low"] = 51.0, 49.0  # normal day 2, so the stop sits 4 below
    p = signals.plan(d, CFG, to_base=0.5)
    # risk 100 / (4 x 0.5) = 50 shares, but 20% of 10,000 / 25 = 80 shares, so the risk decides
    assert (p["stop"], p["shares"], p["loss"], p["capped"]) == (pytest.approx(46), 50, pytest.approx(100), False)


def test_levels_need_three_turns():
    wave = 100 + 10 * np.sin(np.arange(400) / 8)
    x = signals.levels(bars(wave))
    assert x["support"][0] == pytest.approx(90, abs=1) and x["resistance"][0] == pytest.approx(110, abs=1)


def test_style_figures_by_hand(tmp_path):
    source = DemoSource()
    c, d = load(source, "ALPHA.AS", tmp_path), clean(source.bars("ALPHA.AS"))
    n = styles.numbers(c, d, source.earnings("ALPHA.AS"))
    # Alpha: profit (2400 x 18% - 36) x 75% = 297m, value 60 x 100m, equity 70% of sales
    assert n["pe"] == pytest.approx(6000 / 297) and n["pb"] == pytest.approx(6000 / 1680) and n["roe"][-1] == pytest.approx(297 / 1680)
    assert n["owner_yield"] == pytest.approx(297 / 6000) and n["net_debt_years"] == pytest.approx(500 / 297)
    got = {x["name"]: x for x in styles.everything(d, None, True, c, [], 0.032, 1e8)}
    assert got["Warren Buffett"]["fit"] == "Fits" and got["Benjamin Graham"]["fit"] == "Does not fit"
    assert all(0 <= x["passed"] <= x["known"] <= x["total"] for x in got.values())


def test_quarter_growth():
    t = date.today()
    r = [dict(date=str(t - timedelta(91 * k + 5)), actual=a) for k, a in enumerate((1.5, 1, 1, 1, 1.0))]
    assert styles.quarter_growth(r) == pytest.approx(0.5) and np.isnan(styles.quarter_growth(r[:3]))


def test_market_split():
    rng, idx = np.random.default_rng(2), pd.bdate_range("2024-01-01", periods=300)
    m = rng.normal(0, .01, 300)
    d = bars(np.exp(np.cumsum(1.5 * m)))
    x = styles.risk_split(d.set_axis(idx), pd.Series(np.exp(np.cumsum(m)), idx))
    assert x["beta"] == pytest.approx(1.5) and x["own_share"] == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("a, b", [("Microsoft Corporation", "MICROSOFT CORP"), ("Amazon.com, Inc.", "AMAZON COM INC"), ("The Coca-Cola Company", "COCA COLA CO"), ("The Walt Disney Company", "DISNEY WALT CO"),
                                  ("Eli Lilly and Company", "LILLY ELI & CO"), ("JPMorgan Chase & Co.", "JPMORGAN CHASE & CO."), ("Palantir Technologies Inc.", "PALANTIR TECHNOLOGIES INC"), ("Berkshire Hathaway Inc.", "BERKSHIRE HATHAWAY INC DEL")])
def test_company_names_match(a, b):
    assert funds._find({funds.plain(b): "hit", "OTHER": "miss"}, a) == "hit"


def test_fund_report_is_read_once_and_compared(tmp_path, monkeypatch):
    calls = []

    def get(self, url):
        calls.append(url)
        if "submissions" in url:
            return json.dumps(dict(name="CITADEL ADVISORS LLC", filings=dict(recent=dict(form=["4", "13F-HR/A", "13F-HR", "13F-HR"], accessionNumber=["1", "2", "0-26-3", "0-26-2"],
                              reportDate=["", "2026-09-30", "2026-09-30", "2026-06-30"], filingDate=["", "", "2026-11-14", "2026-08-14"])))).encode()
        if url.endswith("index.json"):
            return json.dumps(dict(directory=dict(item=[dict(name="primary_doc.xml"), dict(name="table.xml")]))).encode()
        return TABLE if "0263" in url else TABLE.replace(b">3<", b">1<")
    monkeypatch.setattr(funds.Sec, "_get", get)
    sec = funds.Sec("a@b.c", tmp_path)
    cfg = {"funds": {"list": [["Citadel (Griffin)", 1423053, "citadel"], ["Wrong", 5, "berkshire"]]}}
    rows, failed = funds.owners(sec, "Alphabet Inc.", cfg)
    assert (rows[0]["shares"], rows[0]["value"], rows[0]["puts"], rows[0]["change"]) == (5, 500, 9, "+67%")
    assert rows[0]["weight"] == 1 and "belongs to CITADEL" in failed[0]
    n = len(calls)
    funds.top(sec, "citadel", cfg)
    assert len(calls) == n


def test_bars_from_yahoo(monkeypatch, tmp_path):
    idx = pd.to_datetime(["2026-01-02", "2026-01-05"]).tz_localize("America/New_York")
    h = pd.DataFrame({"Open": [1., 0], "High": [2., 2], "Low": [1., 1], "Close": [2., 3], "Adj Close": [2., 3], "Volume": [5, 5]}, idx)
    asked = []
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda t: types.SimpleNamespace(history=lambda **k: asked.append(k) or h)))
    s = Source(12, tmp_path)
    s.bars("MSFT")
    d = clean(s.bars("MSFT"))
    assert len(asked) == 1 and asked[0]["period"] == "max" and d["Open"].iloc[1] == 3 and d["High"].iloc[1] == 3
    with pytest.raises(DataError):
        s.bars("../secret")


@pytest.mark.parametrize("ticker", ["ALPHA.AS", "BRAVO.L", "DELTA.MI", "ECHO.AS", "FOX.AS", "GOLF.AS", "HOTEL.AS", "SPY"])
def test_every_kind_of_share_gives_a_page(ticker, tmp_path):
    a = engine.look(DemoSource(), ticker, CFG)
    a["name"] = "</script><script>alert(1)</script>"
    page.write(a, tmp_path / "x.html")
    text = (tmp_path / "x.html").read_text(encoding="utf-8")
    assert "/*DATA*/" not in text and "alert(1)</script>" not in text and text.count("<script>") == 1
    assert len(a["verdict"]) >= 3 and (a["company"] is None) == (ticker == "SPY")


def test_mood_and_scan():
    assert mood.read(DemoSource())["label"] == "Risk on"
    df, failed = engine.scan(DemoSource(), ["ALPHA.AS", "DELTA.MI", "NOPE"], CFG)
    assert df["Ticker"].iloc[0] == "ALPHA.AS" and len(df) == 2 and len(failed) == 1


def test_watch_warns_once(cli, capsys, monkeypatch):
    s = DemoSource()
    price = float(s.bars("ALPHA.AS")["Close"].iloc[-1])
    monkeypatch.setattr(s, "now", lambda t: dict(price=price * 1.2, before=price, high=0, low=0, currency="EUR"))
    cli.do_watch(s, CFG, ["ALPHA.AS"], every=0, rounds=2)
    out = capsys.readouterr().out
    assert out.count("NEW: ") == 1 and out.count("above its 55-day high") == 2


def test_value_on_request(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    cli.do_value(DemoSource(), CFG, "ALPHA.AS", ["BRAVO.L", "CHARLIE.PA"])
    cli.do_value(DemoSource(), CFG, "ALPHA.AS", ["BRAVO.L", "CHARLIE.PA"])
    assert len(list(tmp_path.glob("*.xlsx"))) == 2


FORM4 = b"""<?xml version="1.0"?><ownershipDocument><documentType>4</documentType><issuer><issuerCik>0000000007</issuerCik></issuer>
<reportingOwner><reportingOwnerId><rptOwnerCik>1</rptOwnerCik><rptOwnerName>DOE JANE</rptOwnerName></reportingOwnerId><reportingOwnerRelationship><isDirector>1</isDirector><isOfficer>true</isOfficer><officerTitle>Chief Executive Officer</officerTitle></reportingOwnerRelationship></reportingOwner>
<aff10b5One>0</aff10b5One><nonDerivativeTable>%s</nonDerivativeTable></ownershipDocument>"""


def row(code, day, n, price, left):
    return (f"<nonDerivativeTransaction><transactionDate><value>{day}</value></transactionDate><transactionCoding><transactionCode>{code}</transactionCode></transactionCoding><transactionAmounts>"
            f"<transactionShares><value>{n}</value></transactionShares><transactionPricePerShare><value>{price}</value></transactionPricePerShare></transactionAmounts>"
            f"<postTransactionAmounts><sharesOwnedFollowingTransaction><value>{left}</value></sharesOwnedFollowingTransaction></postTransactionAmounts></nonDerivativeTransaction>").encode()


class Wire:
    """Stands in for the SEC."""
    def __init__(self, folder, reports, extra=()):
        t = str(date.today() - timedelta(5))
        self.folder, self.asked, self.reports = folder, [], reports
        rows = [("4", f"0-{k}", t, "xslF345X05/doc.xml", "") for k in range(len(reports))] + list(extra)
        self.list = dict(zip(("form", "accessionNumber", "filingDate", "primaryDocument", "items"), map(list, zip(*rows))))

    def _get(self, url):
        self.asked.append(url)
        if url.endswith("company_tickers.json"):
            return json.dumps({"0": dict(cik_str=7, ticker="ABC", title="Abc")}).encode()
        if "submissions" in url:
            return json.dumps(dict(filings=dict(recent=self.list))).encode()
        assert "xsl" not in url
        return self.reports[int(url.split("/")[-2][1:])]


def test_insider_trades(tmp_path):
    day = str(date.today() - timedelta(7))
    a = FORM4 % (row("P", day, 100, 10, 1100) + row("P", day, 100, 12, 1200) + row("M", day, 500, 1, 1700) + row("F", day, 50, 11, 1650))
    twin = a.replace(b"DOE JANE", b"DOE FUND LP")
    other = (FORM4 % row("S", day, 30, 20, 70)).replace(b">0</aff10b5One", b">1</aff10b5One").replace(b"DOE JANE", b"ROE")
    elsewhere = a.replace(b"0000000007", b"0000000099")
    sec = Wire(tmp_path, [a, twin, other, elsewhere], [("8-K", "0-90", day, "", "3.01,9.01"), ("8-K", "0-91", day, "", "7.01"), ("424B5", "0-92", day, "", "")])
    f = insiders.Filings(sec)
    x = insiders.judge(insiders.read(f, "ABC"))
    assert [(r["who"], r["buy"], r["shares"], r["value"], r["planned"]) for r in x["trades"]] == [("Doe Jane", True, 200, 2200, False), ("Roe", False, 30, 600, True)]
    assert x["trades"][0]["part"] == pytest.approx(0.2) and x["trades"][1]["part"] == pytest.approx(0.3)
    assert [o["code"] for o in x["alarms"]] == ["3.01"] and x["offers"] == 1
    n = len(sec.asked)
    insiders.read(f, "ABC")
    assert len(sec.asked) == n
    with pytest.raises(DataError):
        f.number("NOPE")


def test_several_buyers_count_as_a_cluster():
    t = date.today()
    trade = lambda who, ago: dict(date=str(t - timedelta(ago)), who=who, buy=True, shares=10, value=1e5, left=20, planned=False, tax=False)
    base = dict(other=[])
    assert insiders.judge(dict(base, trades=[trade("a", 5), trade("b", 15), trade("c", 30)]))["cluster"] == 3
    assert insiders.judge(dict(base, trades=[trade("a", 5), trade("a", 15), trade("c", 60)]))["cluster"] == 1


def test_losses_never_fit_a_value_investor(tmp_path):
    source = DemoSource()
    c, d = load(source, "GOLF.AS", tmp_path), clean(source.bars("GOLF.AS"))
    got = {x["name"]: x for x in styles.everything(d, None, True, c, [], 0.03, 1e8)}
    for name in ("Peter Lynch", "Benjamin Graham", "Warren Buffett"):
        assert got[name]["fit"] == "Does not fit", name
    c.cash = 1e8  # burns 87m a year
    snap = dict(price=0.7, atr=0.09, vol_year=1.6, traded=5e5)
    text = " ".join(styles.flags(c, styles.numbers(c, d, []), snap, 1.0, dict(alarms=[dict(code="4.02", what="Old", date="2026-06-12", form="8-K"), dict(code="3.01", what="Warning", date="2026-12-16", form="8-K")], offers=3), 44))
    assert all(w in text for w in ("one dollar 44 trading days", "about 13% on a normal day", "getting out", "burns cash", "2026-12-16", "3 offerings", "2026-06-12 that its older accounts"))


def test_growth_starts_at_the_first_profit():
    assert styles._growth(np.array([-370, 200, 450, 1800.0])) == pytest.approx(2) and np.isnan(styles._growth(np.array([-3, -2, 1.0])))


def test_track_shows_news_once(cli, capsys, tmp_path):
    day = str(date.today() - timedelta(4))

    class S(DemoSource):
        def bars(self, t):
            return super().bars("BRAVO.L")
    f = insiders.Filings(Wire(tmp_path, [FORM4 % row("P", day, 100, 10, 1100)], [("8-K", "0-90", day, "", "3.01")]))
    for k in range(2):
        cli.do_track(S(), f, CFG, ["ABC"], tmp_path / "s.json")
        out = capsys.readouterr().out
        assert ("BOUGHT" in out and "ALARM" in out) == (k == 0)


def test_contact_address(cli, tmp_path, monkeypatch):
    ok = {"a.b@gmail.com": 1, "x@student.example.edu": 1, "egbertss@users.noreply.github.com": 0, "": 0, "nonsense": 0, 'a"b@c.com': 0, "me@example.com": 0}
    assert {k: int(funds.good_contact(k)) for k in ok} == ok
    p = tmp_path / "strategy.local.toml"
    p.write_text("# mine\n[trade]\naccount = 5000\n")
    config.save_local("funds", "contact", "a@b.com", p)
    config.save_local("funds", "contact", "c@d.com", p)
    config.save_local("trade", "note", "x", p)
    got = config.tomllib.loads(p.read_text())
    assert got == dict(trade=dict(account=5000, note="x"), funds=dict(contact="c@d.com")) and "# mine" in p.read_text()
    saved = []
    monkeypatch.setattr(cli.config, "save_local", lambda *a: saved.append(a))
    monkeypatch.setattr(funds.Sec, "_get", lambda self, url: b'{"0": {"cik_str": 1, "ticker": "MSFT"}}')
    assert not cli.do_email(funds.Sec("", tmp_path), lambda _: "x@users.noreply.github.com") and not saved
    assert cli.do_email(funds.Sec("", tmp_path), lambda _: " a@b.com ") and saved == [("funds", "contact", "a@b.com")]


def test_a_refusal_is_explained_and_not_repeated(monkeypatch, tmp_path):
    asked = []
    page_ = types.SimpleNamespace(status_code=403, text="Your Request Originates from an Undeclared Automated Tool")
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=lambda *a, **k: asked.append(1) or page_))
    sec = funds.Sec("a@b.com", tmp_path)
    for _ in range(3):
        with pytest.raises(funds.Refused, match="price.py email"):
            sec._get("https://www.sec.gov/x")
    assert len(asked) == 1
    rows, failed = funds.owners(sec, "Alphabet Inc.", CFG)
    assert rows == [] and len(failed) == 1


def test_yahoo_steps_in_for_the_sec(cli, monkeypatch, tmp_path, capsys):
    day = pd.Timestamp(date.today() - timedelta(9))
    df = pd.DataFrame([dict(Shares=100, Value=1000., Text="Purchase at price 10.00 per share.", Insider="DOE JANE", Position="Officer", **{"Start Date": day}),
                       dict(Shares=50, Value=600., Text="Sale at price 12.00 per share.", Insider="ROE", Position="Director", **{"Start Date": day}),
                       dict(Shares=900, Value=0., Text="Stock Award(Grant) at price 0.00 per share.", Insider="ROE", Position="Director", **{"Start Date": day})])
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(Ticker=lambda t: types.SimpleNamespace(insider_transactions=df)))
    source = Source(12, tmp_path)
    x = insiders.judge(insiders.get(insiders.Filings(funds.Sec("", tmp_path)), source, "ABC"))
    assert x["via"] == "Yahoo" and "email" in x["why"] and [(r["who"], r["buy"], r["price"]) for r in x["trades"]] == [("Doe Jane", True, 10), ("Roe", False, 12)]
    x["trades"] = x["trades"][1:]
    assert "plan" not in insiders.judge(x)["text"]
    monkeypatch.setattr(source, "bars", lambda t: DemoSource().bars("BRAVO.L"))
    cli.do_insiders(source, insiders.Filings(funds.Sec("", tmp_path)), "ABC")
    assert "from Yahoo" in capsys.readouterr().out


def test_tax_sales_plans_and_titles():
    """Managers often sell on the day shares vest, only to pay tax. Some put their title under the remarks."""
    note = lambda x, k: x.replace(b"</transactionCoding>", b'<footnoteId id="%s"/></transactionCoding>' % k)
    body = note(row("S", "2026-11-20", 100, 146, 900), b"F1") + note(row("S", "2026-11-20", 50, 146, 850), b"F2") + row("S", "2026-11-20", 7, 146, 843)
    raw = (FORM4 % body).replace(b"Chief Executive Officer", b"See Remarks").replace(b">0</aff10b5One", b">1</aff10b5One").replace(
        b"</ownershipDocument>", b'<footnotes><footnote id="F1">Automatic sales of shares to cover required tax withholding obligations.</footnote>'
        b'<footnote id="F2">Under a Rule 10b5-1 trading plan.</footnote></footnotes><remarks>Officer title: President and U.S. Chair. This Form 4 has been compiled based on records.</remarks></ownershipDocument>')
    x = insiders.parse(raw)
    assert x["role"] == "President and U.S. Chair" and [(t["tax"], t["plan"]) for t in x["trades"]] == [(True, False), (False, True), (False, False)]


def test_selling_outweighs_one_buyer():
    day = str(date.today() - timedelta(9))
    t = lambda who, buy, value, tax=False: dict(date=day, who=who, buy=buy, shares=10, value=value, left=20, planned=buy, tax=tax)
    x = insiders.judge(dict(other=[], trades=[t("Ann Example", True, 1e8), t("A", False, 2e8), t("B", False, 9e8, True)]))
    assert x["label"].startswith("Mixed") and x["sold"] == 2e8 and "900.0m was sold only to pay tax" in x["text"] and "under a plan" in x["text"]


def test_late_accounts_that_arrived(tmp_path):
    ago = lambda k: str(date.today() - timedelta(k))
    f = insiders.Filings(Wire(tmp_path, [], [("NT 10-Q", "0-1", ago(22), "", ""), ("10-Q", "0-2", ago(17), "", ""), ("8-K", "0-3", ago(200), "", "4.02"), ("NT 10-Q", "0-4", ago(300), "", "")]))
    x = insiders.judge(insiders.read(f, "ABC"))
    assert [o["code"] for o in x["alarms"]] == ["4.02", "late", "late"] and ago(17) in x["alarms"][1]["what"]


def test_what_remains_can_never_fall_over_100_percent():
    idx, rng = pd.bdate_range("2024-01-01", periods=300), np.random.default_rng(3)
    m = rng.normal(0, .01, 300)
    d = bars(np.exp(np.cumsum(m - 0.01 + rng.normal(0, .05, 300)))).set_axis(idx)
    x = styles.risk_split(d, pd.Series(np.exp(np.cumsum(m)), idx))
    assert -1 < x["own_year"] < -0.5


def test_check_finds_what_is_broken(cli, monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "OUT", tmp_path)
    monkeypatch.setattr(cli.check.insiders, "Filings", lambda sec: cli.DemoFilings())

    class Fixed(DemoFilings_):
        """Trades at the price of the day."""
        def form4(self, cik, x):
            f = super().form4(cik, x)
            d = DemoSource().bars("ALPHA.AS")
            for t in f["trades"]:
                k = d.index.searchsorted(pd.Timestamp(t["date"]))
                t.update(date=str(d.index[k].date()), price=float(d["Close"].iloc[k]))
            return f
    monkeypatch.setattr(cli.check.insiders, "Filings", lambda sec: Fixed())
    cfg = {**CFG, "funds": {**CFG["funds"], "list": [x for x in CFG["funds"]["list"] if x[2] in ("berkshire", "citadel")]}}
    kinds = [("ALPHA.AS", "a"), ("ECHO.AS", "b"), ("SPY", "c")]
    source = DemoSource()
    rows, _ = cli.check.run(cli, source, DemoSec(), cfg, kinds, lambda x: None)
    bad = [(r["name"], r["note"]) for r in rows if r["state"] != "ok"]
    assert [b[0] for b in bad] in ([], ["track ALPHA.AS"]), bad
    assert len(rows) == 12
    monkeypatch.setattr(source, "averages", lambda t: dict(fifty=1, twohundred=1, high=1))
    monkeypatch.setattr(source, "now", lambda t: 1 / 0)
    rows, log = cli.check.run(cli, source, DemoSec(), cfg, kinds, lambda x: None)
    bad = {r["name"]: r["note"] for r in rows if r["state"] != "ok"}

    class Dead(DemoSource):
        """No internet: nothing may be called ok."""
        def bars(self, t):
            raise DataError("no internet")
        raw = now = averages = series = bars

    class DeadSec:
        def reports(self, *a):
            raise funds.Refused("no internet")
    rows, _ = cli.check.run(cli, Dead(), DeadSec(), cfg, kinds, lambda x: None)
    assert [r["name"] for r in rows if r["state"] == "ok"] == []
    assert "against 1.00 at Yahoo" in bad["prices against Yahoo's own figures"] and "ZeroDivisionError" in bad["watch ALPHA.AS"] and "===== watch" in log


def test_watch_stops_when_the_market_is_closed(cli, capsys):
    cli.do_watch(DemoSource(), CFG, ["ALPHA.AS"], every=0)  # the demo price never moves
    assert "probably closed" in capsys.readouterr().out


def test_index_funds_are_not_shown_as_ideas():
    hold = {"ISHARES": dict(shares=9, value=900., calls=0, puts=0), "ALPHABET": dict(shares=1, value=100., calls=0, puts=0)}
    sec = types.SimpleNamespace(reports=lambda *a: [dict(period="2026-09-30", filed="2026-11-14", holdings=hold)])
    x = funds.top(sec, "berkshire", CFG)
    assert [r["name"] for r in x["rows"]] == ["Alphabet"] and x["index"] == pytest.approx(0.9)


def test_growth_over_half_does_not_make_a_share_cheap(tmp_path):
    source = DemoSource()
    c, d = load(source, "ALPHA.AS", tmp_path), clean(source.bars("ALPHA.AS"))
    for growth, peg in ((1.78, "2.7"), (0.0, "n/a"), (0.27, "5.1")):
        n = dict(styles.numbers(c, d, []), pe=136.7, profit_growth=growth, loss=False)
        assert next(x for x in styles.business_styles(c, n, .05) if x["name"] == "Peter Lynch")["checks"][0][1] == peg


def test_downloads_do_not_wait_on_dead_addresses():
    import socket
    from desk import net
    v6, v4 = (socket.AF_INET6, 1, 6, "", ("::1", 443)), (socket.AF_INET, 1, 6, "", ("1.2.3.4", 443))
    assert net._ipv4_first(lambda *a: [v6, v6, v4])("x", 443) == [v4, v6, v6] and net._limits(60) == (5, 20)
    import requests
    tries, page = [], types.SimpleNamespace(url="https://dead.example/x")

    def dead(self, request, **k):
        tries.append(k["timeout"])
        raise requests.ConnectTimeout("no answer")
    for _ in range(6):
        with pytest.raises(requests.ConnectionError):
            net._careful(dead)(None, page, timeout=60)
    assert len(tries) == 3
