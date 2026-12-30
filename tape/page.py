"""One HTML file per share: a chart you can move around in, and everything the tool found. Works offline."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import MARKET
from .signals import rsi


def _num(x, n=4):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), n)


def data(a: dict) -> dict:
    d = a["bars"].iloc[-252 * 10:]
    c = a["bars"]["Close"]
    line = lambda s: [_num(v) for v in s.reindex(d.index)]
    rel = None
    if a["bench"] is not None:
        b = a["bench"].reindex(a["bars"].index).ffill()
        rel = line(a["bars"]["Adj Close"] / b)
    big = [dict(day=str(r["date"]), move=_num(r["move"]), market=_num(r["market"]), volume=_num(r["volume"], 1), after=_num(r["after"]), why=". ".join(r.get("why") or []),
                unclear=not r.get("why") and not r.get("fits"), news=r.get("news") or []) for r in (a["big"]["rows"] if a["big"] else [])]
    s = a["snap"]
    return dict(
        ticker=a["ticker"], name=a["name"], currency=a["currency"], base=a["base"], bench=MARKET.get(a["bench_name"], a["bench_name"]), made=str(date.today()),
        day=[str(x.date()) for x in d.index], o=line(a["bars"]["Open"]), h=line(a["bars"]["High"]), l=line(a["bars"]["Low"]), c=line(c), v=[_num(x, 0) for x in d["Volume"]],
        m50=line(c.rolling(50).mean()), m200=line(c.rolling(200).mean()), rsi=line(rsi(c)), rel=rel, big=big, verdict=a["verdict"], notes=a["notes"],
        snap={k: (str(v) if k == "date" else _num(v)) for k, v in s.items()}, trend=a["trend"], mood=dict(label=a["mood"]["label"], checks=a["mood"]["checks"]),
        levels={k: None if v is None else [_num(v[0]), v[1]] for k, v in a["levels"].items()}, band=None if a["band"] is None else [_num(a["band"][1]), _num(a["band"][5])],
        setups=[{**x, "date": str(x["date"]), **{k: _num(x[k]) for k in ("after", "usual", "up", "t")}} for x in a["setups"]], plan={k: v if isinstance(v, (bool, int)) else _num(v) for k, v in a["plan"].items()},
        styles=[dict(name=x["name"], kind=x["kind"], idea=x["idea"], extra=x.get("extra"), fit=x["fit"], passed=x["passed"], known=x["known"], checks=x["checks"]) for x in a["styles"]],
        rules=[dict(rule=r["rule"], now=_num(r["now"], 2), growth=_num(r["growth"]), worst=_num(r["worst"]), sharpe=_num(r["sharpe"], 2), inside=_num(r["inside"]), trades=_num(r["trades"], 1),
                    t=_num(r.get("t"), 1), halves=[_num(x, 2) for x in r["halves"]], since=str(r["since"])) for r in a["rules"]],
        funds=a.get("funds"), flags=a["flags"],
        risk={**{k: _num(a["risk"][k]) for k in ("worst", "skew", "kurt")}, "days": a["risk"]["days"], "since": str(a["risk"]["since"]), "worst_day": str(a["risk"]["worst_day"]), "test": a["risk"]["test"],
              "rows": [{k: _num(v) for k, v in x.items()} for x in a["risk"]["rows"]],
              "drawdown": {k: _num(v) if isinstance(v, float) else str(v) for k, v in a["risk"]["drawdown"].items()}},
        insiders=None if not a["insiders"] else dict({k: a["insiders"][k] for k in ("label", "text", "alarms", "until", "planned_sales", "via")}, trades=[{**r, "price": _num(r["price"]), "part": _num(r["part"]), "since": _num(r["since"])} for r in a["insiders"]["trades"]], other=a["insiders"]["other"][:12]))


def write(a: dict, path: Path) -> None:
    def plain(x):
        if isinstance(x, (np.bool_, np.integer, np.floating)):
            return x.item()
        raise TypeError(type(x))
    text = json.dumps(data(a), default=plain, allow_nan=False).replace("<", "\\u003c").replace("\u2028", "").replace("\u2029", "")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((Path(__file__).parent / "page.html").read_text(encoding="utf-8").replace("/*DATA*/null", text), encoding="utf-8")
