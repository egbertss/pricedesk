"""Pictures for the report. Skipped quietly when matplotlib is not installed."""
from __future__ import annotations

from pathlib import Path

import numpy as np

BLUE, WASH, WASH2, INK, SOFT, GRID = "#257de0", "#cce3fd", "#84b9f3", "#191919", "#666666", "#e4e4e4"


def _axes(size, title, sub):
    import logging
    import matplotlib
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=size, dpi=160)
    fig.patch.set_facecolor("white")
    for k in ("top", "right", "left"):
        ax.spines[k].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, labelsize=9, length=0)
    ax.set_axisbelow(True)
    fig.text(0.02, 0.965, title, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 0.905, sub, fontsize=9.5, color=SOFT, va="top")
    return plt, fig, ax


def _save(plt, fig, path):
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def _fmt(x, price):
    """One style per chart, set by the size of the price."""
    return f"{x:,.0f}" if price >= 20 else f"{x:,.2f}"


def football(rows: list, price: float, name: str, ccy: str, path: Path):
    """rows: (label, low, high)"""
    plt, fig, ax = _axes((9, 1.9 + 0.48 * len(rows)), f"{name}: what each view says", f"{ccy} per share. Bars show a range, not a promise.")
    y = np.arange(len(rows))[::-1]
    for k, (label, lo, hi) in zip(y, rows):
        ax.barh(k, max(hi - lo, 1e-9), left=lo, height=0.46, color=BLUE)
        ax.annotate(_fmt(lo, price), (lo, k), xytext=(-5, 0), textcoords="offset points", ha="right", va="center", fontsize=9, color=INK)
        ax.annotate(_fmt(hi, price), (hi, k), xytext=(5, 0), textcoords="offset points", ha="left", va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9.5, color=INK)
    lo, hi = min(min(r[1] for r in rows), price), max(max(r[2] for r in rows), price)
    pad = (hi - lo) * 0.10
    ax.set_xlim(max(0, lo - pad) if lo - pad > 0 else lo - pad, hi + pad)
    ax.set_ylim(-0.7, len(rows) - 0.1)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.axvline(price, color=SOFT, linewidth=1.5, dashes=(6, 4))
    ax.annotate(f"Price {_fmt(price, price)}", (price, len(rows) - 0.35), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    fig.subplots_adjust(left=0.27, right=0.97, top=1 - 0.85 / fig.get_figheight(), bottom=0.35 / fig.get_figheight())
    _save(plt, fig, path)


def cone(prices, rng: dict, name: str, ccy: str, path: Path):
    s = prices["Close"].dropna().iloc[-252:]
    days = [d for d in sorted(rng["bands"]) if d <= 63]
    q = np.array([rng["bands"][d] for d in days])
    x0 = len(s) - 1
    x, start = np.r_[x0, x0 + np.array(days)], np.full((1, q.shape[1]), rng["price"])
    q = np.r_[start, q]
    plt, fig, ax = _axes((9, 4.6), f"{name}: likely trading range for the next three months",
                         f"{ccy}. Dark band holds half of the simulated paths, light band 80%.")
    ax.fill_between(x, q[:, 1], q[:, 5], color=WASH, linewidth=0)
    ax.fill_between(x, q[:, 2], q[:, 4], color=WASH2, linewidth=0)
    ax.plot(np.arange(len(s)), s.values, color=BLUE, linewidth=2, solid_capstyle="round")
    ax.plot([x0], [rng["price"]], "o", color=BLUE, markersize=8, markeredgecolor="white", markeredgewidth=2)
    for k in (1, 2, 4, 5):
        ax.annotate(_fmt(q[-1, k], rng["price"]), (x[-1], q[-1, k]), xytext=(6, 0), textcoords="offset points", fontsize=9, color=INK, va="center")
    ticks = np.linspace(0, x0, 5).astype(int)
    ax.set_xticks([*ticks, x[-1]], [f"{s.index[t]:%b %Y}" for t in ticks] + ["+3 months"])
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_xlim(0, x[-1] + 22)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.09)
    _save(plt, fig, path)


def moves(prices, big: dict | None, name: str, ccy: str, path: Path):
    s = prices["Close"].dropna()
    lines = [(s, "Price", BLUE, 2), (s.rolling(50).mean(), "50-day average", "#f47230", 1.6), (s.rolling(200).mean(), "200-day average", "#00b894", 1.6)]
    plt, fig, ax = _axes((9, 4.8), f"{name}: trend and unusual days", f"{ccy}. Numbers match the table of days it moved a lot.")
    cut = s.index[-min(len(s), 504)]
    for v, label, color, width in lines:
        ax.plot(v.loc[cut:].index, v.loc[cut:].values, color=color, linewidth=width, label=label, solid_capstyle="round")
    for k, r in enumerate(big["rows"] if big else [], 1):
        if np.isnan(r["close"]):
            continue
        up = r["move"] > 0
        ax.plot([np.datetime64(r["date"])], [r["close"]], "o", color=INK, markersize=7, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(str(k), (np.datetime64(r["date"]), r["close"]), xytext=(0, 9 if up else -9), textcoords="offset points", ha="center",
                    va="bottom" if up else "top", fontsize=9, fontweight="bold", color=INK)
    ax.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=INK, ncols=3)
    ax.margins(y=0.14)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.83, bottom=0.08)
    _save(plt, fig, path)


def histogram(sim: dict, price: float, name: str, ccy: str, path: Path):
    v = sim["blend"]
    top = np.percentile(v, 98)
    plt, fig, ax = _axes((9, 4.2), f"{name}: {sim['runs']:,} simulated fair values", f"{ccy} per share. The top 2% of runs is not drawn.")
    ax.hist(v[v <= top], bins=50, color=BLUE, rwidth=0.86)
    ax.set_yticks([])
    ax.axvline(price, color=SOFT, linewidth=1.5, dashes=(6, 4))
    ax.margins(y=0.12)
    ax.annotate(f"Price {_fmt(price, price)}", (price, ax.get_ylim()[1] * 0.97), xytext=(5, 0), textcoords="offset points", fontsize=9, color=INK, va="top")
    fig.subplots_adjust(left=0.04, right=0.97, top=0.82, bottom=0.09)
    _save(plt, fig, path)


def write(a: dict, folder: Path, stem: str) -> dict:
    """Returns {name: file name}."""
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return {}
    c, out = a["c"], {}
    if len(a["football"]) > 1:
        football(a["football"], c.price, c.name, c.quote_ccy, folder / f"{stem}_value.png")
        out["value"] = f"{stem}_value.png"
    if a["range"]:
        cone(c.prices, a["range"], c.name, c.quote_ccy, folder / f"{stem}_range.png")
        out["range"] = f"{stem}_range.png"
    if a["simulation"]:
        histogram(a["simulation"], c.price, c.name, c.quote_ccy, folder / f"{stem}_simulation.png")
        out["simulation"] = f"{stem}_simulation.png"
    if a.get("averages"):
        moves(c.prices, a["big_moves"], c.name, c.quote_ccy, folder / f"{stem}_moves.png")
        out["moves"] = f"{stem}_moves.png"
    return out
