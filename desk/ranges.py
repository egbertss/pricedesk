"""Where the price may trade, and how well such a range has worked before.

Direction is close to unpredictable from past prices. The width of the range is not, because calm and
wild periods cluster. So this forecasts a range, and tests it on days it has not seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZONS = {5: "1 week", 21: "1 month", 63: "3 months", 252: "12 months"}
LEVELS = (5, 10, 25, 50, 75, 90, 95)
TESTED = (5, 21, 63)


def garch(r: np.ndarray) -> dict:
    """GARCH(1,1) with the long-run variance fixed at the sample variance. Likelihood on a grid, no extra package needed."""
    r = r - r.mean()
    var = r.var()
    sq = np.minimum(r ** 2, 25 * var)  # one crash day should not rule the next months
    a, b = (x.ravel() for x in np.meshgrid(np.array([.02, .04, .06, .08, .10, .13, .17]), np.array([.70, .78, .84, .88, .91, .94, .96])))
    ok = a + b < 0.995
    a, b = a[ok], b[ok]
    w = var * (1 - a - b)
    h, cost = np.full(len(a), var), np.zeros(len(a))
    for x in sq:
        cost += np.log(h) + x / h
        h = w + a * x + b * h
    k = int(cost.argmin())
    return dict(a=float(a[k]), b=float(b[k]), w=float(w[k]), var=float(var))


def filter_variance(r: np.ndarray, p: dict) -> tuple[np.ndarray, float]:
    """Daily variances for r and the forecast for the day after."""
    x = np.minimum((r - r.mean()) ** 2, 25 * p["var"])
    out, h = np.empty(len(r)), p["var"]
    for t, v in enumerate(x):
        out[t] = h
        h = p["w"] + p["a"] * v + p["b"] * h
    return out, float(h)


def simulate(r: np.ndarray, p: dict, days: int, paths: int, drift: float, rng, at=()) -> dict:
    """Filtered historical simulation: real past shocks, scaled to today's volatility. Log return at each day in `at`."""
    h, nxt = filter_variance(r, p)
    z = (r - r.mean()) / np.sqrt(h)
    z = (z - z.mean()) / z.std()
    var, total, out = np.full(paths, nxt), np.zeros(paths), {}
    for d in range(1, days + 1):
        e = np.sqrt(var) * rng.choice(z, paths)
        total += drift / 252 - var / 2 + e
        var = p["w"] + p["a"] * np.minimum(e ** 2, 25 * p["var"]) + p["b"] * var
        if d in at:
            out[d] = total.copy()
    return out


def forecast(prices: pd.DataFrame, cfg: dict, seed: int = 11) -> dict:
    s = prices["Adj Close" if "Adj Close" in prices else "Close"].dropna()
    if len(s) < 300:
        raise ValueError("under 300 trading days of prices")
    r = np.log(s).diff().dropna().to_numpy()[-1000:]
    p, st = garch(r), cfg["trading_range"]
    fan = tuple(sorted({*HORIZONS, *range(3, 64, 3)}))
    sims = simulate(r, p, 252, int(st["paths"]), st["drift"], np.random.default_rng(seed), fan)
    price = float(prices["Close"].dropna().iloc[-1])
    q = {d: price * np.exp(np.percentile(x, LEVELS)) for d, x in sims.items()}
    _, nxt = filter_variance(r, p)
    return dict(price=price, bands=q, vol_now=float(np.sqrt(nxt * 252)), vol_long=float(np.sqrt(p["var"] * 252)), params=p)


def vol_over(f: dict, days: int) -> float:
    """Yearly volatility the model expects on average over the next calendar days."""
    p, n = f["params"], max(1, round(days * 252 / 365))
    speed = p["a"] + p["b"]
    now = (f["vol_now"] ** 2) / 252
    return float(np.sqrt(252 * np.mean(p["var"] + speed ** np.arange(n) * (now - p["var"]))))


def _interval_score(lo, hi, x, alpha):
    """Width plus a penalty for every miss. Lower is better, so a very wide range does not win."""
    return (hi - lo) + 2 / alpha * np.maximum(0, lo - x) + 2 / alpha * np.maximum(0, x - hi)


def backtest(prices: pd.DataFrame, cfg: dict, seed: int = 11) -> dict | None:
    """Walk forward through the past. Each forecast sees only earlier prices. The rival is the usual
    'volatility of the last year times root time' range with a normal curve."""
    s = prices["Adj Close" if "Adj Close" in prices else "Close"].dropna()
    r = np.log(s).diff().dropna().to_numpy()
    st, start = cfg["trading_range"], 500
    if len(r) < start + 150:
        return None
    rng, drift, rows, p = np.random.default_rng(seed), st["drift"], [], None
    for k, t in enumerate(range(start, len(r) - TESTED[0], int(st["test_step"]))):
        seen = r[max(0, t - 1000):t]
        if k % 5 == 0:
            p = garch(seen)
        sims = simulate(seen, p, TESTED[-1], int(st["test_paths"]), drift, rng, TESTED)
        sd = r[t - 252:t].std()
        for d in TESTED:
            if t + d > len(r):
                continue
            real = r[t:t + d].sum()
            lo, q1, q3, hi = np.percentile(sims[d], (10, 25, 75, 90))
            mid, wide = (drift / 252 - sd ** 2 / 2) * d, 1.2816 * sd * np.sqrt(d)
            rows.append((d, lo <= real <= hi, q1 <= real <= q3, mid - wide <= real <= mid + wide,
                         _interval_score(lo, hi, real, 0.2), _interval_score(mid - wide, mid + wide, real, 0.2)))
    df = pd.DataFrame(rows, columns=["days", "in80", "in50", "naive80", "score", "naive"])
    out = {}
    for d, g in df.groupby("days"):
        out[int(d)] = dict(tests=len(g), separate=max(1, len(g) * int(st["test_step"]) // int(d)), in80=float(g["in80"].mean()), in50=float(g["in50"].mean()),
                           naive80=float(g["naive80"].mean()), better=float(1 - g["score"].mean() / g["naive"].mean()))
    return out


def range_bound(prices: pd.DataFrame, q: int = 20, days: int = 504) -> dict | None:
    """Variance ratio (Lo and MacKinlay). Under 1 = moves tend to reverse, over 1 = moves tend to continue."""
    x = np.log(prices["Adj Close" if "Adj Close" in prices else "Close"].dropna()).to_numpy()[-days - 1:]
    if len(x) < 260:
        return None
    r = np.diff(x)
    n, mu = len(r), r.mean()
    one = ((r - mu) ** 2).sum() / (n - 1)
    many = ((x[q:] - x[:-q] - q * mu) ** 2).sum() / (q * (n - q + 1) * (1 - q / n))
    vr = many / one
    e = (r - mu) ** 2
    theta = sum((2 * (q - j) / q) ** 2 * (e[j:] * e[:-j]).sum() / e.sum() ** 2 for j in range(1, q))
    z = (vr - 1) / np.sqrt(theta)
    c = prices["Close"].dropna().iloc[-60:]
    lo, hi = float(c.min()), float(c.max())
    verdict = "moves tended to reverse, as in a range" if z < -1.96 else "moves tended to continue, as in a trend" if z > 1.96 else \
        "no sign of a range or a trend that goes beyond chance"
    return dict(vr=float(vr), z=float(z), verdict=verdict, low=lo, high=hi, place=float((c.iloc[-1] - lo) / (hi - lo)) if hi > lo else 0.5)
