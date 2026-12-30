"""Run with: python -m pytest"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tape import risk  # noqa: E402

RETURNS = pd.Series([0.01, -0.02, 0.03, -0.04, 0.00, 0.02, -0.01, 0.01, 0.02, -0.03, 0.01])


def bars(returns):
    s = 100 * np.cumprod(np.r_[1, 1 + np.asarray(returns, float)])
    return pd.DataFrame({"Adj Close": s}, pd.bdate_range("2018-01-01", periods=len(s)))


def test_var_and_shortfall_by_hand():
    assert risk.var_es(RETURNS, 0.90) == pytest.approx((0.03, 0.035))  # eleven days: the 10% point is the second lowest
    assert risk.var_es(RETURNS, 0.95) == pytest.approx((0.035, 0.04))  # halfway between the two lowest


def test_drawdown_by_hand():
    s = pd.Series([100.0, 120, 90, 110, 130, 104], pd.bdate_range("2024-01-01", periods=6))
    x = risk.drawdown(s)
    assert x["size"] == pytest.approx(0.25) and x["now"] == pytest.approx(0.20)
    assert (x["peak"], x["low"]) == (s.index[1].date(), s.index[2].date())


def test_normal_returns_look_normal():
    x = risk.measure(bars(np.random.default_rng(1).normal(0.0005, 0.01, 1260)), 10000)
    for row in x["rows"]:
        assert row["var"] == pytest.approx(row["normal"], abs=0.003) and row["es"] > row["var"]
        assert row["money"] == pytest.approx(10000 * row["var"])
    assert abs(x["skew"]) < 0.3 and abs(x["kurt"]) < 0.5
    assert x["test"]["days"] == 1260 - risk.WINDOW and x["test"]["passed"] == pytest.approx(x["test"]["expected"], abs=25)


def test_look_back_uses_only_the_past():
    r = pd.Series(np.random.default_rng(2).normal(0, 0.01, 600))
    r.iloc[-1] = -0.5  # a crash on the last day counts as one day passed, and does not raise its own limit
    calm = r.copy()
    calm.iloc[-1] = 0.0
    assert risk.look_back(r)["passed"] == risk.look_back(calm)["passed"] + 1


def test_short_history_has_no_99_percent():
    x = risk.measure(bars([0.01, -0.01] * 150))
    assert [row["level"] for row in x["rows"]] == [0.95] and x["test"] is None
