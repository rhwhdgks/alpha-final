"""Unit tests for official Fedwire calendar, exact asymmetric leverage bounds, and unified cash ledger."""
from __future__ import annotations

import datetime as dt
import math
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from finda_perp.collateral.buffer import (
    instant_available_collateral,
    max_safe_leverage_long,
    max_safe_leverage_short,
    required_margin_ratio,
)
from finda_perp.collateral.calendar import build_fedwire_open_dates, next_redemption_settlement_et
from finda_perp.collateral.ledger import simulate_unified_cash_ledger

ET = ZoneInfo("America/New_York")


def test_fedwire_official_holiday_rules():
    open_dates = build_fedwire_open_dates("2020-01-01", "2026-12-31")
    open_set = set(open_dates.strftime("%Y-%m-%d"))
    assert "2026-04-03" in open_set
    assert "2026-10-12" not in open_set
    assert "2026-11-11" not in open_set
    assert "2021-06-18" in open_set
    assert "2026-06-19" not in open_set


def test_redemption_cutoff_before_and_after_14et():
    open_dates = build_fedwire_open_dates("2026-01-01", "2026-12-31")
    s_before = next_redemption_settlement_et(dt.datetime(2026, 5, 12, 13, 30, tzinfo=ET), open_dates, cutoff_hour_et=14)
    assert s_before.strftime("%Y-%m-%d %H:%M") == "2026-05-13 16:00"
    s_after = next_redemption_settlement_et(dt.datetime(2026, 5, 12, 14, 5, tzinfo=ET), open_dates, cutoff_hour_et=14)
    assert s_after.strftime("%Y-%m-%d %H:%M") == "2026-05-14 16:00"


def test_asymmetric_margin_and_leverage_bounds():
    assert math.isclose(required_margin_ratio(0.12, 0.01, direction=-1), 0.1312, rel_tol=1e-6)
    assert math.isclose(required_margin_ratio(0.12, 0.01, direction=+1), 0.1288, rel_tol=1e-6)
    assert round(max_safe_leverage_short(0.12, 0.01, 1.0), 2) == 7.62
    assert round(max_safe_leverage_long(0.12, 0.01, 1.0), 2) == 7.76


def test_instant_available_collateral_credit_cap():
    avail = instant_available_collateral(100_000.0, 10_000_000.0, 0.02, 5_000_000.0, -50_000.0)
    assert math.isclose(avail, 5_050_000.0, rel_tol=1e-9)


def test_ledger_capital_conservation_and_pool_first_fill():
    dates = pd.date_range("2026-05-08", periods=6, freq="D")
    fed_open = build_fedwire_open_dates("2026-05-01", "2026-05-31")
    w = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5, 0.5, 0.5]}, index=dates)
    reb = pd.Series([True, True, False, False, False, False], index=dates)
    ret = pd.DataFrame({"A": [0.0] * 6}, index=dates)
    rf = pd.Series(0.0001, index=dates)
    shock = pd.Series(False, index=dates)

    sim_nopool = simulate_unified_cash_ledger(
        w, reb, ret, rf, rf, fed_open, shock, shock, "IdleFrac_0pct_USTB100", 0.0,
        enforce_fill_constraint=True, aum_usd=10_000_000.0, pool_cap_usd_series=None,
    )
    assert math.isclose(float(sim_nopool["shortfall"].iloc[1]), 0.50, abs_tol=1e-4)

    pool = pd.Series(10_000_000.0, index=dates)
    sim_pool = simulate_unified_cash_ledger(
        w, reb, ret, rf, rf, fed_open, shock, shock, "IdleFrac_0pct_USTB100", 0.0,
        enforce_fill_constraint=True, aum_usd=10_000_000.0, pool_cap_usd_series=pool,
    )
    assert math.isclose(float(sim_pool["shortfall"].iloc[1]), 0.0, abs_tol=1e-9)
    assert np.allclose(sim_pool["w_usdc"] + sim_pool["w_ustb"], sim_pool["w_idle"], atol=1e-9)
