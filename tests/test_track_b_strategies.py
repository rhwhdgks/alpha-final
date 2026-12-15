"""Unit tests for Track B1 (Perp-Dated RV & Calendar) and Track B2 (OI Dislocation)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.oi_dislocation import _evaluate_event_pair
from finda_perp.experiments.oi_dislocation_protocol import BASE_FEE_SIDE, STRESS_FEE_SIDE
from finda_perp.experiments.perp_dated_rv import _twap_fill
from finda_perp.experiments.perp_dated_rv_protocol import expiry_utc


def test_expiry_utc_and_twap_fill_missing_bar_rejection():
    assert expiry_utc("260925") == pd.Timestamp("2026-09-25 08:00:00Z")
    grid = pd.date_range("2026-08-01 15:00Z", periods=24, freq="h")
    df = pd.DataFrame({
        "vwap": np.linspace(50_000.0, 50_230.0, 24),
        "volume": 20.0,
        "quote_volume": 1_000_000.0,
    }, index=grid)
    res = _twap_fill(df, grid[0], 24, qty=24.0, vol_1h=0.005)
    assert res is not None
    px, imp_usd, part = res
    assert px == pytest.approx(df["vwap"].mean())
    assert part == pytest.approx(df["vwap"].sum() / 24_000_000.0)
    assert imp_usd > 0.0
    # Dropping a single hour inside the 24h TWAP window must return None (never impute).
    assert _twap_fill(df.drop(grid[10]), grid[0], 24, qty=24.0, vol_1h=0.005) is None


def test_oi_event_pair_funding_sign_and_contract_roll_guard():
    idx = pd.date_range("2025-08-01 00:00Z", periods=20, freq="h")
    leg_l = pd.DataFrame({
        "vwap": 100.0,
        "quote_volume": 10_000_000.0,
        "contract": ["250926"] * 20,
    }, index=idx)
    leg_s = pd.DataFrame({
        "vwap": 100.0,
        "quote_volume": 10_000_000.0,
        "contract": ["250926"] * 20,
    }, index=idx)
    leg_l.loc[idx[9], "vwap"] = 102.0  # Long leg rises +2% over 8h (entry idx[1] -> exit idx[9])
    # One 8h funding settlement at 08:00Z (strictly between entry+1h=02:00Z and exit=09:00Z)
    fund = pd.DataFrame({
        "ts": [pd.Timestamp("2025-08-01 08:00:00Z")],
        "fundingRate": [0.001],  # +10bp
        "funding_mark_price": [101.0],
    })
    # perp_sign = -1 => Short Perp => RECEIVES positive funding (+qty * 0.001 * 101)
    ev_short_perp = _evaluate_event_pair(
        leg_l, leg_s, perp_sign=-1, fund=fund, entry_ts=idx[1], horizon_h=8,
        ticket_usd=100_000.0, vol_1h=0.005, require_same_contract=True,
    )
    assert ev_short_perp is not None
    assert ev_short_perp["price_pnl_usd"] == pytest.approx(2_000.0)
    assert ev_short_perp["funding_pnl_usd"] == pytest.approx(1_000.0 * 0.001 * 101.0)
    assert ev_short_perp["net_stress_usd"] < ev_short_perp["net_base_usd"]
    traded = 1_000.0 * (100.0 + 102.0 + 100.0 + 100.0)
    assert ev_short_perp["net_base_usd"] - ev_short_perp["net_stress_usd"] == pytest.approx(
        (STRESS_FEE_SIDE - BASE_FEE_SIDE) * traded
    )

    # perp_sign = +1 => Long Perp => PAYS positive funding (-qty * 0.001 * 101)
    ev_long_perp = _evaluate_event_pair(
        leg_l, leg_s, perp_sign=+1, fund=fund, entry_ts=idx[1], horizon_h=8,
        ticket_usd=100_000.0, vol_1h=0.005, require_same_contract=True,
    )
    assert ev_long_perp["funding_pnl_usd"] == pytest.approx(-1_000.0 * 0.001 * 101.0)

    # Contract switch mid-hold must be rejected when require_same_contract=True
    leg_s_roll = leg_s.copy()
    leg_s_roll.loc[idx[9]:, "contract"] = "251226"
    assert _evaluate_event_pair(
        leg_l, leg_s_roll, perp_sign=-1, fund=fund, entry_ts=idx[1], horizon_h=8,
        ticket_usd=100_000.0, vol_1h=0.005, require_same_contract=True,
    ) is None
