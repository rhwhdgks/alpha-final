"""Hand-verified unit tests for ③ P0-fixed carry simulator (entry, funding, mark-only liq, 2x2 monotonicity)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_fixed_path_2x2_attribution,
    simulate_carry_p0_fixed,
)


def _make_hourly_df(
    S_open, S_close, F_open, F_close, M_open=None, M_high=None, fr=None, rf=0.04, start="2026-05-04 00:00"
) -> pd.DataFrame:
    n = len(S_open)
    idx = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    M_open = F_open if M_open is None else M_open
    M_high = F_close if M_high is None else M_high
    fr_arr = np.zeros(n) if fr is None else np.asarray(fr, dtype=float)
    return pd.DataFrame(
        {
            "time": idx,
            "S_open": np.asarray(S_open, dtype=float),
            "S_close": np.asarray(S_close, dtype=float),
            "F_open": np.asarray(F_open, dtype=float),
            "F_close": np.asarray(F_close, dtype=float),
            "M_open": np.asarray(M_open, dtype=float),
            "M_high": np.asarray(M_high, dtype=float),
            "fr": fr_arr,
            "has_funding": fr_arr != 0.0,
            "funding_mark": np.full(n, np.nan),
            "dtb3": np.full(n, rf, dtype=float),
            "mark_missing": ~np.isfinite(M_high),
        }
    )


def test_hand_verified_entry_funding_and_exit():
    """Verify exact entry budget, next-bar-open fill, funding credit before exit, and capital conservation."""
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 100.0, 100.0],
        S_close=[100.0, 100.0, 100.0, 100.0],
        F_open=[101.0, 101.0, 100.0, 100.0],
        F_close=[101.0, 99.9, 99.9, 99.9],
        M_open=[101.0, 101.0, 100.0, 100.0],
        M_high=[101.0, 101.0, 100.0, 100.0],
        fr=[0.0, 0.0, 0.001, 0.0],
        rf=0.0,
    )
    spec = CollateralSpec(name="USDT", idle_yield_mode="zero", margin_yield_mode="zero", haircut=0.0)
    summary, curve = simulate_carry_p0_fixed(
        df, leverage=2.0, spec=spec, tier="zero", rebal_hours=None, mmr=0.005, initial_wealth=1000.0
    )

    assert summary["Entries"] == 1
    assert summary["NormalExits"] == 1
    assert summary["Liquidations"] == 0
    # Bar 0 MUST be inactive (strict causal next-bar-open fill)
    assert not bool(curve["active"].iloc[0])
    assert bool(curve["active"].iloc[1])
    assert not bool(curve["active"].iloc[2])

    q = 1000.0 / (100.0 + 101.0 / 2.0)
    expected_final = 1000.0 + q * (101.0 - 100.0) + q * 100.0 * 0.001
    assert math.isclose(summary["FinalNAV"], expected_final, rel_tol=1e-4)
    assert math.isclose(summary["PnL_Funding_pct"], (q * 100.0 * 0.001) / 1000.0 * 100.0, abs_tol=1e-2)


def test_mark_only_liquidation_ignores_trade_close_spike():
    """P0 fix: trade close spike above barrier MUST NOT trigger liquidation if mark_high stays below barrier."""
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 100.0, 100.0],
        S_close=[100.0, 100.0, 100.0, 100.0],
        F_open=[101.0, 101.0, 101.0, 101.0],
        F_close=[101.0, 101.0, 125.0, 101.0],
        M_open=[101.0, 101.0, 101.0, 101.0],
        M_high=[101.0, 101.0, 115.0, 101.0],
        rf=0.0,
    )
    spec = CollateralSpec(name="USDT", idle_yield_mode="zero", margin_yield_mode="zero", haircut=0.0)
    summary, _ = simulate_carry_p0_fixed(
        df, leverage=5.0, spec=spec, tier="zero", rebal_hours=None, mmr=0.005, initial_wealth=1000.0
    )
    assert summary["Entries"] == 1
    assert summary["Liquidations"] == 0


def test_mark_liquidation_unwinds_spot_causally_at_next_bar_open():
    """P0 fix: when M_high breaches F_liq on bar 2, perp liquidates and spot unwinds at bar 3 open (no Sliq hack)."""
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 100.0, 118.0, 118.0],
        S_close=[100.0, 100.0, 120.0, 118.0, 118.0],
        F_open=[101.0, 101.0, 101.0, 118.0, 118.0],
        F_close=[101.0, 101.0, 120.0, 118.0, 118.0],
        M_open=[101.0, 101.0, 101.0, 118.0, 118.0],
        M_high=[101.0, 101.0, 122.0, 118.0, 118.0],
        rf=0.0,
    )
    spec = CollateralSpec(name="USDT", idle_yield_mode="zero", margin_yield_mode="zero", haircut=0.0)
    summary, curve = simulate_carry_p0_fixed(
        df, leverage=5.0, spec=spec, tier="zero", rebal_hours=None, mmr=0.005,
        taker_spot=0.001, liq_slip=0.001, initial_wealth=1000.0,
    )
    assert summary["Liquidations"] == 1
    assert bool(curve["liquidated"].iloc[2])
    q = 1000.0 / (100.0 + 101.0 / 5.0)
    expected_final = q * 118.0 * (1.0 - 0.002)
    assert math.isclose(summary["FinalNAV"], expected_final, rel_tol=1e-4)


def test_2x2_collateral_decomposition_monotonicity():
    """Verify exact 2x2 ordering: (0,0) < (0,1) & (1,0) < (1,1) at matched haircut."""
    n = 500
    S = np.full(n, 100.0)
    F = np.full(n, 99.9)   # rho < 0 when F < S -> triggers convergence exit & idle period
    F[0:200] = 101.0       # rho >> threshold -> triggers entry at bar 1
    df = _make_hourly_df(S, S, F, F, rf=0.05)

    s00, _ = simulate_carry_p0_fixed(df, 2.0, CollateralSpec("00", "zero", "zero", haircut=0.02, fee_drag_ann=0.0), tier="low", rebal_hours=24)
    s01, _ = simulate_carry_p0_fixed(df, 2.0, CollateralSpec("01", "zero", "tt", haircut=0.02, fee_drag_ann=0.0015), tier="low", rebal_hours=24)
    s10, _ = simulate_carry_p0_fixed(df, 2.0, CollateralSpec("10", "tt", "zero", haircut=0.02, fee_drag_ann=0.0015), tier="low", rebal_hours=24)
    s11, _ = simulate_carry_p0_fixed(df, 2.0, CollateralSpec("11", "tt", "tt", haircut=0.02, fee_drag_ann=0.0015), tier="low", rebal_hours=24)

    assert s00["PnL_IdleYield_pct"] == 0.0 and s00["PnL_MarginYield_pct"] == 0.0
    assert s01["PnL_IdleYield_pct"] == 0.0 and s01["PnL_MarginYield_pct"] > 0.0
    assert s10["PnL_IdleYield_pct"] > 0.0 and s10["PnL_MarginYield_pct"] == 0.0
    assert s11["FinalNAV"] > s10["FinalNAV"] > s00["FinalNAV"]
    assert s11["FinalNAV"] > s01["FinalNAV"] > s00["FinalNAV"]


def test_non_funding_open_gap_triggers_liquidation_before_normal_exit():
    """Sol P0 fix: open-gap above barrier on a NON-funding bar MUST liquidate before pending normal exit."""
    # Bar 0: F=101, S=100 -> enter at Bar 1 open (L=5, F_liq ~ 120.597)
    # Bar 1: closes at F=99.8 -> signals normal EXIT at Bar 2 open
    # Bar 2 (no funding): M_open gaps to 125.0 (> 120.597!) -> MUST liquidate BEFORE exit!
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 125.0, 124.0],
        S_close=[100.0, 100.0, 125.0, 124.0],
        F_open=[101.0, 101.0, 125.0, 124.0],
        F_close=[101.0, 99.8, 125.0, 124.0],
        M_open=[101.0, 101.0, 125.0, 124.0],
        M_high=[101.0, 101.0, 125.0, 124.0],
        fr=[0.0, 0.0, 0.0, 0.0],
        rf=0.0,
    )
    spec = CollateralSpec(name="USDT", idle_yield_mode="zero", margin_yield_mode="zero", haircut=0.0)
    summary, _ = simulate_carry_p0_fixed(df, leverage=5.0, spec=spec, tier="zero", rebal_hours=None, mmr=0.005, initial_wealth=1000.0)
    assert summary["Liquidations"] == 1
    assert summary["OpenGapLiqs"] == 1
    assert summary["NormalExits"] == 0


def test_fixed_path_2x2_exact_zero_interaction():
    """Astra/Sol P0 fix: fixed-order-path 2x2 attribution has exact additivity (Idle + Margin == Total, interaction == 0)."""
    n = 500
    S = np.full(n, 100.0)
    F = np.full(n, 99.8)
    F[0:200] = 101.0
    df = _make_hourly_df(S, S, F, F, rf=0.05)
    attr = compute_fixed_path_2x2_attribution(df, leverage=2.0, tier="low", rebal_hours=24.0, haircut=0.02, fee_drag_ann=0.0015)
    assert attr["FixedPath_Interaction_pctInit"] == 0.0
    assert math.isclose(
        attr["FixedPath_IdleYield_pctInit"] + attr["FixedPath_MarginYield_pctInit"],
        attr["FixedPath_TotalYield_pctInit"],
        abs_tol=1e-3,
    )
    assert attr["FixedPath_IdleYield_pctInit"] > 0.0 and attr["FixedPath_MarginYield_pctInit"] > 0.0


def test_empirical_rwa_yield_mode_exact_and_no_nan():
    """Verify empirical RWA APY mode accrues exact yield and strictly rejects NaN (no bfill)."""
    n = 100
    S = np.full(n, 100.0)
    F = np.full(n, 99.8)  # stays flat in idle cash
    df = _make_hourly_df(S, S, F, F, rf=0.04)
    emp_rate = np.full(n, 0.0365, dtype=float)
    sp = CollateralSpec(name="Emp_BUIDL", idle_yield_mode="empirical", margin_yield_mode="zero", haircut=0.0, fee_drag_ann=0.0)
    summary, _ = simulate_carry_p0_fixed(df, leverage=2.0, spec=sp, tier="low", rebal_hours=24.0, custom_idle_ann=emp_rate)
    expected_nav = (1.0 + 0.0365 / 8760.0) ** n
    assert math.isclose(summary["FinalNAV"], expected_nav, rel_tol=1e-4)

    bad_rate = emp_rate.copy()
    bad_rate[0] = np.nan
    raised = False
    try:
        simulate_carry_p0_fixed(df, leverage=2.0, spec=sp, tier="low", rebal_hours=24.0, custom_idle_ann=bad_rate)
    except ValueError:
        raised = True
    assert raised
