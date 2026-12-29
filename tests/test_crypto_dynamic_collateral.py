"""Unit tests for Krestenko et al. (2026) dynamic collateral control and self-funding emergency deleverage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS,
    _evaluate_crypto_impact_10m,
    fedwire_horizon_hours,
    krestenko_alpha_star,
    krestenko_pi_liq,
    prepare_crypto_context,
)
from finda_perp.strategies.common_capital import simulate_common_capital


def test_krestenko_formulas_monotonicity_and_fedwire_horizon():
    # Higher vol or longer Fedwire closure horizon strictly raises required collateral share alpha*
    a_low_vol = krestenko_alpha_star(sigma_ann=0.40, h_hours=24.0, theta_f=0.005, eps=0.001, stress=1.5)
    a_hi_vol = krestenko_alpha_star(sigma_ann=0.90, h_hours=24.0, theta_f=0.005, eps=0.001, stress=1.5)
    a_wknd = krestenko_alpha_star(sigma_ann=0.90, h_hours=72.0, theta_f=0.005, eps=0.001, stress=1.5)
    assert a_low_vol < a_hi_vol < a_wknd < 0.99
    assert krestenko_pi_liq(a_hi_vol, 0.90 * 1.5, 24.0 / 8760.0, 0.005) == pytest.approx(0.001, abs=1e-5)

    # Fedwire horizon: weekday open -> 24h floor; Friday evening UTC (wire closed) -> >50h to Monday open
    clk = pd.date_range("2026-06-18 14:00Z", "2026-06-22 15:00Z", freq="h")
    fh = fedwire_horizon_hours(clk, min_hours=24.0)
    assert fh.loc[pd.Timestamp("2026-06-18 15:00Z")] == pytest.approx(24.0)  # Thu open -> floored at 24h
    assert fh.loc[pd.Timestamp("2026-06-19 23:00Z")] == pytest.approx(50.0)  # Fri 19:00 EDT -> Sun 21:00 EDT (50h)


def test_emergency_deleverage_self_funds_during_fedwire_closure_and_conserves_nav():
    """Verify causal alpha_L breach triggers self-funding 24/7 deleverage, prevents liquidation, and caps OES principal."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=8, freq="h")  # Fri afternoon -> weekend
    p = pd.DataFrame(
        {
            "spot": 100.0,
            "perp": 100.0,
            "mark": 100.0,
            "mark_open": 100.0,
            "mark_high": 100.0,
            "spot_value": 100.0,
            "perp_value": 100.0,
            "funding_cash_per_short_unit": 0.0,
            "dividend_per_unit": 0.0,
            "enter": False,
            "exit": False,
            "trade": True,
            "rebalance": True,
            "leverage": 4.0,  # alpha_target = 0.20
            "spot_fee": 0.001,
            "perp_fee": 0.001,
            "mmr": 0.005,
            "rf_h": 0.0,
            "alpha_lower": 0.14,  # breach if collateral share drops below 14%
        },
        index=idx,
    )
    # Enter at idx[1] while wire is open (buffer=0 so cash is exhausted when wire closes at idx[2])
    p.loc[idx[1], "enter"] = True
    # At idx[2] close: price jumps +12% -> alpha drops from 20% to ~7.1% (< 14% alpha_lower), still above 0.5% MMR!
    p.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0
    # At idx[3] open: stays at 112 -> causal emergency_deleverage fires BEFORE idx[4] surges to 126!
    p.loc[idx[3], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 112.0
    # At idx[4]: price jumps to 126 (would liquidate an un-rescued 4x short opened at 100, since 100*(1+0.25)=125!)
    p.loc[idx[4:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 126.0

    wire = pd.Series([True, True, False, False, False, False, False, False], index=idx)
    tok = pd.Series(0.0001, index=idx)

    # Without alpha_lower: gets liquidated at idx[4] (126 > 124.375 liquidation price)
    bk_no_al, ords_no_al = simulate_common_capital(
        {"BTC": p.drop(columns=["alpha_lower"])}, set(), tok, wire, buffer=0.0, cap=0.50, margin_haircut=0.02, margin_yield_on=True
    )
    assert int(bk_no_al["liquidations"].sum()) == 1

    # With alpha_lower: causal emergency_deleverage at idx[3] self-funds from spot sale and survives idx[4] with 0 liquidations!
    bk_al, ords_al = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.0, cap=0.50, margin_haircut=0.02, margin_yield_on=True
    )
    assert int(bk_al["liquidations"].sum()) == 0
    em = ords_al[ords_al["kind"] == "emergency_deleverage"]
    assert len(em) == 2
    assert list(em["fill_ts"]) == [idx[3], idx[5]]
    assert (em["short_target"] < em["short_before"]).all()
    # Exact accounting identity every hour
    np.testing.assert_allclose(bk_al[ACCT_COLS].sum(axis=1), bk_al["nav"], rtol=0.0, atol=1e-11)
    # Yield-bearing OES principal must NOT exceed surviving post-PnL equity / (1 - haircut) after emergency cash top-up
    assert bk_al.loc[idx[3], "margin_accrual_base"] < bk_al.loc[idx[2], "margin_accrual_base"]


def test_emergency_deleverage_cannot_cheat_gap_through_liquidation_at_open():
    """If bar open gaps past MMR before emergency_deleverage runs, liquidation MUST still occur honestly."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=6, freq="h")
    p = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.001, "perp_fee": 0.001, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.14,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    p.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0  # triggers breach for idx[3]
    # Gap straight to 130 at idx[3] open -> must liquidate BEFORE emergency_deleverage!
    p.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 130.0
    wire = pd.Series([True, True, False, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)

    bk, ords = simulate_common_capital({"BTC": p}, set(), tok, wire, buffer=0.0, cap=0.50)
    assert int(bk["liquidations"].sum()) == 1
    assert (ords["kind"] == "emergency_deleverage").sum() == 0
    np.testing.assert_allclose(bk[ACCT_COLS].sum(axis=1), bk["nav"], rtol=0.0, atol=1e-11)


def test_emergency_deleverage_respects_tradable_and_open_recovery():
    """Verify trade=False blocks emergency action and open recovery above alpha_lower avoids wasting buffer."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=6, freq="h")
    base = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.001, "perp_fee": 0.001, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.14,
        },
        index=idx,
    )
    base.loc[idx[1], "enter"] = True
    base.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0  # triggers breach at idx[2] close
    wire = pd.Series([True, True, False, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)

    # Case 1: trade=False on idx[3] blocks emergency_deleverage cleanly
    p_halt = base.copy()
    p_halt.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 112.0
    p_halt.loc[idx[3], "trade"] = False
    bk_h, ords_h = simulate_common_capital({"BTC": p_halt}, set(), tok, wire, buffer=0.0, cap=0.50)
    em_h = ords_h[ords_h["kind"] == "emergency_deleverage"]
    assert all(ts != idx[3] for ts in em_h["fill_ts"])
    np.testing.assert_allclose(bk_h[ACCT_COLS].sum(axis=1), bk_h["nav"], rtol=0.0, atol=1e-11)

    # Case 2: price recovers back to 100 at idx[3] open -> neither top_up nor emergency_deleverage consumes cash buffer
    p_rec = base.copy()
    p_rec.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 100.0
    bk_r, ords_r = simulate_common_capital({"BTC": p_rec}, set(), tok, wire, buffer=0.05, cap=0.50)
    assert (ords_r["kind"] == "emergency_deleverage").sum() == 0
    # Cash buffer remains intact at idx[3] (no unnecessary top_up)
    assert bk_r.loc[idx[3], "cash"] == pytest.approx(bk_r.loc[idx[2], "cash"], abs=1e-12)
    np.testing.assert_allclose(bk_r[ACCT_COLS].sum(axis=1), bk_r["nav"], rtol=0.0, atol=1e-11)


def test_emergency_deleverage_restores_mark_basis_and_survives_custody_fee_and_deficit():
    """Verify exact mark-basis target leverage restoration, custody-fee haircut_lock safety, and no phantom NAV."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=5, freq="h")
    p = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.0, "perp_fee": 0.0, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.15,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    # Basis gap at idx[2] close and idx[3] open: mark=112, perp=109, spot=112 -> mark-basis req/unit = 112/4 + 3 = 31
    p.loc[idx[2], ["mark", "spot_value"]] = 112.0
    p.loc[idx[2], "perp_value"] = 109.0
    p.loc[idx[3:], ["spot", "mark_open", "mark_high", "mark", "spot_value"]] = 112.0
    p.loc[idx[3:], ["perp", "perp_value"]] = 109.0

    wire = pd.Series([True, True, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)
    # Apply heavy custody fee on 0% yield to shrink haircut_lock when free token == 0 (cap=1.0 deploys all capital)
    bk, ords = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.0, cap=1.0,
        margin_haircut=0.02, margin_yield_on=True, custody_fee_hourly=0.001,
    )
    em = ords[ords["kind"] == "emergency_deleverage"]
    assert len(em) == 1
    assert em["fill_ts"].iloc[0] == idx[3]
    # No underfunded target margin left at idx[3] close (exact mark-basis restoration) and token never negative
    assert bk.loc[idx[3], "end_underfunded_target_margin"] == pytest.approx(0.0, abs=1e-9)
    assert (bk["token"] >= -1e-12).all()
    np.testing.assert_allclose(bk[ACCT_COLS].sum(axis=1), bk["nav"], rtol=0.0, atol=1e-10)

    # Missing mark_open with alpha_lower > 0 must raise ValueError
    with pytest.raises(ValueError, match="mark_open"):
        simulate_common_capital({"BTC": p.drop(columns=["mark_open"])}, set(), tok, wire, buffer=0.0, cap=0.50)


def test_real_data_2021_funding_and_mark_repair_and_terminal_impact():
    """Verify 2021-07-01 mark_missing & funding_mark NaN are repaired with zero dropped funding events."""
    ctx = prepare_crypto_context(
        start=pd.Timestamp("2021-06-30 00:00:00+00:00"),
        end=pd.Timestamp("2021-07-02 23:00:00+00:00"),
    )
    btc = ctx["base_panels"]["BTCUSDT"]
    ts_gap = pd.Timestamp("2021-07-01 00:00:00+00:00")
    assert np.isfinite(btc.loc[ts_gap, "mark_open"])
    assert np.isfinite(btc.loc[ts_gap, "mark_high"])
    assert np.isfinite(btc.loc[ts_gap, "funding_cash_per_short_unit"])
    # Funding rate on 2021-07-01 00Z was non-zero; repaired funding cashflow must not be silently zeroed
    assert abs(float(btc.loc[ts_gap, "funding_cash_per_short_unit"])) > 0.0

    # Terminal close-out at end+1h must be mapped cleanly into in-window bar without KeyError or silent drop
    p = btc.copy()
    p["enter"] = False
    p["exit"] = False
    p.loc[pd.Timestamp("2021-06-30 15:00:00+00:00"), "enter"] = True
    bk, ords = simulate_common_capital({"BTCUSDT": p}, set(), ctx["no_yield"], ctx["wire"], buffer=0.02, cap=0.25)
    assert (ords["kind"] == "terminal").sum() == 1
    imp = _evaluate_crypto_impact_10m(ords, bk["nav"], ctx["bar_stats"], aum_usd=10e6)
    assert imp["total_cost_pp"] > 0.0
    assert imp["net_mult_factor"] < 1.0
    assert "nav_net10" in imp and len(imp["nav_net10"]) == len(bk)
    assert np.isfinite(imp["mdd_net10_pct"]) and imp["mdd_net10_pct"] <= 0.0


def test_topup_only_flag_disables_two_leg_emergency_deleverage():
    """Verify `emergency_deleverage_on=False` isolates cash top-up without 2-leg deleverage."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=6, freq="h")
    p = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.001, "perp_fee": 0.001, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.14,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    p.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0
    p.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 112.0
    wire = pd.Series([True, True, False, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)
    bk_tu, ords_tu = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.0, cap=0.50, emergency_deleverage_on=False
    )
    assert (ords_tu["kind"] == "emergency_deleverage").sum() == 0
    np.testing.assert_allclose(bk_tu[ACCT_COLS].sum(axis=1), bk_tu["nav"], rtol=0.0, atol=1e-11)

    # Mixed panels (one symbol has alpha_lower, another omits it) must not crash on mark_open check,
    # and empty orders passed to _evaluate_crypto_impact_10m must still return nav_net10 & mdd_net10_pct.
    p_plain = p.drop(columns=["alpha_lower"]).copy()
    p_plain["enter"] = False
    bk_mix, ords_mix = simulate_common_capital({"BTC": p, "ETH": p_plain}, set(), tok, wire, buffer=0.0, cap=0.50)
    np.testing.assert_allclose(bk_mix[ACCT_COLS].sum(axis=1), bk_mix["nav"], rtol=0.0, atol=1e-11)
    empty_imp = _evaluate_crypto_impact_10m(ords_mix.iloc[0:0], bk_mix["nav"], {}, aum_usd=10e6)
    assert len(empty_imp["nav_net10"]) == len(bk_mix)
    assert np.isfinite(empty_imp["mdd_net10_pct"])


def test_tiered_mmr_onledger_impact_and_isolated_emergency_lag():
    """Verify official Binance tiered MMR continuity & values, strict bar-open impact causality, and isolated lag."""
    from finda_perp.experiments.crypto_conference_validation import BINANCE_MMR_BRACKETS

    # 1. Verify exact continuity of every official Binance tiered MMR bracket boundary + spot-check official values
    for sym, br in BINANCE_MMR_BRACKETS.items():
        for k in range(len(br) - 1):
            cap_k, rate_k, cum_k = br[k]
            _, rate_next, cum_next = br[k + 1]
            if not np.isfinite(cap_k):
                continue
            mm_left = cap_k * rate_k - cum_k
            mm_right = cap_k * rate_next - cum_next
            assert mm_left == pytest.approx(mm_right, rel=1e-12), f"Discontinuity in {sym} tier {k}"
    # Official Binance BTC $2M notional: 2,000,000 * 0.0065 - 1,500 = $11,500; XRP $2.5M notional: 5.0% tier
    btc_mm_2m = next(2e6 * r - c for cap, r, c in BINANCE_MMR_BRACKETS["BTCUSDT"] if 2e6 <= cap)
    xrp_rate_25m = next(r for cap, r, _ in BINANCE_MMR_BRACKETS["XRPUSDT"] if 2.5e6 <= cap)
    assert btc_mm_2m == pytest.approx(11500.0, abs=1e-6)
    assert xrp_rate_25m == pytest.approx(0.05, abs=1e-9)

    # 2. Verify on-ledger $10M impact strict causality (mutating current bar qvol/vol_1h CANNOT alter bar-open fill)
    # and `emergency_fill_lag_bars=1` delays ONLY 2-leg deleverage (NOT regular enter or immediate cash top_up).
    idx = pd.date_range("2026-06-19 15:00Z", periods=8, freq="h")
    p = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.001, "perp_fee": 0.001, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.14,
            "qvol": 5e7, "qvol_prev": 5e7, "vol_1h": 0.01, "vol_1h_prev": 0.01,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    p.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0  # breach at idx[2] close
    p.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 112.0
    wire = pd.Series([True, True, False, False, False, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)

    bk_lag0, ords_lag0 = simulate_common_capital(
        {"XRPUSDT": p}, set(), tok, wire, buffer=0.0, cap=0.25,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        crypto_fill_lag_bars=0, emergency_fill_lag_bars=0,
    )
    # Mutate idx[3] (emergency execution bar) contemporaneous qvol/vol_1h by 100x -> MUST NOT change idx[3] fill/margin!
    p_mut = p.copy()
    p_mut.loc[idx[3], "qvol"] = 5e5
    p_mut.loc[idx[3], "vol_1h"] = 0.50
    bk_mut, ords_mut = simulate_common_capital(
        {"XRPUSDT": p_mut}, set(), tok, wire, buffer=0.0, cap=0.25,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        crypto_fill_lag_bars=0, emergency_fill_lag_bars=0,
    )
    assert bk_mut.loc[idx[3], "fees"] == pytest.approx(bk_lag0.loc[idx[3], "fees"], abs=1e-12)
    assert bk_mut.loc[idx[3], "margin"] == pytest.approx(bk_lag0.loc[idx[3], "margin"], abs=1e-12)

    bk_emlag1, ords_emlag1 = simulate_common_capital(
        {"XRPUSDT": p}, set(), tok, wire, buffer=0.0, cap=0.25,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        crypto_fill_lag_bars=0, emergency_fill_lag_bars=1,
    )
    np.testing.assert_allclose(bk_lag0[ACCT_COLS].sum(axis=1), bk_lag0["nav"], rtol=0.0, atol=1e-10)
    np.testing.assert_allclose(bk_emlag1[ACCT_COLS].sum(axis=1), bk_emlag1["nav"], rtol=0.0, atol=1e-10)
    assert ords_lag0[ords_lag0["kind"] == "enter"]["fill_ts"].iloc[0] == idx[1]
    assert ords_emlag1[ords_emlag1["kind"] == "enter"]["fill_ts"].iloc[0] == idx[1]
    assert ords_lag0[ords_lag0["kind"] == "emergency_deleverage"]["fill_ts"].iloc[0] == idx[3]
    assert ords_emlag1[ords_emlag1["kind"] == "emergency_deleverage"]["fill_ts"].iloc[0] == idx[4]

    # With a small 0.5% cash buffer (insufficient alone to clear alpha_lower=14%),
    # emergency_fill_lag_bars=1 must STILL execute immediate cash top_up at idx[3] and then deleverage at idx[4].
    bk_tu_lag1, ords_tu_lag1 = simulate_common_capital(
        {"XRPUSDT": p}, set(), tok, wire, buffer=0.005, cap=0.25,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        crypto_fill_lag_bars=0, emergency_fill_lag_bars=1,
    )
    assert bk_tu_lag1.loc[idx[3], "cash"] < bk_tu_lag1.loc[idx[2], "cash"]
    assert ords_tu_lag1[ords_tu_lag1["kind"] == "emergency_deleverage"]["fill_ts"].iloc[0] == idx[4]

    # Missing qvol_prev/vol_1h_prev when on_ledger_impact_aum > 0 must raise ValueError (no silent same-bar fallback)
    with pytest.raises(ValueError, match="qvol_prev"):
        simulate_common_capital(
            {"XRPUSDT": p.drop(columns=["qvol_prev"])}, set(), tok, wire,
            buffer=0.0, cap=0.25, on_ledger_impact_aum=10e6,
        )


def test_fedwire_horizon_next_rebal_open_friday_holiday_and_dst():
    """P0-1: Verify `mode='next_rebal_open'` captures Friday-to-Monday (58h), Monday holiday (82h), and DST."""
    # Friday 2024-05-03 15:00 UTC -> +24h is Sat 15:00 UTC (closed) -> next Fedwire open Mon 2024-05-06 01:00 UTC (EDT) = 58h
    fri = pd.Timestamp("2024-05-03 15:00Z")
    # Friday before Memorial Day (Mon 2024-05-27 holiday) -> next open Tue 2024-05-28 01:00 UTC = 82h
    mem_fri = pd.Timestamp("2024-05-24 15:00Z")
    # Friday before Fall DST end (Sun 2024-11-03 02:00 ET -> EST UTC-5): Sun 21:00 EST = Mon 2024-11-04 02:00 UTC = 59h
    dst_fri = pd.Timestamp("2024-11-01 15:00Z")
    # Monday normal weekday 15:00 UTC -> +24h is Tue 15:00 UTC (open) = 24h
    mon = pd.Timestamp("2024-05-06 15:00Z")

    for ts, expected in [(fri, 58.0), (mem_fri, 82.0), (dst_fri, 59.0), (mon, 24.0)]:
        clk = pd.date_range(ts, periods=2, freq="h")
        h_next = fedwire_horizon_hours(clk, min_hours=24.0, mode="next_rebal_open")
        assert h_next.loc[ts] == pytest.approx(expected, abs=1e-9), f"{ts} got {h_next.loc[ts]} != {expected}"
    # closed_only mode remains 24h whenever Fedwire is currently open on Friday 15:00 UTC
    clk_fri = pd.date_range(fri, periods=2, freq="h")
    assert fedwire_horizon_hours(clk_fri, min_hours=24.0, mode="closed_only").loc[fri] == pytest.approx(24.0)


def test_dtb3_h15_publication_lag_strict_causality(tmp_path):
    """P0-2: Verify Federal Reserve H.15 16:15 ET lag prevents 15:00 UTC look-ahead on publication day."""
    from finda_perp.experiments.crypto_dynamic_collateral import load_strict_causal_dtb3_hourly

    csv_a = tmp_path / "dtb3_a.csv"
    csv_b = tmp_path / "dtb3_b.csv"
    df_a = pd.DataFrame(
        {
            "date": ["2024-05-01 00:00:00+00:00", "2024-05-02 00:00:00+00:00", "2024-05-03 00:00:00+00:00"],
            "dtb3": [0.0500, 0.0510, 0.0520],
        }
    )
    df_b = df_a.copy()
    # Mutate Thu 2024-05-02 observation (published Fri 2024-05-03 16:15 EDT = 20:15 UTC)
    df_b.loc[1, "dtb3"] = 0.0999
    df_a.to_csv(csv_a, index=False)
    df_b.to_csv(csv_b, index=False)

    clk = pd.date_range("2024-05-03 14:00Z", "2024-05-03 22:00Z", freq="h")
    s_a = load_strict_causal_dtb3_hourly(clk, dtb3_csv=csv_a)
    s_b = load_strict_causal_dtb3_hourly(clk, dtb3_csv=csv_b)
    # At 15:00 UTC (decision_ts 14:59:59.999Z) and 20:00 UTC (19:59:59.999Z), Fri 20:15 UTC release is NOT yet public!
    assert s_a.loc[pd.Timestamp("2024-05-03 15:00Z")] == pytest.approx(0.0500)
    assert s_b.loc[pd.Timestamp("2024-05-03 15:00Z")] == pytest.approx(0.0500)
    assert s_b.loc[pd.Timestamp("2024-05-03 20:00Z")] == pytest.approx(0.0500)
    # At 21:00 UTC (decision_ts 20:59:59.999Z >= 20:15 UTC), Thu observation becomes available!
    assert s_a.loc[pd.Timestamp("2024-05-03 21:00Z")] == pytest.approx(0.0510)
    assert s_b.loc[pd.Timestamp("2024-05-03 21:00Z")] == pytest.approx(0.0999)


def test_missing_price_blocks_emergency_and_offwire_release_returns_to_token():
    """P0-3 & P1-5: Missing tradable price defers emergency deleverage; off-wire exit returns OES collateral to token."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=7, freq="h")
    p = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 4.0,
            "spot_fee": 0.000225, "perp_fee": 0.000018, "mmr": 0.005, "rf_h": 0.0, "alpha_lower": 0.14,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    # Breach at idx[2] close, but idx[3] has missing raw fill price (`trade=False`) -> must defer to idx[4]
    p.loc[idx[2], ["mark", "spot_value", "perp_value"]] = 112.0
    p.loc[idx[3:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 112.0
    p.loc[idx[3], "trade"] = False
    wire = pd.Series([True, True, False, False, False, False, False], index=idx)
    tok = pd.Series(0.0, index=idx)

    bk_def, ords_def = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.0, cap=0.25,
        margin_haircut=0.02, margin_yield_on=True, emergency_taker_fees=(0.0010, 0.0005),
    )
    assert int(bk_def["missing_price_emerg_deferrals"].sum()) == 1
    em_ords = ords_def[ords_def["kind"] == "emergency_deleverage"]
    assert len(em_ords) == 1 and em_ords["fill_ts"].iloc[0] == idx[4]
    # Verify taker fee (15bp total) exceeded maker fee (~2.43bp)
    bk_maker, _ = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.0, cap=0.25,
        margin_haircut=0.02, margin_yield_on=True, emergency_taker_fees=None,
    )
    assert bk_def.loc[idx[4], "fees"] > bk_maker.loc[idx[4], "fees"] * 5.0

    # P1-5: Regular exit while Fedwire is closed returns OES collateral to `token`, not `cash`, conserving NAV
    p_ex = p.copy()
    p_ex["trade"] = True
    p_ex["alpha_lower"] = 0.0
    p_ex.loc[idx[2:], ["spot", "perp", "mark_open", "mark_high", "mark", "spot_value", "perp_value"]] = 100.0
    p_ex.loc[idx[3], "exit"] = True
    bk_tok, _ = simulate_common_capital(
        {"BTC": p_ex}, set(), tok, wire, buffer=0.05, cap=0.25,
        margin_haircut=0.02, margin_yield_on=True, release_collateral_to_token_when_wire_closed=True,
    )
    bk_cash, _ = simulate_common_capital(
        {"BTC": p_ex}, set(), tok, wire, buffer=0.05, cap=0.25,
        margin_haircut=0.02, margin_yield_on=True, release_collateral_to_token_when_wire_closed=False,
    )
    np.testing.assert_allclose(bk_tok[ACCT_COLS].sum(axis=1), bk_tok["nav"], rtol=0.0, atol=1e-11)
    assert bk_tok.loc[idx[3], "token"] > bk_cash.loc[idx[3], "token"] + 0.04
    assert bk_tok.loc[idx[3], "cash"] < bk_cash.loc[idx[3], "cash"] - 0.04


def test_independent_hourly_pnl_conservation_and_custody_fee_overflow_guard():
    """P1-9: Independently verify ΔNAV = Δspot_mtm + Δperp_mtm + funding + yields - fees and negative-fee guard."""
    idx = pd.date_range("2026-06-19 15:00Z", periods=6, freq="h")
    prices = [100.0, 100.0, 105.0, 102.0, 103.0, 103.0]
    p = pd.DataFrame(
        {
            "spot": prices, "perp": prices, "mark": prices, "mark_open": prices, "mark_high": prices,
            "spot_value": prices, "perp_value": prices,
            "funding_cash_per_short_unit": [0.0, 0.0, 0.05, 0.0, 0.02, 0.0],
            "dividend_per_unit": 0.0, "enter": False, "exit": False, "trade": True, "rebalance": True,
            "leverage": 3.0, "spot_fee": 0.001, "perp_fee": 0.0005, "mmr": 0.005, "rf_h": 0.0,
        },
        index=idx,
    )
    p.loc[idx[1], "enter"] = True
    wire = pd.Series(True, index=idx)
    tok = pd.Series(0.0001, index=idx)
    bk, _ = simulate_common_capital(
        {"BTC": p}, set(), tok, wire, buffer=0.05, cap=0.30,
        margin_haircut=0.02, margin_yield_on=True, custody_fee_hourly=0.00001,
    )
    # Since spot == perp == mark at every bar with zero liquidations, ΔNAV must equal funding + yields - fees exactly!
    dnav = bk["nav"].diff().fillna(bk["nav"].iloc[0] - 1.0)
    rhs = bk["funding"] + bk["idle_yield"] + bk["margin_yield"] - bk["fees"]
    np.testing.assert_allclose(dnav, rhs, rtol=0.0, atol=1e-10)

    # Excessive negative custody fee exceeding all margin/liquid collateral on an open position must raise ArithmeticError
    tok_zero_after_enter = pd.Series([5.0, 0.0, 0.0, 0.0, 0.0, 0.0], index=idx)
    with pytest.raises(ArithmeticError, match="custody fee"):
        simulate_common_capital(
            {"BTC": p}, set(), tok_zero_after_enter, wire, buffer=0.0, cap=0.95,
            margin_haircut=0.02, margin_yield_on=True, custody_fee_hourly=5.0,
        )


def test_h15_fed_board_friday_holiday_and_no_future_tradable_peeking(tmp_path):
    """Residual P0-2 & P0-3: Fed Board observes Sat Jul 4 on Fri Jul 3 (2026); planning never peeks at tradable[t+1]."""
    from finda_perp.experiments.crypto_dynamic_collateral import load_strict_causal_dtb3_hourly

    csv_h = tmp_path / "dtb3_jul4.csv"
    pd.DataFrame(
        {
            "date": ["2026-07-01 00:00:00+00:00", "2026-07-02 00:00:00+00:00"],
            "dtb3": [0.0371, 0.0368],
        }
    ).to_csv(csv_h, index=False)
    # 2026-07-03 is a Friday Fed Board holiday (Sat 2026-07-04 Independence Day);
    # Thu 2026-07-02 observation must NOT publish until Mon 2026-07-06 16:15 EDT (20:15 UTC)!
    clk = pd.date_range("2026-07-03 15:00Z", "2026-07-06 21:00Z", freq="h")
    s = load_strict_causal_dtb3_hourly(clk, dtb3_csv=csv_h)
    assert s.loc[pd.Timestamp("2026-07-04 15:00Z")] == pytest.approx(0.0371)
    assert s.loc[pd.Timestamp("2026-07-06 15:00Z")] == pytest.approx(0.0371)
    assert s.loc[pd.Timestamp("2026-07-06 21:00Z")] == pytest.approx(0.0368)

    # Residual P0-3: Mutating tradable[t+1] on ETH MUST NOT change BTC's planned order size at bar t close!
    idx = pd.date_range("2026-06-19 15:00Z", periods=5, freq="h")
    base = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": False, "exit": False, "trade": True, "rebalance": True, "leverage": 2.0,
            "spot_fee": 0.0005, "perp_fee": 0.0005, "mmr": 0.005, "rf_h": 0.0,
        },
        index=idx,
    )
    btc = base.copy()
    eth_a = base.copy()
    btc.loc[idx[1], "enter"] = True
    eth_a.loc[idx[1], "enter"] = True
    eth_b = eth_a.copy()
    eth_b.loc[idx[1], "trade"] = False  # Future fill bar missing on ETH only!
    wire = pd.Series(True, index=idx)
    tok = pd.Series(0.0, index=idx)
    # With cap=0.80 (two symbols compete for 1.0 capital -> 0.50 each if planned without peeking at future tradable)
    _, oa = simulate_common_capital({"BTC": btc, "ETH": eth_a}, set(), tok, wire, buffer=0.0, cap=0.80)
    _, ob = simulate_common_capital({"BTC": btc, "ETH": eth_b}, set(), tok, wire, buffer=0.0, cap=0.80)
    q_btc_a = oa[(oa["symbol"] == "BTC") & (oa["kind"] == "enter")]["qty"].iloc[0]
    q_btc_b = ob[(ob["symbol"] == "BTC") & (ob["kind"] == "enter")]["qty"].iloc[0]
    assert q_btc_b == pytest.approx(q_btc_a, rel=1e-12)
    assert len(ob[(ob["symbol"] == "ETH") & (ob["kind"] == "enter")]) == 0


def test_zero_crossing_raw_signal_identity_and_he_variant():
    """Verify Zero-Crossing, He daily, and OU Cost-Amortization raw signals match across all policies and exact He boundary."""
    from finda_perp.experiments.crypto_conference_validation import (
        _assert_raw_signal_identity,
        _build_realistic_panels,
        prepare_tiered_krestenko_schedules,
    )
    from finda_perp.strategies.arb_replication import FEE_TIERS, KAPPA_ANN, compute_rho

    # Exact synthetic He et al. (2026) boundary test: threshold = KAPPA_ANN * 2 * (c_spot + c_perp) = 0.53217
    sf, pf = FEE_TIERS["low"]
    he_thresh = KAPPA_ANN * 2.0 * (sf + pf)
    assert he_thresh == pytest.approx(0.53217, abs=1e-9)
    r_test = pd.Series([0.04, 0.04, 0.04, 0.04, 0.04])
    # Target rho values: -1e-4 (exit <=0), +1e-4 (hold >0), 0.53217 - 1e-4 (hold), 0.53217 + 1e-4 (enter), NaN (missing raw S_close)
    targets = [-1e-4, 1e-4, he_thresh - 1e-4, he_thresh + 1e-4]
    f_vals = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0])
    s_vals = pd.Series([100.0 * (1.0 - (t + 0.04 - 0.5475) / KAPPA_ANN) for t in targets] + [np.nan])
    rho_syn = compute_rho(s_vals, f_vals, r_test)
    assert rho_syn.iloc[0] == pytest.approx(-1e-4, abs=1e-9) and bool(rho_syn.iloc[0] <= 0.0)
    assert rho_syn.iloc[1] == pytest.approx(1e-4, abs=1e-9) and not bool(rho_syn.iloc[1] <= 0.0)
    assert not bool(rho_syn.iloc[2] > he_thresh)
    assert bool(rho_syn.iloc[3] > he_thresh)
    assert np.isnan(rho_syn.iloc[4])
    # Exercise the same strict inequalities used by the actual signal generator.
    from finda_perp.experiments.crypto_dynamic_collateral import _he_daily_signal

    slots = pd.date_range("2024-01-01 15:00Z", periods=5, freq="D")
    rho_eq = pd.Series(
        [0.0, he_thresh, np.nextafter(he_thresh, np.inf), np.nan, 1.0],
        index=slots[:4].append(slots[4:] + pd.Timedelta(hours=1)),
    )
    daily = _he_daily_signal(rho_eq, he_thresh)
    assert daily.enter_raw.tolist() == [False, False, True, False, False]
    assert daily.exit_raw.tolist() == [True, False, False, False, False]

    s_ts = pd.Timestamp("2025-11-01 00:00:00+00:00")
    e_ts = pd.Timestamp("2025-11-20 23:00:00+00:00")
    ctx = prepare_crypto_context(start=s_ts, end=e_ts)
    tiered = prepare_tiered_krestenko_schedules(ctx)

    for sym, bp in ctx["base_panels"].items():
        is_15 = bp.index.hour == 15
        # Zero-Crossing has ZERO deadzone: at every 15:00 UTC bar, either enter_raw or exit_raw is True (never both, never neither)
        assert (bp.loc[is_15, "enter_raw"] ^ bp.loc[is_15, "exit_raw"]).all(), f"Deadzone found in {sym}"
        assert (~bp.loc[~is_15, "enter_raw"]).all() and (~bp.loc[~is_15, "exit_raw"]).all()
        # He daily variant & OU Cost-Amortization: mutually exclusive, 15:00 UTC only, finite positive OU band
        for sig_tbl in (ctx["he_signals"][sym], ctx["ou_signals"][sym]):
            assert not (sig_tbl["enter_raw"] & sig_tbl["exit_raw"]).any()
            assert (~sig_tbl.loc[~is_15, "enter_raw"]).all() and (~sig_tbl.loc[~is_15, "exit_raw"]).all()
        assert (ctx["ou_signals"][sym].loc[is_15, "band"] > 0.0).all()

    # Raw signal identity across every compared policy
    for sig_mode in ("zero_cross", "he_daily", "ou_cost_amort", "simple_carry"):
        for lkey, use_al in [
            ("fixed4", False),
            ("prior_fixed", False),
            ("kr_fedwire", False),
            ("kr_fedwire", True),
            ("kr_fedwire_next_open", True),
        ]:
            pmap = _build_realistic_panels(
                ctx, tiered, lkey, use_al, s_ts, e_ts, fixed_lev_val=2.5, signal_mode=sig_mode
            )
            _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode=sig_mode)


def test_h15_adhoc_closures_and_same_timestamp_tiebreak(tmp_path):
    """P0-1: Verify Fed Board ad-hoc H.15 closures (2021-06-18, 2024-12-24, 2025-01-09, 2025-12-24/26) and tie-breaking."""
    from finda_perp.experiments.crypto_dynamic_collateral import load_strict_causal_dtb3_hourly

    from finda_perp.experiments.crypto_dynamic_collateral import build_fed_board_open_dates

    dates = build_fed_board_open_dates("2020-12-23", "2025-12-29")
    for day in ("2020-12-24", "2021-06-18", "2024-12-24", "2025-01-09", "2025-12-24", "2025-12-26"):
        assert pd.Timestamp(day) not in dates
    assert pd.Timestamp("2020-12-28") in dates
    csv_h = tmp_path / "dtb3_adhoc.csv"
    pd.DataFrame(
        {
            "date": [
                "2024-12-20 00:00:00+00:00",  # publishes Mon 2024-12-23 16:15 EST (21:15 UTC)
                "2024-12-23 00:00:00+00:00",  # 2024-12-24 & 25 closed -> publishes Thu 2024-12-26 16:15 EST (21:15 UTC)
                "2024-12-24 00:00:00+00:00",  # same postponed pub timestamp 2024-12-26 16:15 EST -> must win tie-break
                "2025-01-07 00:00:00+00:00",  # publishes Wed 2025-01-08 16:15 EST
                "2025-01-08 00:00:00+00:00",  # 2025-01-09 Carter mourning closure -> publishes Fri 2025-01-10 16:15 EST
            ],
            "dtb3": [0.0420, 0.0425, 0.0428, 0.0430, 0.0435],
        }
    ).to_csv(csv_h, index=False)
    clk = pd.date_range("2024-12-24 20:00Z", "2025-01-11 00:00Z", freq="h")
    s = load_strict_causal_dtb3_hourly(clk, dtb3_csv=csv_h)
    # 2024-12-24 22:00Z must NOT yet see 2024-12-23 obs (still 0.0420)
    assert s.loc[pd.Timestamp("2024-12-24 22:00Z")] == pytest.approx(0.0420)
    assert s.loc[pd.Timestamp("2024-12-26 21:00Z")] == pytest.approx(0.0420)
    # After 2024-12-26 21:15 UTC, latest obs_date (2024-12-24 = 0.0428) wins the tie-break
    assert s.loc[pd.Timestamp("2024-12-26 22:00Z")] == pytest.approx(0.0428)
    # 2025-01-09 Carter mourning closure delays 2025-01-08 obs until 2025-01-10 21:15 UTC
    assert s.loc[pd.Timestamp("2025-01-09 22:00Z")] == pytest.approx(0.0430)
    assert s.loc[pd.Timestamp("2025-01-10 21:00Z")] == pytest.approx(0.0430)
    assert s.loc[pd.Timestamp("2025-01-10 22:00Z")] == pytest.approx(0.0435)


def test_raw_funding_events_post_open_ordering_and_terminal_close_guard():
    """P0-2 & P1: Positive-ms funding_events book AFTER bar-open fills; invalid terminal raw close raises ValueError."""
    idx = pd.date_range("2026-06-19 14:00Z", periods=4, freq="h")
    base = pd.DataFrame(
        {
            "spot": 100.0, "perp": 100.0, "mark": 100.0, "mark_open": 100.0, "mark_high": 100.0,
            "spot_value": 100.0, "perp_value": 100.0, "funding_cash_per_short_unit": 0.0, "dividend_per_unit": 0.0,
            "enter": [False, True, False, False], "exit": False, "trade": True, "terminal_close_valid": True,
            "rebalance": True, "leverage": 2.0, "spot_fee": 0.0, "perp_fee": 0.0, "mmr": 0.005, "rf_h": 0.0,
        },
        index=idx,
    )
    wire = pd.Series(True, index=idx)
    tok = pd.Series(0.0, index=idx)

    # Funding at idx[1] (the entry open bar): offset=0 books pre-open (short=0 -> funding=0),
    # offset=+2ms books post-open (short>0 -> receives funding cashflow!).
    p_pre = base.copy()
    p_pre["funding_events"] = pd.Series([(), ((0, 0.01, 100.0),), (), ()], index=idx, dtype=object)
    p_post = base.copy()
    p_post["funding_events"] = pd.Series([(), ((2, 0.01, 100.0),), (), ()], index=idx, dtype=object)
    bk_pre, _ = simulate_common_capital({"BTC": p_pre}, set(), tok, wire, buffer=0.0, cap=0.50)
    bk_post, _ = simulate_common_capital({"BTC": p_post}, set(), tok, wire, buffer=0.0, cap=0.50)
    assert bk_pre.loc[idx[1], "funding"] == pytest.approx(0.0, abs=1e-12)
    assert bk_post.loc[idx[1], "funding"] > 0.0

    # Invalid raw close on terminal bar with open crypto inventory must raise ValueError
    p_bad_term = base.copy()
    p_bad_term.loc[idx[-1], "terminal_close_valid"] = False
    with pytest.raises(ValueError, match="terminal close-out"):
        simulate_common_capital({"BTC": p_bad_term}, set(), tok, wire, buffer=0.0, cap=0.50)


def test_raw_funding_requires_complete_matching_hourly_panel(tmp_path):
    from finda_perp.experiments.crypto_dynamic_collateral import _load_funding_events_for_clock

    clock = pd.date_range("2024-06-01 00:00Z", periods=2, freq="h").as_unit("us")
    price = pd.Series([100.0, 101.0], index=clock)
    rates = pd.Series([0.001], index=clock[:1])
    raw = pd.DataFrame({
        "bar_time": clock[:1],
        "fundingTime_ms": [clock[0].value // 10**6 + 47],
        "fundingRate": [0.001],
        "funding_mark_price": [np.nan],
    })

    def load(frame):
        frame.to_csv(tmp_path / "BTC_funding_raw.csv", index=False)
        return _load_funding_events_for_clock("BTC", clock, price, rates, tmp_path)

    assert load(raw).tolist() == [((47, 0.001, 100.0),), ()]
    for invalid in (raw.iloc[:0], pd.concat([raw, raw]), raw.assign(fundingRate=0.002),
                    raw.assign(funding_mark_price=105.0), raw.assign(fundingTime_ms=clock[1].value // 10**6)):
        with pytest.raises(ValueError, match="funding|Funding"):
            load(invalid)


def test_market_funding_uses_calendar_hours_and_equal_coin_weights():
    from finda_perp.experiments.crypto_conference_validation import _market_funding_rates

    idx = pd.date_range("2024-12-31 20:00Z", periods=8, freq="h")
    events = {s: pd.Series([()] * 8, index=idx) for s in ("BTC", "SOL")}
    events["BTC"].iloc[4] = ((1, 0.0001, 10),)
    events["SOL"].iloc[0] = ((0, -0.0003, 5),)
    events["SOL"].iloc[2] = ((0, 0.0001, 5),)
    window = [("test", idx[0], idx[-1])]
    rates = _market_funding_rates(events, window).set_index("period")
    assert rates.loc["full", "equal_weight_apr_pct"] == pytest.approx(-0.0001 / 2 * 8760 / 8 * 100)
    assert rates.loc["2024", "hours"] == 4
    assert rates.loc["2025", "BTC_apr_pct"] == pytest.approx(0.0001 * 8760 / 4 * 100)
    with pytest.raises(ValueError, match="calendar"):
        _market_funding_rates({"BTC": events["BTC"].drop(idx[5])}, window)


def test_funding_parity_uses_terminal_cash_and_held_notional():
    from finda_perp.experiments.crypto_conference_validation import _funding_attribution

    idx = pd.date_range("2024-01-01", periods=8760, freq="h", tz="UTC")
    token = pd.Series(0.0, index=idx)
    token.iloc[[0, -1]] = 0.02
    book = pd.DataFrame(dict(nav=1.0, funding=0.0, fees=0.0, idle_yield=0.0, margin_yield=0.0,
                             crypto_short=0.5), index=idx)
    book.loc[idx[0], ["funding", "fees"]] = [0.01, 0.01]  # Net zero, both contributions must survive.
    book.loc[idx[1], ["funding", "margin_yield"]] = [-0.005, 0.005]
    book.loc[idx[-1], ["nav", "funding"]] = [1.03, 0.03]
    row = _funding_attribution(book, token, "test", "ou", "test", 1_000_000)
    assert row["excess_cagr_pp"] == pytest.approx(-1.04)
    assert row["fees_cagr_pp"] == pytest.approx(-0.03 / np.log1p(0.03))
    assert row["other_cagr_pp"] == pytest.approx(0.0)
    assert row["funding_usd"] == pytest.approx(35_000)
    assert row["held_funding_apr_pct"] == pytest.approx(7.0)
    assert row["breakeven_funding_apr_pct"] == pytest.approx(9.08)
    assert row["required_funding_usd"] == pytest.approx(45_400)
    assert row["short_usd_years"] * row["breakeven_funding_apr_pct"] / 100 - row["funding_usd"] == pytest.approx(10_400)
    flat = _funding_attribution(book.assign(nav=1.0), token * 0, "test", "ou", "test", 1.0)
    assert flat["funding_cagr_pp"] == pytest.approx(3.5)
    with pytest.raises(ValueError, match="short exposure"):
        _funding_attribution(book.assign(crypto_short=0.0), token, "test", "ou", "test", 1.0)
    with pytest.raises(ValueError, match="hours"):
        _funding_attribution(book, token.shift(freq="h"), "test", "ou", "test", 1.0)


def test_ou_benchmark_reconciles_entries_and_distinct_collateral_paths():
    from finda_perp.experiments.crypto_conference_validation import prepare_tiered_krestenko_schedules
    from finda_perp.experiments.crypto_ou_carry import run_window

    start = pd.Timestamp("2024-04-01 00:00Z")
    end = pd.Timestamp("2024-05-01 23:00Z")
    ctx = prepare_crypto_context(start=start, end=end)
    tiered = prepare_tiered_krestenko_schedules(ctx)
    result = run_window(ctx, tiered, "Main", start, end)
    stats, attribution = result["performance"].iloc[0], result["attribution"].iloc[0]
    nav = result["nav"].set_index("hour_utc")
    np.testing.assert_allclose(nav.passive, (1 + ctx["token_h"].loc[start:end]).cumprod())
    opened = result["holdings"].opened
    assert stats.n_entries == len(opened) > 0
    assert stats.entry_days == opened.dt.normalize().nunique()
    assert stats.entry_months == opened.dt.strftime("%Y-%m").nunique()
    for entry in result["holdings"].itertuples():
        assert ctx["ou_signals"][entry.symbol].at[entry.opened, "enter_raw"]
    assert attribution.usdt_fixed_path_cagr_pct == stats.usdt_onledger10m_cagr_pct
    cagr = 100 * (nav[["oes", "passive"]].iloc[-1] ** (8760 / len(nav)) - 1)
    assert stats.oes_onledger10m_cagr_pct == pytest.approx(cagr.oes, abs=.005)
    np.testing.assert_allclose(result["paired_vs_passive"].obs_cagr_diff_pp,
                               cagr.oes - cagr.passive, atol=1e-6)


def test_simple_carry_keeps_risk_exits_and_separates_fixed_orders_from_reinvestment():
    from finda_perp.experiments.crypto_conference_validation import (
        _build_realistic_panels, prepare_tiered_krestenko_schedules,
    )
    from finda_perp.experiments.crypto_simple_carry import SIGNAL, run_window

    start, end = pd.Timestamp("2024-04-01 00:00Z"), pd.Timestamp("2024-04-15 23:00Z")
    ctx = prepare_crypto_context(start=start, end=end)
    tiered = prepare_tiered_krestenko_schedules(ctx)
    # Force the legacy timing rule to stay flat and one symbol to lose eligibility.
    for panel in ctx["base_panels"].values():
        panel["enter_raw"], panel["exit_raw"] = False, True
    risk = tiered["feasible_schedules"]["kr_fedwire"]
    risk["BTCUSDT"].loc["2024-04-03"] = False
    panels = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, start, end,
                                    signal_mode=SIGNAL, use_raw_funding_events=True)
    for symbol, panel in panels.items():
        assert panel.enter.equals(risk[symbol])
        assert panel.exit.equals(~risk[symbol])
        assert panel.funding_events.equals(ctx["funding_events_map"][symbol])
    results = run_window(ctx, tiered, "Main", start, end)
    nav = results["nav"]
    attribution = results["attribution"].iloc[0]
    held = results["holdings"].query("symbol == 'BTCUSDT' and collateral == 'oes'")
    assert held.iloc[0].closed == pd.Timestamp("2024-04-03 00:00Z")
    assert held.iloc[1].opened >= pd.Timestamp("2024-04-04 00:00Z")
    assert (nav.fixed.iloc[-1] - nav.usdt.iloc[-1]) * 1e4 == pytest.approx(
        attribution.total_yield_cum_bp, abs=0.05)
    assert not nav.fixed.equals(nav.oes)
    cagr = (nav[["usdt", "oes", "passive"]].iloc[-1] ** (8760 / len(nav)) - 1) * 100
    for other in ("usdt", "passive"):
        paired = results["paired"].set_index("comparison").loc[f"oes_vs_{other}"]
        np.testing.assert_allclose(paired.obs_cagr_diff_pp, cagr.oes - cagr[other], atol=1e-6)


def test_future_perturbation_invariance_all_signals(monkeypatch, tmp_path):
    """Mutating future prices/funding/vol/DTB3 (including t0 intra-bar close/high) leaves signals, schedules, and pre-t0 orders/NAV identical."""
    import finda_perp.experiments.crypto_conference_validation as ccv
    import finda_perp.experiments.crypto_dynamic_collateral as cdc
    from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels

    s_ts = pd.Timestamp("2024-11-01 00:00:00+00:00")
    t0 = pd.Timestamp("2024-11-11 15:00:00+00:00")
    e_ts = pd.Timestamp("2024-11-16 23:00:00+00:00")

    raw_orig = load_asset_panels()
    orig_dtb3_loader = cdc.load_strict_causal_dtb3_hourly
    ctx_orig = cdc.prepare_crypto_context(start=s_ts, end=e_ts)
    tiered_orig = ccv.prepare_tiered_krestenko_schedules(ctx_orig)

    def _perturbed_panels():
        out = {}
        for sym, df in raw_orig.items():
            d = df.copy()
            # Perturb t0 same-bar future close/high/low/qvol (unknown at t0 open!) AND everything strictly > t0
            at_t0 = d["time"] == t0
            d.loc[at_t0, "S_close"] = d.loc[at_t0, "S_close"] * 1.4
            d.loc[at_t0, "F_close"] = d.loc[at_t0, "F_close"] * 1.4
            d.loc[at_t0, "M_close"] = d.loc[at_t0, "M_close"] * 1.4
            d.loc[at_t0, "F_high"] = d.loc[at_t0, "F_high"] * 1.5
            d.loc[at_t0, "M_high"] = d.loc[at_t0, "M_high"] * 1.5
            d.loc[at_t0, "F_qvol"] = d.loc[at_t0, "F_qvol"] * 0.2
            fut = d["time"] > t0
            d.loc[fut, "fr"] = d.loc[fut, "fr"] + 0.05
            d.loc[fut, "S_open"] = d.loc[fut, "S_open"] * 1.5
            d.loc[fut, "S_close"] = d.loc[fut, "S_close"] * 1.5
            d.loc[fut, "F_open"] = d.loc[fut, "F_open"] * 1.8
            d.loc[fut, "F_close"] = d.loc[fut, "F_close"] * 1.8
            d.loc[fut, "M_close"] = d.loc[fut, "M_close"] * 1.8
            d.loc[fut, "F_qvol"] = d.loc[fut, "F_qvol"] * 0.1
            out[sym] = d
        return out

    def _perturbed_dtb3(clock, **kwargs):
        s = orig_dtb3_loader(clock, **kwargs).copy()
        s.loc[s.index > t0] = s.loc[s.index > t0] + 0.10
        return s

    # Perturb the matching raw settlement feed as well, keeping both inputs consistent.
    load_events = cdc._load_funding_events_for_clock
    for sym in cdc.SYMBOLS:
        name = f"{sym}_funding_raw.csv"
        raw = pd.read_csv(cdc.ROOT / "data" / "raw" / "crypto_arb" / name)
        raw.loc[pd.to_datetime(raw.bar_time, utc=True) > t0, "fundingRate"] += 0.05
        raw.to_csv(tmp_path / name, index=False)

    monkeypatch.setattr(cdc, "_load_funding_events_for_clock", lambda *args: load_events(*args, raw_dir=tmp_path))
    monkeypatch.setattr(cdc, "load_asset_panels", _perturbed_panels)
    monkeypatch.setattr(cdc, "load_strict_causal_dtb3_hourly", _perturbed_dtb3)
    ctx_pert = cdc.prepare_crypto_context(start=s_ts, end=e_ts)
    monkeypatch.setattr(ccv, "load_asset_panels", _perturbed_panels, raising=False)
    # Prepare tiered schedules with perturbed panels via local import monkeypatch
    import finda_perp.experiments.carry_robustness_and_empirical as cre
    monkeypatch.setattr(cre, "load_asset_panels", _perturbed_panels)
    tiered_pert = ccv.prepare_tiered_krestenko_schedules(ctx_pert)

    for sym in cdc.SYMBOLS:
        bp0 = ctx_orig["base_panels"][sym].loc[:t0]
        bp1 = ctx_pert["base_panels"][sym].loc[:t0]
        assert bp0["enter_raw"].equals(bp1["enter_raw"])
        assert bp0["exit_raw"].equals(bp1["exit_raw"])
        assert bp0["leverage"].equals(bp1["leverage"])
        assert tiered_orig["lev_schedules"]["kr_fedwire"][sym].loc[:t0].equals(
            tiered_pert["lev_schedules"]["kr_fedwire"][sym].loc[:t0]
        )
        for key in ("he_signals", "ou_signals"):
            assert ctx_orig[key][sym].loc[:t0, "enter_raw"].equals(ctx_pert[key][sym].loc[:t0, "enter_raw"])
            assert ctx_orig[key][sym].loc[:t0, "exit_raw"].equals(ctx_pert[key][sym].loc[:t0, "exit_raw"])
        bs0 = ctx_orig["bar_stats"][sym].loc[:t0]
        bs1 = ctx_pert["bar_stats"][sym].loc[:t0]
        assert bs0["qvol_prev"].equals(bs1["qvol_prev"])
        assert bs0["vol_1h_prev"].equals(bs1["vol_1h_prev"])

    # Verify actual simulated orders (<= t0 open) and pre-t0 NAV (< t0) are bit-for-bit identical!
    for sig_mode in ("zero_cross", "he_daily", "ou_cost_amort", "simple_carry"):
        pm0 = ccv._build_realistic_panels(ctx_orig, tiered_orig, "kr_fedwire", True, s_ts, e_ts, signal_mode=sig_mode)
        pm1 = ccv._build_realistic_panels(ctx_pert, tiered_pert, "kr_fedwire", True, s_ts, e_ts, signal_mode=sig_mode)
        bk0, o0 = simulate_common_capital(
            pm0, set(), ctx_orig["token_h"], ctx_orig["wire"], buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, mmr_brackets=ccv.BINANCE_MMR_BRACKETS,
            aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        )
        bk1, o1 = simulate_common_capital(
            pm1, set(), ctx_pert["token_h"], ctx_pert["wire"], buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, mmr_brackets=ccv.BINANCE_MMR_BRACKETS,
            aum_usd=10e6, on_ledger_impact_aum=10e6, impact_y=0.7,
        )
        t_prev = t0 - pd.Timedelta(hours=1)
        np.testing.assert_allclose(bk0.loc[:t_prev, "nav"], bk1.loc[:t_prev, "nav"], rtol=0.0, atol=1e-12)
        o0_pre = o0[pd.to_datetime(o0["fill_ts"], utc=True) <= t0].reset_index(drop=True)
        o1_pre = o1[pd.to_datetime(o1["fill_ts"], utc=True) <= t0].reset_index(drop=True)
        assert o0_pre["kind"].eq("enter").any(), f"Expected non-empty orders under {sig_mode} before {t0}"
        for orders in (o0_pre, o1_pre):
            entries = orders[orders["kind"] == "enter"]
            assert (entries.decision_ts == entries.fill_ts - pd.Timedelta(milliseconds=1)).all()
        assert len(o0_pre) == len(o1_pre)
        assert o0_pre["symbol"].equals(o1_pre["symbol"])
        assert o0_pre["kind"].equals(o1_pre["kind"])
        np.testing.assert_allclose(o0_pre["qty"].to_numpy(float), o1_pre["qty"].to_numpy(float), rtol=0.0, atol=1e-12)


def test_paired_bootstrap_retains_small_differences_and_counts_utc_days():
    from finda_perp.experiments.crypto_dynamic_collateral import _paired_block_bootstrap

    days = pd.date_range("2024-04-01", periods=10, freq="D", tz="UTC")
    a = pd.Series(np.power(1 + 0.000005, np.arange(1, 11) / 365), index=days)
    b = pd.Series(1.0, index=days)
    orders = pd.DataFrame({"kind": ["liquidation"] * 2, "fill_ts": [days[0], days[0] + pd.Timedelta(hours=4)]})
    empty = orders.iloc[:0]
    result = _paired_block_bootstrap(a, b, orders, empty, n_boot=100, cagr_decimals=6)
    assert result["obs_liq_days_diff"] == 1
    assert result["obs_cagr_diff_pp"] == result["cagr_ci_lo_pp"] == result["cagr_ci_hi_pp"] == 0.0005
    with pytest.raises(ValueError, match="matching"):
        _paired_block_bootstrap(a, b.drop(days[4]), orders, empty)


def test_he_sensitivity_changes_only_the_daily_entry_cost():
    from finda_perp.experiments.crypto_he_sensitivity import _entry_rule

    times = pd.date_range("2024-04-01 15:00Z", periods=5, freq="24h").append(
        pd.DatetimeIndex(["2024-04-06 16:00Z"])
    )
    rho = pd.Series([0.50, 0.60, 0.80, 0.80, np.nan, 2.0], index=times)
    cost = pd.Series([4, 4, 4, 3.5, 4, 4], index=times) * 1e-4
    assert _entry_rule(rho, cost, "base").tolist() == [False, True, True, True, False, False]
    assert _entry_rule(rho, cost, "floor").tolist() == [False, False, True, True, False, False]
    assert _entry_rule(rho, cost, "impact2m").tolist() == [False, False, False, True, False, False]
