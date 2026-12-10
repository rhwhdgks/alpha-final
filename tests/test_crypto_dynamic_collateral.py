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
