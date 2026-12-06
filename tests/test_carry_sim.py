"""Hand-verified unit tests for ③ P0-fixed carry simulator (entry, funding, mark-only liq, 2x2 monotonicity)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    build_dynamic_buffer_schedule,
    build_fedwire_hourly_mask,
    build_fedwire_preclose_mask,
    compute_fixed_path_2x2_attribution,
    compute_vol_only_leverage_schedule,
    default_collateral_suite,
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
    np.testing.assert_allclose(curve.cum_funding_pnl, [0, 0, q * 0.1, q * 0.1])


def test_crypto_cumulative_fees_include_terminal_close():
    spot, perp = [100.0] * 4, [101.0] * 4
    df = _make_hourly_df(spot, spot, perp, perp, rf=0.0)
    spec = CollateralSpec(name="USDT", idle_yield_mode="zero", margin_yield_mode="zero", haircut=0.0)
    _, curve = simulate_carry_p0_fixed(df, 2.0, spec, tier="low", rebal_hours=None)
    qty = curve.short_qty.iloc[1]
    assert qty > 0
    fee = qty * (100 * 0.000225 + 101 * 0.000018)
    np.testing.assert_allclose(curve.cum_fees, [0, fee, fee, 2 * fee])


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
    """Open-gap above barrier on a NON-funding bar MUST liquidate before pending normal exit."""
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
    """Fixed-order-path 2x2 attribution has exact additivity (Idle + Margin == Total, interaction == 0)."""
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


def test_vol_only_leverage_schedule_strictly_causal():
    """Perturbing future F_close after index t MUST NOT change VolOnly leverage at or before t."""
    rng = np.random.default_rng(7)
    n = 300
    f1 = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.006, size=n)))
    f2 = f1.copy()
    f2[200:] *= np.exp(np.cumsum(rng.normal(0.0, 0.04, size=n - 200)))
    df1 = _make_hourly_df(f1, f1, f1, f1)
    df2 = _make_hourly_df(f2, f2, f2, f2)
    s1 = compute_vol_only_leverage_schedule(df1, k_sigma=6.0, vol_window_hours=120, min_periods=24)
    s2 = compute_vol_only_leverage_schedule(df2, k_sigma=6.0, vol_window_hours=120, min_periods=24)
    assert np.allclose(s1[:200], s2[:200], atol=1e-12)
    assert float(s2[250:].mean()) < float(s1[250:].mean())


def test_simulate_carry_with_dynamic_leverage_schedule():
    """Dynamic leverage schedule applies leverage_schedule[t-1] causally and tracks AvgActiveLeverage."""
    n = 120
    S = np.full(n, 100.0)
    F = np.full(n, 101.0)
    df = _make_hourly_df(S, S, F, F, rf=0.04)
    sched = np.full(n, 2.5, dtype=float)
    sched[48:] = 4.5
    spec = default_collateral_suite()["TT_Full_1_1_Ideal"]
    summary, out = simulate_carry_p0_fixed(
        df, leverage=1.0, spec=spec, tier="low", rebal_hours=24.0, leverage_schedule=sched
    )
    assert summary["Entries"] == 1
    assert 2.5 < summary["AvgActiveLeverage"] < 4.5
    assert math.isclose(float(out.loc[1, "target_lev"]), 2.5, rel_tol=1e-6)
    assert math.isclose(float(out.loc[110, "target_lev"]), 4.5, rel_tol=1e-6)


def test_fedwire_hourly_mask_spring_dst_and_long_closure_preclose():
    """Verify spring-DST Saturday night is strictly closed and preclose ignores weekday 2h maintenance."""
    # 2024-03-04 (Mon) .. 2024-03-12 (Tue) spans US spring-forward DST on 2024-03-10 02:00 EST -> 03:00 EDT
    times = pd.Series(pd.date_range("2024-03-04 00:00", "2024-03-12 00:00", freq="1h", tz="UTC"))
    is_open = build_fedwire_hourly_mask(times)

    # 2024-03-10 04:00 UTC == Sat 2024-03-09 23:00 EST -> MUST be CLOSED (next calendar day is Sunday!)
    sat_dst_idx = int(times[times == pd.Timestamp("2024-03-10 04:00:00+00:00")].index[0])
    assert not bool(is_open[sat_dst_idx])

    # Pre-close mask with min_closure_hours=12 must ONLY fire on Fri 18:00 EST (2024-03-08 23:00 UTC),
    # NEVER on Mon-Thu 18:00 EST (2h daily maintenance window 19:00-21:00 EST)
    pre_mask, dur = build_fedwire_preclose_mask(times, min_closure_hours=12)
    fired_times = list(times[pre_mask])
    assert fired_times == [pd.Timestamp("2024-03-08 23:00:00+00:00")]
    assert float(dur[pre_mask][0]) >= 48.0


def test_fedwire_rebal_only_allows_weekend_entry_but_blocks_weekend_topup():
    """Verify fedwire_block_entry=False decouples entry blocking from margin top-up blocking."""
    # Start Sat 2026-05-09 00:00 UTC (Fedwire closed all Saturday/Sunday until Sun 21:00 EDT = Mon 01:00 UTC)
    n = 48
    S = np.full(n, 100.0)
    F = np.full(n, 101.0)
    df = _make_hourly_df(S, S, F, F, rf=0.04, start="2026-05-09 00:00")
    suite = default_collateral_suite()
    s_both, _ = simulate_carry_p0_fixed(df, leverage=3.0, spec=suite["TT_IdleOnly_FedwireDelay"], tier="low")
    s_rebal_only, _ = simulate_carry_p0_fixed(df, leverage=3.0, spec=suite["TT_IdleOnly_FedwireRebalOnly"], tier="low")
    assert s_both["Entries"] == 0 and s_both["EntryDelayedEpisodes"] == 1
    assert s_rebal_only["Entries"] == 1 and s_rebal_only["EntryDelayedEpisodes"] == 0


def test_dynamic_buffer_schedule_only_long_closures():
    """DynBuf steps up to weekend_buffer ONLY on long (>=12h) closures, never Mon-Thu 2h maintenance."""
    times = pd.Series(pd.date_range("2024-03-04 00:00", "2024-03-12 00:00", freq="1h", tz="UTC"))
    buf = build_dynamic_buffer_schedule(times, base_buffer=0.0, weekend_buffer=0.05, min_closure_hours=12)
    # Tue 2024-03-05 23:00 UTC (Tue 18:00 EST) and Wed 00:00 UTC (Tue 19:00 EST 2h maintenance) -> 0.0
    tue_18 = int(times[times == pd.Timestamp("2024-03-05 23:00:00+00:00")].index[0])
    tue_19 = int(times[times == pd.Timestamp("2024-03-06 00:00:00+00:00")].index[0])
    assert buf[tue_18] == 0.0 and buf[tue_19] == 0.0
    # Fri 2024-03-08 23:00 UTC (Fri 18:00 EST preclose) and Sat 2024-03-09 12:00 UTC -> 0.05
    fri_18 = int(times[times == pd.Timestamp("2024-03-08 23:00:00+00:00")].index[0])
    sat_12 = int(times[times == pd.Timestamp("2024-03-09 12:00:00+00:00")].index[0])
    mon_02 = int(times[times == pd.Timestamp("2024-03-11 02:00:00+00:00")].index[0])
    assert buf[fri_18] == 0.05 and buf[sat_12] == 0.05 and buf[mon_02] == 0.0


def test_two_bucket_buffer_rescue_and_zero_yield_on_ex_cash():
    """Exchange USDC buffer earns 0% yield and rescues weekend margin top-ups without Fedwire."""
    # Start Fri 2026-05-08 18:00 UTC (Fri 14:00 EDT, Fedwire open), enter at bar 1, then rally on Sat
    n = 60
    S = np.full(n, 100.0)
    F = np.full(n, 101.0)
    # Rally +10% at bar 25 (Sat 19:00 UTC, Fedwire closed) -> triggers 24h rebalance top-up!
    S[25:] = 110.0
    F[25:] = 111.1
    df = _make_hourly_df(S, S, F, F, rf=0.05, start="2026-05-08 18:00")
    spec = default_collateral_suite()["TT_IdleOnly_FedwireDelay"]

    # Static 0% buffer: weekend top-up blocked
    s0, _ = simulate_carry_p0_fixed(df, leverage=4.0, spec=spec, tier="zero", rebal_hours=24.0, exchange_buffer_target=0.0)
    # Static 10% buffer: on-exchange USDC rescues weekend top-up immediately
    s10, out10 = simulate_carry_p0_fixed(df, leverage=4.0, spec=spec, tier="zero", rebal_hours=24.0, exchange_buffer_target=0.10)
    assert s0["RebalDelayedEpisodes"] >= 1 and s0["BufferRescues"] == 0
    assert s10["BufferRescues"] >= 1 and s10["BufferInjected_pctInit"] > 0.0
    assert out10["ex_cash_bal"].iloc[1] > 0.0

    # Verify flat exchange_cash earns strictly 0% yield (only external idle_cash earns r_idle)
    df_flat = _make_hourly_df(np.full(2000, 100.0), np.full(2000, 100.0), np.full(2000, 99.8), np.full(2000, 99.8), rf=0.05, start="2026-05-04 00:00")
    sp_id = default_collateral_suite()["TT_IdleOnly_1_0"]
    sf0, _ = simulate_carry_p0_fixed(df_flat, leverage=2.0, spec=sp_id, tier="low", exchange_buffer_target=0.0)
    sf10, _ = simulate_carry_p0_fixed(df_flat, leverage=2.0, spec=sp_id, tier="low", exchange_buffer_target=0.10)
    assert math.isclose(sf10["PnL_IdleYield_pct"], sf0["PnL_IdleYield_pct"] * 0.90, rel_tol=2e-2)


def test_same_exchange_spot_proceeds_rebalances_during_fedwire_closure():
    """allow_spot_proceeds_for_topup=True rebalances on weekends from spot proceeds while keeping external idle_cash frozen."""
    n = 60
    S = np.full(n, 100.0)
    F = np.full(n, 101.0)
    S[25:] = 112.0
    F[25:] = 113.12
    df = _make_hourly_df(S, S, F, F, rf=0.04, start="2026-05-08 18:00")
    spec = default_collateral_suite()["TT_IdleOnly_FedwireDelay"]
    s_same, _ = simulate_carry_p0_fixed(
        df, leverage=4.0, spec=spec, tier="low", rebal_hours=24.0, allow_spot_proceeds_for_topup=True
    )
    assert s_same["RebalDelayedEpisodes"] == 0
    assert s_same["Rebalances"] >= 1


def test_liquidation_event_ledger_and_barrier_synced_unwind():
    """Verify liquidation ledger records exact event metadata and barrier_synced bounds spot unwind in [S_low, S_high]."""
    # Bar 0: enter signal; Bar 1: enter at S=100, F=101, L=5 (barrier ~ 120.597)
    # Bar 2: intrabar wick up to M_high=125 (liquidates short!), then spot crashes to S_close=85 and Bar 3 S_open=85
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 100.0, 85.0, 85.0],
        S_close=[100.0, 100.0, 85.0, 85.0, 85.0],
        F_open=[101.0, 101.0, 101.0, 85.0, 85.0],
        F_close=[101.0, 101.0, 85.0, 85.0, 85.0],
        M_open=[101.0, 101.0, 101.0, 85.0, 85.0],
        M_high=[101.0, 101.0, 125.0, 85.0, 85.0],
        rf=0.0,
    )
    df["S_high"] = [100.0, 100.0, 124.0, 85.0, 85.0]
    df["S_low"] = [100.0, 100.0, 85.0, 85.0, 85.0]
    spec = default_collateral_suite()["USDT_0_0"]

    s_next, out_next = simulate_carry_p0_fixed(df, leverage=5.0, spec=spec, tier="zero", spot_unwind_mode="next_bar_open")
    s_sync, out_sync = simulate_carry_p0_fixed(df, leverage=5.0, spec=spec, tier="zero", spot_unwind_mode="barrier_synced")
    assert s_next["Liquidations"] == 1 and s_sync["Liquidations"] == 1
    ev_next = out_next.attrs["liq_events"]
    ev_sync = out_sync.attrs["liq_events"]
    assert len(ev_next) == 1 and ev_next[0]["liq_type"] == "intrabar"
    # Under barrier_synced, spot unwinds near ~119.4 (inside [85, 124]), avoiding the -15% post-wick spot crash!
    assert 85.0 <= ev_sync[0]["spot_unwind_price"] <= 124.0
    assert s_sync["FinalNAV"] > s_next["FinalNAV"] + 0.20


def test_pandas_microsecond_timestamp_unit_safety():
    """Pandas 3.0+ uses datetime64[us, UTC] by default; simulator must give bit-identical results to ns."""
    n = 72
    S = np.full(n, 100.0)
    F = np.full(n, 101.0)
    df_ns = _make_hourly_df(S, S, F, F, rf=0.04)
    df_us = df_ns.copy()
    df_us["time"] = df_us["time"].astype("datetime64[us, UTC]")
    spec = default_collateral_suite()["TT_Full_1_1_Ideal"]
    s_ns, _ = simulate_carry_p0_fixed(df_ns, leverage=4.0, spec=spec, tier="low", rebal_hours=24.0)
    s_us, _ = simulate_carry_p0_fixed(df_us, leverage=4.0, spec=spec, tier="low", rebal_hours=24.0)
    assert s_ns["Rebalances"] == s_us["Rebalances"] and s_ns["Rebalances"] >= 2
    assert math.isclose(s_ns["FinalNAV"], s_us["FinalNAV"], rel_tol=1e-12)


def test_dynbuf_sliced_weekend_boundary_and_missing_bar_retry():
    """Sliced tail of a 49h weekend still receives weekend_buffer, and missing bar retries DynBuf step."""
    # Sun 2024-03-10 23:00 UTC (Sun 19:00 EDT — last 2h of 49h weekend before 21:00 EDT reopen)
    t_slice = pd.Series(pd.date_range("2024-03-10 23:00", periods=4, freq="1h", tz="UTC"))
    buf_slice = build_dynamic_buffer_schedule(t_slice, base_buffer=0.0, weekend_buffer=0.05, min_closure_hours=12)
    assert buf_slice[0] == 0.05 and buf_slice[1] == 0.05 and buf_slice[2] == 0.0

    # Active position entering Thu, then missing price at exact Fri preclose -> must retry step-up on next open bar
    df = _make_hourly_df(np.full(30, 100.0), np.full(30, 100.0), np.full(30, 101.0), np.full(30, 101.0), rf=0.04, start="2026-05-04 00:00")
    buf_custom = np.zeros(30, dtype=float)
    buf_custom[10:] = 0.05
    df.loc[10, "S_open"] = np.nan  # bar 10 missing -> retry must fire at bar 11!
    spec = default_collateral_suite()["TT_IdleOnly_1_0"]
    _, out = simulate_carry_p0_fixed(df, leverage=4.0, spec=spec, tier="low", rebal_hours=168.0, exchange_buffer_schedule=buf_custom)
    assert out.loc[9, "ex_cash_bal"] < 1e-6
    assert out.loc[11, "ex_cash_bal"] > 0.04


def test_same_rule_two_bucket_zero_buffer_control_and_actual_unwind_ledger():
    """force_two_bucket=True keeps idle_cash frozen on weekends, and liq_events records actual delayed unwind bar."""
    df = _make_hourly_df(
        S_open=[100.0, 100.0, 100.0, np.nan, 92.0, 92.0],
        S_close=[100.0, 100.0, 95.0, 93.0, 92.0, 92.0],
        F_open=[101.0, 101.0, 101.0, 93.0, 92.0, 92.0],
        F_close=[101.0, 101.0, 95.0, 93.0, 92.0, 92.0],
        M_open=[101.0, 101.0, 101.0, 93.0, 92.0, 92.0],
        M_high=[101.0, 101.0, 125.0, 93.0, 92.0, 92.0],
        rf=0.0,
        start="2026-05-08 20:00",
    )
    spec = default_collateral_suite()["TT_IdleOnly_FedwireDelay"]
    s, out = simulate_carry_p0_fixed(
        df, leverage=5.0, spec=spec, tier="zero", force_two_bucket=True, exchange_buffer_target=0.0
    )
    ev = out.attrs["liq_events"]
    assert s["Liquidations"] == 1 and len(ev) == 1
    # Bar 3 S_open is NaN -> actual spot unwind MUST execute at Bar 4 (price 92.0), matching ledger!
    assert math.isclose(ev[0]["spot_unwind_price"], 92.0, rel_tol=1e-6)
    assert ev[0]["spot_unwind_time"] == str(out.loc[4, "time"])
    assert ev[0]["spot_unwind_fee"] > 0.0


def test_overlay_scales_both_legs_and_keeps_saved_budget_outside_exchange():
    df = _make_hourly_df([100.] * 4, [100.] * 4, [101.] * 4, [101.] * 4, rf=0.0)
    base = dict(
        df=df, spec=CollateralSpec("Cash", "zero", "zero", haircut=0),
        tier="zero", leverage=4.0, exchange_buffer_target=0.02,
        rebal_hours=1.0, initial_wealth=1.0,
    )
    _, full = simulate_carry_p0_fixed(**base)
    _, scaled = simulate_carry_p0_fixed(**base, deployment_scale=np.array([1., 0.5, 1., 1.]))
    np.testing.assert_allclose(scaled["short_qty"], full["short_qty"] * [1., 1., 0.5, 1.])
    # Both legs are booked at the same unit quantity; at fixed prices NAV never changes.
    np.testing.assert_allclose(scaled["nav"], 1.)
    assert math.isclose(scaled.loc[2, "ex_cash_bal"], 0.02)
    assert math.isclose(scaled.loc[2, "idle_bal"], 0.49)
    assert math.isclose(scaled.loc[2, "margin_bal"], 101. * scaled.loc[2, "short_qty"] / 4.)
    _, scaled_entry = simulate_carry_p0_fixed(**base, deployment_scale=np.full(4, 0.5))
    assert math.isclose(scaled_entry.loc[1, "idle_bal"], 0.49)
    assert math.isclose(scaled_entry.loc[1, "ex_cash_bal"], 0.02)
