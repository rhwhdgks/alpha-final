"""Unit and regression tests for Window 3 US equity/ETF carry simulator & dynamic shared pool."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from finda_perp.experiments.equity_carry_and_shared_pool import (
    CRYPTO_ONE_WAY_FEE,
    EQUITY_ONE_WAY_FEE,
    build_shared_pool_comparison,
)
from finda_perp.strategies.equity_carry_sim import (
    EQUITY_CARRY_DIR,
    EquityCarryConfig,
    compute_equity_vol_cap_schedule,
    load_equity_carry_panel,
    simulate_equity_carry,
)


def _make_equity_hourly_df(
    n: int = 120,
    price: float = 100.0,
    fr_8h: float = 0.0002,
    rwa_ann: float = 0.0365,
    start: str = "2026-05-18 00:00",
) -> pd.DataFrame:
    times = pd.date_range(start, periods=n, freq="1h", tz="UTC")
    et = times.tz_convert("America/New_York")
    is_weekday = et.weekday < 5
    is_us_close = is_weekday & (et.hour == 15)
    has_funding = (times.hour % 8 == 0)
    fr = np.where(has_funding, fr_8h, 0.0)
    s_obs = np.where(is_us_close, price, np.nan)
    return pd.DataFrame({
        "time": times,
        "F_open": np.full(n, price, dtype=float),
        "F_high": np.full(n, price, dtype=float),
        "F_low": np.full(n, price, dtype=float),
        "F_close": np.full(n, price, dtype=float),
        "M_open": np.full(n, price, dtype=float),
        "M_high": np.full(n, price, dtype=float),
        "M_low": np.full(n, price, dtype=float),
        "M_close": np.full(n, price, dtype=float),
        "fr": fr,
        "fr_regular": fr,
        "fr_usd_per_unit": fr * price,
        "funding_mark": np.full(n, price, dtype=float),
        "has_funding": has_funding,
        "is_us_close": is_us_close,
        "S_close_obs": s_obs,
        "S_mtm": pd.Series(s_obs).ffill().to_numpy(dtype=float),
        "dividend": np.zeros(n, dtype=float),
        "dtb3": np.full(n, 0.04, dtype=float),
        "rwa_ann": np.full(n, rwa_ann, dtype=float),
        "ann_fr_7d_lag": np.full(n, fr_8h * 1095.0, dtype=float),
        "mark_missing": np.zeros(n, dtype=bool),
    })


def test_closing_bar_intrabar_m_high_precedes_close_execution():
    """P0 #1: intrabar M_high on 15:00-16:00 ET bar MUST precede 16:00 ET entry/exit/rebalance."""
    # Case A: New entry at 16:00 ET on bar us_idx[0] MUST NOT be liquidated by a 15:00-16:00 pre-entry M_high spike!
    df_a = _make_equity_hourly_df(n=96, price=100.0, fr_8h=0.0002, rwa_ann=0.0)
    us_idx = df_a.index[df_a["is_us_close"]].tolist()
    df_a.loc[us_idx[0], "M_high"] = 140.0  # Pre-entry spike during 15:00-16:00 ET
    cfg = EquityCarryConfig(leverage=4.0, always_on=True, spot_fee=0.0, perp_fee=0.0, t_plus_1_settlement=False)
    s_a, out_a = simulate_equity_carry(df_a, cfg)
    assert s_a["Liquidations"] == 0
    assert bool(out_a.loc[us_idx[0], "active"])
    assert out_a.filter(like="liquidation_").isna().all().all()

    # Case B: Existing short entering bar us_idx[1] IS liquidated by 15:00-16:00 M_high BEFORE a 16:00 ET want_out exit!
    df_b = _make_equity_hourly_df(n=96, price=100.0, fr_8h=0.0002, rwa_ann=0.0)
    us_idx_b = df_b.index[df_b["is_us_close"]].tolist()
    # Force exit signal at us_idx_b[1] (16:00 ET) while M_high spikes to 140 during 15:00-16:00 ET!
    df_b.loc[us_idx_b[1], "M_high"] = 140.0
    df_b.loc[us_idx_b[1]:, "fr_regular"] = -0.01  # triggers exit signal on us_idx_b[1]
    cfg_b = EquityCarryConfig(leverage=4.0, always_on=False, enter_ann_fr=0.03, exit_ann_fr=0.0, spot_fee=0.0, perp_fee=0.0)
    # Use precomputed ann_fr_7d_lag without fr_regular to control exact signal cleanly
    df_b = df_b.drop(columns=["fr_regular"])
    df_b.loc[:us_idx_b[0], "ann_fr_7d_lag"] = 0.10
    df_b.loc[us_idx_b[1]:, "ann_fr_7d_lag"] = -0.05
    s_b, out_b = simulate_equity_carry(df_b, cfg_b)
    assert s_b["Liquidations"] == 1
    assert bool(out_b.loc[us_idx_b[1], "liquidated"])
    ev = out_b.loc[us_idx_b[1]]
    assert ev.liquidation_cause == "mark_high"
    assert ev.liquidation_trigger_mark == 140
    q = out_b.loc[us_idx_b[1] - 1, "perp_qty"]
    assert np.isclose(ev.liquidation_extra_margin,
                      q * (1.0 + cfg.mmr) * (ev.liquidation_trigger_mark - ev.liquidation_barrier_mark))
    # Intrabar 15:00-16:00 liquidation conservatively waits until next US close (us_idx_b[2]) to unwind spot
    assert bool(out_b.loc[us_idx_b[1], "pending_unwind"])
    assert not bool(out_b.loc[us_idx_b[2], "pending_unwind"])


def test_open_gap_liquidation_on_us_close_day_unwinds_same_day_close():
    """P0 #2: Liquidation at 15:00 ET bar open (before 15:50 MOC cutoff) unwinds at today's 16:00 ET close."""
    df = _make_equity_hourly_df(n=96, price=100.0, fr_8h=0.0002, rwa_ann=0.0)
    us_idx = df.index[df["is_us_close"]].tolist()
    # Open-gap spike at 15:00 ET on day 2 liquidates existing short at bar open -> unwinds at 16:00 ET same bar!
    df.loc[us_idx[1], "M_open"] = 140.0
    cfg = EquityCarryConfig(leverage=4.0, always_on=True, spot_fee=0.0, perp_fee=0.0)
    s, out = simulate_equity_carry(df, cfg)
    assert s["Liquidations"] == 1
    assert bool(out.loc[us_idx[1], "liquidated"])
    assert out.loc[us_idx[1], "liquidation_cause"] == "mark_open"
    assert not bool(out.loc[us_idx[1], "pending_unwind"])
    assert out.loc[us_idx[1], "deployed"] == 0.0
    # Proceeds sit in unsettled_cash under T+1 until us_idx[2]!
    assert out.loc[us_idx[1], "unsettled_cash"] > 0.5
    assert out.loc[us_idx[2], "unsettled_cash"] == 0.0


def test_t_plus_1_spot_settlement_and_dividend_receivable():
    """P0 #3: Spot sale proceeds wait T+1 (0% yield), dividends sit in div_receivable until pay date."""
    df = _make_equity_hourly_df(n=144, price=100.0, fr_8h=0.0001, rwa_ann=0.10).drop(columns=["fr_regular"])
    us_idx = df.index[df["is_us_close"]].tolist()
    # Enter at us_idx[0], ex-date dividend at us_idx[1], normal exit at us_idx[2]
    df.loc[:us_idx[1], "ann_fr_7d_lag"] = 0.10
    df.loc[us_idx[2]:, "ann_fr_7d_lag"] = -0.05
    df.loc[us_idx[1], "dividend"] = 1.0
    df.loc[us_idx[1] - 19, "fr"] = -0.01  # Ex-date 00:00 UTC special funding adjustment
    df.loc[us_idx[1] - 19, "fr_usd_per_unit"] = -1.0
    df.loc[us_idx[1] - 19, "has_funding"] = True

    cfg_g = EquityCarryConfig(leverage=4.0, spot_fee=0.0, perp_fee=0.0, dividend_withholding=0.0, t_plus_1_settlement=True, div_pay_delay_days=15)
    cfg_t = EquityCarryConfig(leverage=4.0, spot_fee=0.0, perp_fee=0.0, dividend_withholding=0.30, t_plus_1_settlement=True, div_pay_delay_days=15)
    s_g, out_g = simulate_equity_carry(df, cfg_g)
    s_t, _ = simulate_equity_carry(df, cfg_t)

    # Dividend booked in div_receivable (not immediately spendable cash!)
    assert out_g.loc[us_idx[1], "div_receivable"] > 0.0
    np.testing.assert_allclose(out_g.cum_dividends.iloc[us_idx[1]:], out_g.loc[us_idx[1], "div_receivable"])
    assert math.isclose(s_t["PnL_Dividends_pct"], s_g["PnL_Dividends_pct"] * 0.70, rel_tol=2e-2)
    assert s_g["FinalNAV"] > s_t["FinalNAV"]
    # Normal exit at us_idx[2] places spot proceeds in unsettled_cash until us_idx[3] (T+1), NOT idle_tt!
    assert out_g.loc[us_idx[2], "unsettled_cash"] > 0.7
    assert out_g.loc[us_idx[2], "idle_tt"] < 0.3
    assert out_g.loc[us_idx[3], "unsettled_cash"] == 0.0
    assert out_g.loc[us_idx[3], "idle_tt"] > 0.9


def test_equity_carry_fragmented_weekend_liquidation_waits_for_next_us_close():
    """Off-hours weekend perp liquidation MUST wait until next regular US close (Monday) to unwind TradFi spot."""
    df = _make_equity_hourly_df(n=120, price=100.0, fr_8h=0.0002, rwa_ann=0.0, start="2026-05-15 00:00")
    us_idx = df.index[df["is_us_close"]].tolist()
    fri_close, mon_close = us_idx[0], us_idx[1]
    sat_bar = fri_close + 12
    df.loc[sat_bar, "M_high"] = 135.0
    df.loc[mon_close:, "S_close_obs"] = np.where(df.loc[mon_close:, "is_us_close"], 90.0, np.nan)
    df.loc[mon_close:, "S_mtm"] = 90.0

    cfg = EquityCarryConfig(leverage=4.0, always_on=True, spot_fee=0.0, perp_fee=0.0, spot_unwind_mode="next_us_close")
    s, out = simulate_equity_carry(df, cfg)
    assert s["Liquidations"] == 1
    assert bool(out.loc[sat_bar, "liquidated"])
    assert out.loc[sat_bar + 5, "deployed"] > 0.5
    assert bool(out.loc[sat_bar + 5, "pending_unwind"])
    assert out.loc[mon_close, "deployed"] == 0.0


def test_equity_vol_cap_strictly_causal_and_pandas_us_safe():
    """VolCap schedule is strictly causal and simulator handles pandas datetime64[us, UTC] identically to ns."""
    rng = np.random.default_rng(11)
    df = _make_equity_hourly_df(n=240, price=100.0, fr_8h=0.0002, rwa_ann=0.035)
    p1 = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.004, size=240)))
    p2 = p1.copy()
    p2[150:] *= np.exp(np.cumsum(rng.normal(0.0, 0.03, size=90)))
    df1, df2 = df.copy(), df.copy()
    df1["F_close"] = p1
    df2["F_close"] = p2
    s1 = compute_equity_vol_cap_schedule(df1, k_sigma=5.0, mmr=0.01, vol_window_hours=120, min_periods=24)
    s2 = compute_equity_vol_cap_schedule(df2, k_sigma=5.0, mmr=0.01, vol_window_hours=120, min_periods=24)
    assert np.allclose(s1[:150], s2[:150], atol=1e-12)
    assert float(s2[190:].mean()) < float(s1[190:].mean())

    df_us = df.copy()
    df_us["time"] = df_us["time"].astype("datetime64[us, UTC]")
    cfg = EquityCarryConfig(leverage=3.0, always_on=True, exchange_buffer_target=0.02)
    sum_ns, _ = simulate_equity_carry(df, cfg)
    sum_us, _ = simulate_equity_carry(df_us, cfg)
    assert math.isclose(sum_ns["FinalNAV"], sum_us["FinalNAV"], rel_tol=1e-12)


def test_load_equity_carry_panel_sums_ex_date_funding_and_rate_type_regular():
    """Verify real SPY/NVDA cached data sums Special+Regular funding, computes exact fr_usd_per_unit, and normalizes ns."""
    if not (EQUITY_CARRY_DIR / "SPYUSDT_funding_full.csv").exists():
        return
    df_spy = load_equity_carry_panel("SPY")
    assert str(df_spy["time"].dtype) == "datetime64[ns, UTC]"
    row = df_spy.loc[df_spy["time"] == pd.Timestamp("2026-06-18 00:00:00+00:00")]
    assert len(row) == 1
    assert int(row["n_fund_events"].iloc[0]) == 2
    assert math.isclose(float(row["fr"].iloc[0]), 0.000023 - 0.002391, abs_tol=1e-6)
    assert math.isclose(float(row["fr_regular"].iloc[0]), 0.000023, abs_tol=1e-6)
    row_pre = df_spy.loc[df_spy["time"] == pd.Timestamp("2026-04-13 00:00:00+00:00")]
    assert math.isclose(float(row_pre["fr_regular"].iloc[0]), float(row_pre["fr"].iloc[0]), abs_tol=1e-12)


def test_shared_pool_drift_fees_t_plus_1_transit_and_actual_ex_cash():
    """P0 #4/#6: verify drift-aware rebalancing fees, T+1 equity transit, and actual sleeve-weighted ex_cash."""
    dates = pd.date_range("2026-05-18", periods=5, freq="B", tz="UTC")
    # 1 crypto inactive + 2 equities: SPY gains +10% on d1 (creating weight drift!), QQQ active throughout
    c_snaps = {
        "BTCUSDT": {
            "nav": pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=dates),
            "ret": pd.Series([0.0, 0.0, 0.0, 0.0, 0.0], index=dates),
            "active": pd.Series([0.0, 0.0, 0.0, 0.0, 0.0], index=dates),
            "held": pd.Series([0.0, 0.0, 0.0, 0.0, 0.0], index=dates),
            "ex_frac": pd.Series([0.02] * 5, index=dates),
            "dep_frac": pd.Series([0.0] * 5, index=dates),
        }
    }
    e_nav_spy = pd.Series([1.0, 1.10, 1.10, 1.10, 1.10], index=dates)
    e_nav_qqq = pd.Series([1.0, 1.00, 1.00, 1.00, 1.00], index=dates)
    e_snaps = {
        "SPY": {
            "nav": e_nav_spy,
            "ret": e_nav_spy.pct_change().fillna(0.0),
            "active": pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=dates),
            "held": pd.Series([1.0, 1.0, 0.0, 0.0, 0.0], index=dates),
            "ex_frac": pd.Series([0.015] * 5, index=dates),  # Depleted buffer (1.5% != 2.0%)!
            "dep_frac": pd.Series([0.80, 0.80, 0.0, 0.0, 0.0], index=dates),
        },
        "QQQ": {
            "nav": e_nav_qqq,
            "ret": e_nav_qqq.pct_change().fillna(0.0),
            "active": pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=dates),
            "held": pd.Series([1.0, 1.0, 1.0, 1.0, 1.0], index=dates),
            "ex_frac": pd.Series([0.018] * 5, index=dates),
            "dep_frac": pd.Series([0.80] * 5, index=dates),
        },
    }
    idle_r = pd.Series([0.0, 0.0001, 0.0001, 0.0001, 0.0001], index=dates)

    res, diag = build_shared_pool_comparison(
        dates, c_snaps, e_snaps, idle_r, shared_buf=0.02, max_single_w=0.60, t_plus_1_transit=True
    )
    # 1. Actual sleeve-weighted ex_cash reflects depleted 1.5%/1.8% buffers (strictly < 2.0%!)
    assert diag["Actual_AvgExCash_pct"] < 2.0
    # 2. Drift rebalance fee charged on d2 (index 1) even though target weights stayed 50/50!
    #    After d1 (+10% SPY, 0% QQQ), w_drift ≈ (0.5238, 0.4762) -> rebalancing back to 50/50 incurs fee > 0!
    assert res["Dynamic_Shared_Pool"][0][1] < 0.0
    # 3. When SPY exits at d2 close (governing d3, index 2), 0.80*0.50 = 40% enters T+1 transit (> 0)!
    assert diag["AvgUnsettledTransit_pct"] > 5.0
    # 4. Exact buy-and-hold Separate Silos NAV matches 0.5*nav_c + 0.5*nav_e
    sep_end = float(np.prod(1.0 + res["Separate_Silos_50_50"][0]))
    exp_sep = 0.5 * 1.0 + 0.5 * (0.5 * e_nav_spy.iloc[-1] + 0.5 * e_nav_qqq.iloc[-1])
    assert math.isclose(sep_end, exp_sep, rel_tol=1e-12)
    # 5. Zero implicit borrowing: deployed + idle_tt + ex_cash + transit <= 100% + tiny rounding
    tot_alloc_pct = (
        diag["Actual_AvgDeployed_pct"]
        + diag["Actual_AvgIdleTT_pct"]
        + diag["Actual_AvgExCash_pct"]
        + diag["AvgUnsettledTransit_pct"]
    )
    assert tot_alloc_pct <= 100.05


def test_equity_paired_close_quantity_known_at_hour_open_and_rejected_if_unfunded():
    df = _make_equity_hourly_df(rwa_ann=0.0)
    i = df.index[df.is_us_close][0]
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, exchange_buffer_target=0.02,
                            spot_fee=0.0, perp_fee=0.0)
    _, base = simulate_equity_carry(df, cfg)
    shock = df.copy()
    shock.loc[i, ["S_close_obs", "S_mtm"]] = 150.0
    _, unexpected = simulate_equity_carry(shock, cfg)
    assert np.isclose(unexpected.loc[i, "planned_qty"], base.loc[i, "planned_qty"])
    assert base.loc[i, "perp_qty"] == base.loc[i, "planned_qty"]
    assert unexpected.loc[i, "order_rejected"]
    assert unexpected.loc[i, "perp_qty"] == unexpected.loc[i, "spot_value"] == 0
    assert np.isclose(unexpected.loc[i, "idle_tt"] + unexpected.loc[i, "ex_cash"], 1.0)


def test_equity_reduction_respects_t_plus_1_and_actual_fill_leverage():
    df = _make_equity_hourly_df(fr_8h=0.0, rwa_ann=0.0)
    day1, day2 = df.index[df.is_us_close][:2]
    df.loc[day2:, ["F_open", "F_close", "M_open", "M_high", "M_close"]] = 120.0
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, exchange_buffer_target=0.02,
                            spot_fee=0.0, perp_fee=0.0)
    _, out = simulate_equity_carry(df, cfg)
    assert 0 < out.loc[day2, "perp_qty"] < out.loc[day1, "perp_qty"] / 2
    assert out.loc[day2, "unsettled_cash"] > 0.5
    assert np.isclose(out.loc[day2, "fill_effective_leverage"], 4.0)
    assert np.all(out[["ex_cash", "idle_tt", "margin_bal"]].to_numpy() >= -1e-12)
    assert np.isclose(out.loc[day2, "nav"], 1 - out.loc[day1, "perp_qty"] * 20)


def test_equity_overlay_scales_both_legs_quantity():
    df = _make_equity_hourly_df(fr_8h=0.0, rwa_ann=0.0)
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, spot_fee=0.0, perp_fee=0.0)
    _, full = simulate_equity_carry(df, cfg)
    _, half = simulate_equity_carry(df, cfg, exposure_scale=np.full(len(df), 0.5))
    t = df.index[df.is_us_close][0]
    for col in ["perp_qty", "spot_value", "margin_bal"]:
        assert np.isclose(half.loc[t, col], full.loc[t, col] / 2)
    assert np.isclose(half.loc[t, "fill_effective_leverage"], 4.0)


def test_us_spot_settlement_calendar_and_truncated_weekend():
    from finda_perp.strategies.equity_carry_sim import next_equity_settlement_time
    for trade, settle in [("2026-07-02", "2026-07-06"), ("2026-10-09", "2026-10-13"),
                          ("2026-11-10", "2026-11-12")]:
        sold = pd.Timestamp(trade + " 16:00", tz="America/New_York")
        assert next_equity_settlement_time(sold) == pd.Timestamp(settle + " 15:00", tz="America/New_York")
    # Enter Thursday, exit Friday. Ending the supplied data during Sunday's
    # Fedwire opening must not turn a Monday receivable into settled cash.
    df = _make_equity_hourly_df(n=112, fr_8h=0, rwa_ann=0, start="2026-05-14").drop(columns="fr_regular")
    thu, fri = df.index[df.is_us_close][:2]
    df.loc[:thu, "ann_fr_7d_lag"] = 0.1
    df.loc[fri:, "ann_fr_7d_lag"] = -0.1
    cfg = EquityCarryConfig(leverage=4.0, spot_fee=0, perp_fee=0)
    _, full = simulate_equity_carry(df, cfg)
    cut = pd.Timestamp("2026-05-18 02:00", tz="UTC")
    _, short = simulate_equity_carry(df, cfg, end_ts=cut)
    assert np.isclose(full.loc[full.time == cut, "unsettled_cash"].iloc[0], short.unsettled_cash.iloc[-1])
    assert short.unsettled_cash.iloc[-1] > 0.7


def test_subsecond_funding_is_applied_sequentially_at_each_event_mark():
    df = _make_equity_hourly_df(fr_8h=0, rwa_ann=0)
    i = df.index[df.is_us_close][0] + 5
    df["funding_events"] = [()] * len(df)
    # The first post-open debit liquidates the short. A subsequent credit in
    # this same hour cannot revive the position, even though the net rate is 0.
    df.at[i, "funding_events"] = ((1, -0.25, 100.0), (1001, 0.25, 100.0))
    df.at[i, "has_funding"] = True
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, spot_fee=0, perp_fee=0)
    summary, curve = simulate_equity_carry(df, cfg)
    assert summary["Liquidations"] == 1
    assert bool(curve.loc[i, "liquidated"])
    assert curve.loc[i, "liquidation_cause"] == "funding"
    assert curve.loc[i, "liquidation_trigger_mark"] == 100.0
    assert np.isclose(curve.loc[i, "cum_funding_pnl"] - curve.loc[i - 1, "cum_funding_pnl"],
                      -25.0 * curve.loc[i - 1, "perp_qty"])
    assert summary["PnL_Funding_pct"] < 0


def test_equity_cumulative_fees_include_terminal_closeout():
    df = _make_equity_hourly_df(n=72, price=100, rwa_ann=0)
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, spot_fee=0.001, perp_fee=0.002)
    summary, curve = simulate_equity_carry(df, cfg)
    last = curve.iloc[-1]
    assert last.active and not last.is_us_close
    expected = 100 * last.perp_qty * (cfg.spot_fee + cfg.perp_fee)
    assert np.isclose(last.cum_fees - curve.cum_fees.iloc[-2], expected)
    assert summary["PnL_Fees_pct"] == round(100 * last.cum_fees, 2)
