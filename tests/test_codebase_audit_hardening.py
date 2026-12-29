"""Comprehensive regression tests for all codebase audit hardening fixes."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from finda_perp.collateral.buffer import max_safe_leverage_long, max_safe_leverage_short
from finda_perp.collateral.calendar import build_fedwire_open_dates, next_redemption_settlement_et
from finda_perp.collateral.ledger import simulate_unified_cash_ledger
from finda_perp.collateral.token_reports import hourly_returns
from finda_perp.data_sources.binance_tradfi import build_tradfi_daily_panels
from finda_perp.evaluation import expected_shortfall_returns, shortfall_mcnemar_fisher
from finda_perp.experiments.common_capital_capacity_audit import _window_orders
from finda_perp.experiments.common_capital_carry import _fixed_order_cells
from finda_perp.experiments.common_capital_execution_audit import _traded_notional
from finda_perp.experiments.common_capital_exit_hysteresis import _funding_and_entry_diagnostics
from finda_perp.experiments.equity_crowding_backtest import evaluate_portfolio_series
from finda_perp.experiments.oi_dislocation import _evaluate_event_pair
from finda_perp.experiments.optimal_buffer_protocol import usyc_uniform_accrual_hourly
from finda_perp.experiments.regime_switching_protocol import (
    FROZEN_REGIME_SPEC,
    MetaState,
    evaluate_daily_regime_states,
)
from finda_perp.strategies.ar1_switching import fit_expanding_ar1_monthly
from finda_perp.strategies.common_capital import simulate_common_capital
from finda_perp.strategies.crowding import compute_crowding_signal

ET = ZoneInfo("America/New_York")


def _base_panel(idx: pd.DatetimeIndex, *, is_eq: bool = False) -> pd.DataFrame:
    n = len(idx)
    return pd.DataFrame(
        {
            "spot": np.full(n, 100.0),
            "perp": np.full(n, 100.0),
            "mark": np.full(n, 100.0),
            "spot_value": np.full(n, 100.0),
            "perp_value": np.full(n, 100.0),
            "mark_open": np.full(n, 100.0),
            "mark_high": np.full(n, 100.0),
            "decision_spot": np.full(n, 100.0),
            "decision_perp": np.full(n, 100.0),
            "decision_mark": np.full(n, 100.0),
            "funding_cash_per_short_unit": np.zeros(n),
            "dividend_per_unit": np.zeros(n),
            "enter": np.zeros(n, dtype=bool),
            "exit": np.zeros(n, dtype=bool),
            "trade": np.ones(n, dtype=bool),
            "rebalance": np.zeros(n, dtype=bool),
            "leverage": np.full(n, 4.0),
            "spot_fee": np.zeros(n),
            "perp_fee": np.zeros(n),
            "mmr": np.full(n, 0.01 if is_eq else 0.005),
            "rf_h": np.zeros(n),
            "is_us_close": np.full(n, is_eq, dtype=bool),
        },
        index=idx,
    )


def test_exit_hysteresis_funding_reconciles_with_intrabar_liquidation_and_offset_funding():
    """Issue #5 root-cause regression: intrabar MSTR liquidation at bar_end - 1ms must NOT break funding replay."""
    idx = pd.date_range("2026-08-21 00:00:00+00:00", periods=12, freq="h")
    eq = _base_panel(idx, is_eq=True)
    # Enter at bar 1 close (02:00Z), earn funding at bar 4 (+5ms), suffer intrabar liquidation at bar 6 (06:59:59.999Z),
    # then have a large funding event at bar 8 (+5ms) which MUST NOT accrue to the already-liquidated short!
    eq.loc[idx[1], "enter"] = True
    eq.loc[idx[6], "mark_high"] = 140.0  # triggers intrabar liquidation at end - 1ms
    ev = [() for _ in range(len(idx))]
    ev[4] = ((5, -0.005, 100.0),)
    ev[8] = ((5, 0.02, 100.0),)
    eq["funding_events"] = ev
    eq.loc[idx[4], "funding_cash_per_short_unit"] = -0.5
    eq.loc[idx[8], "funding_cash_per_short_unit"] = 2.0

    wire = pd.Series(True, index=idx)
    bk, ords = simulate_common_capital({"MSTR": eq}, {"MSTR"}, pd.Series(0.0, index=idx), wire, buffer=0.02, cap=0.5)
    assert "liquidation" in set(ords["kind"])
    liq_row = ords.loc[ords["kind"] == "liquidation"].iloc[0]
    assert liq_row["phase"] == "intrabar_liq"
    assert liq_row["bar_open_ts"] == idx[6]

    close_index = pd.DatetimeIndex([idx[0], idx[-1] + pd.Timedelta(hours=1)])
    diag = _funding_and_entry_diagnostics(
        bk, ords, {"MSTR": eq}, {"MSTR"}, close_index, idx[0], idx[-1] + pd.Timedelta(hours=1), 1.0, prospective_mode=True
    )
    assert diag["gross_neg_funding_paid_bp"] > 0.0
    assert diag["net_funding_bp"] == pytest.approx(-diag["gross_neg_funding_paid_bp"], abs=1e-6)


def test_window_orders_and_traded_notional_handle_intrabar_open_liq_terminal_unwind_and_custom_equity():
    """Verify exact bar_open_ts attribution for intrabar liq, equity open-gap liq, terminal crypto unwind, and SOXL."""
    idx = pd.date_range("2026-08-21 00:00:00+00:00", periods=6, freq="h")
    soxl = _base_panel(idx, is_eq=True)
    btc = _base_panel(idx, is_eq=False)
    soxl.loc[idx[0], "enter"] = True
    soxl.loc[idx[2], ["mark_open", "mark_high"]] = 150.0  # equity open-gap liquidation at bar 2 open!
    btc.loc[idx[1], "enter"] = True
    btc.loc[idx[4], "mark_high"] = 150.0  # crypto intrabar liquidation at bar 4 end-1ms -> terminal unwind at bar 5 end!
    btc.loc[idx[5], "trade"] = False  # force unwind only at terminal bar 5 close

    wire = pd.Series(True, index=idx)
    _, ords = simulate_common_capital(
        {"SOXL": soxl, "BTCUSDT": btc}, {"SOXL"}, pd.Series(0.0, index=idx), wire, buffer=0.02, cap=0.4
    )
    start, end = idx[0], idx[-1] + pd.Timedelta(hours=1)
    win = _window_orders(ords, start, end, equity_symbols={"SOXL"})

    # SOXL must be tagged equity, and its open-gap liquidation at idx[2] must map to bar_open_ts == idx[2] (NOT idx[1]!)
    soxl_liq = win[(win["symbol"] == "SOXL") & (win["kind"] == "liquidation")].iloc[0]
    assert bool(soxl_liq["is_equity"]) is True
    assert soxl_liq["bar_open_ts"] == idx[2]

    # BTC intrabar liquidation at idx[4] + 59m59.999s must map to bar_open_ts == idx[4]
    btc_liq = win[(win["symbol"] == "BTCUSDT") & (win["kind"] == "liquidation")].iloc[0]
    assert bool(btc_liq["is_equity"]) is False
    assert btc_liq["bar_open_ts"] == idx[4]

    # BTC terminal unwind at bar 5 end (`end`) must be INCLUDED with bar_open_ts == idx[5]
    btc_unw = win[(win["symbol"] == "BTCUSDT") & (win["kind"] == "unwind")]
    assert len(btc_unw) == 1
    assert btc_unw.iloc[0]["bar_open_ts"] == idx[5]

    # `_traded_notional` must accept the exact same order set without raising on boundary liquidations
    assert _traded_notional(ords, start, end) > 0.0


def test_common_capital_input_guards_prevent_lookahead_and_nan_flags():
    idx = pd.date_range("2026-06-08 18:00", periods=5, freq="h", tz="UTC")
    wire = pd.Series(True, index=idx)
    zero = pd.Series(0.0, index=idx)

    # 1) Omitted mark_open must use causal prior mark (100), NOT same-bar close mark (150)!
    p = _base_panel(idx).drop(columns=["mark_open", "mark_high"])
    p.loc[idx[1], "enter"] = True
    p.loc[idx[3], "mark"] = 150.0  # jumps at bar 3 close -> should liquidate intrabar (end-1ms), NOT at bar 3 open!
    p.loc[idx[3], "funding_cash_per_short_unit"] = 1.0  # must STILL be received at bar 3 open!
    bk, ords = simulate_common_capital({"BTC": p}, set(), zero, wire, buffer=0.02, cap=0.5)
    assert bk.loc[idx[3], "funding"] > 0.0
    liq = ords.loc[ords["kind"] == "liquidation"].iloc[0]
    assert liq["phase"] == "intrabar_liq"

    # 2) Partial decision_spot must still lag decision_perp and decision_mark independently
    eq = _base_panel(idx, is_eq=True).drop(columns=["decision_perp", "decision_mark"])
    eq.loc[idx[1], "enter"] = True
    eq_mut = eq.copy()
    eq_mut.loc[idx[1], ["perp", "perp_value", "mark", "spot", "spot_value"]] = 90.0
    _, ord_a = simulate_common_capital({"EQ": eq}, {"EQ"}, zero, wire, buffer=0.02, cap=0.2)
    _, ord_b = simulate_common_capital({"EQ": eq_mut}, {"EQ"}, zero, wire, buffer=0.02, cap=0.2)
    assert ord_a.loc[ord_a["kind"] == "enter", "qty"].iloc[0] == pytest.approx(
        ord_b.loc[ord_b["kind"] == "enter", "qty"].iloc[0], rel=1e-12
    )

    # 3) NaN boolean flag must raise ValueError (never silently cast to True)
    bad_flag = _base_panel(idx)
    bad_flag["enter"] = bad_flag["enter"].astype(object)
    bad_flag.loc[idx[2], "enter"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        simulate_common_capital({"BTC": bad_flag}, set(), zero, wire)

    # 4) Nonzero lump funding disagreeing with empty funding_events must raise ValueError
    bad_ev = _base_panel(idx)
    bad_ev["funding_events"] = [() for _ in range(len(idx))]
    bad_ev.loc[idx[2], "funding_cash_per_short_unit"] = 0.5
    with pytest.raises(ValueError, match="disagrees"):
        simulate_common_capital({"BTC": bad_ev}, set(), zero, wire)

    # 5) _fixed_order_cells must reject books with nonzero margin_yield
    bk_my, _ = simulate_common_capital(
        {"BTC": _base_panel(idx).assign(enter=[False, True, False, False, False])},
        set(),
        pd.Series(0.001, index=idx),
        wire,
        buffer=0.0,
        cap=1.0,
        margin_yield_on=True,
    )
    assert (bk_my["margin_yield"] > 0.0).any()
    bk_my["idle_yield"] = 0.0  # force zero idle_yield while margin_yield > 0
    with pytest.raises(ValueError, match="zero-yield"):
        _fixed_order_cells(bk_my, pd.Series(0.001, index=idx), [], "test")


def test_ar1_monthly_excludes_2h_funding_preceding_8h_gap():
    """Exact 2022-11-18 SOL regression: 06:00 -> 08:00 (2h) -> 16:00 (8h) must NOT enter AR(1) pairs."""
    ts_list = list(pd.date_range("2024-01-01 00:00Z", periods=1400, freq="8h"))
    # Insert an extra 2-hour settlement at index 500 - 2h so ts[500] represents a 2-hour funding rate!
    t_target = ts_list[500]
    ts_list.insert(500, t_target - pd.Timedelta(hours=2))
    ts = pd.DatetimeIndex(ts_list)
    rates = np.full(len(ts), 0.0001)
    # Give the 2h funding point a huge spike that would violently distort phi if mistakenly included
    rates[501] = 0.50  # at t_target (2h after t_target - 2h, 8h before t_target + 8h)
    rates[502] = 0.0001
    # Add small noise elsewhere so variance > 0
    rng = np.random.default_rng(1)
    for i in range(len(rates)):
        if i != 501:
            rates[i] = 0.0001 + 0.7 * (rates[i - 1] - 0.0001 if i > 0 and i - 1 != 501 else 0.0) + rng.normal(0, 1e-4)
    dec = pd.DatetimeIndex([pd.Timestamp("2025-05-01 00:00Z")])
    fit = fit_expanding_ar1_monthly(ts, rates, dec, min_days=365, min_pairs=500)
    assert np.isfinite(fit["phi"].iloc[0])
    # If the 0.50 spike had entered pair_x, phi would collapse near 0; excluding it keeps phi near 0.7!
    assert 0.5 < float(fit["phi"].iloc[0]) < 0.9


def test_usyc_uniform_accrual_preserves_exact_full_window_cumulative_nav():
    """Boundary preservation: first report overlapping clock start must preserve exact cumulative NAV."""
    clock = pd.date_range("2025-07-25 00:00:00+00:00", "2025-07-29 23:00:00+00:00", freq="h")
    rep = pd.DataFrame(
        {
            "published": pd.to_datetime(
                [
                    "2025-07-24 10:00:00+00:00",
                    "2025-07-25 10:00:00+00:00",  # spans pre-clock + in-clock hours
                    "2025-07-28 10:00:00+00:00",
                    "2025-07-29 10:00:00+00:00",
                ],
                utc=True,
            ),
            "return_rate": [0.0, 0.0002, 0.0006, 0.0002],
        }
    )
    uni = usyc_uniform_accrual_hourly(rep, clock)
    ora = hourly_returns(rep, clock)
    cum_uni = float((1.0 + uni).prod() - 1.0)
    cum_ora = float((1.0 + ora).prod() - 1.0)
    assert cum_uni == pytest.approx(cum_ora, abs=1e-12)
    # Single in-clock first report with nonzero return must ALSO preserve exact cumulative return
    rep_one = pd.DataFrame(
        {"published": pd.to_datetime(["2025-07-26 10:00:00+00:00"], utc=True), "return_rate": [0.01]}
    )
    assert float((1.0 + usyc_uniform_accrual_hourly(rep_one, clock)).prod() - 1.0) == pytest.approx(0.01, abs=1e-12)


def test_regime_switching_protocol_enforces_prospective_start_and_utc_midnight():
    # Pre-start warmup rows (30 days before FORWARD_START_UTC) have high funding,
    # yet MUST NOT trigger transitions or accrue custody/switching costs before forward_start_utc!
    fwd = "2026-12-24T00:00:00+00:00"
    idx = pd.date_range("2026-11-01", "2027-01-15", freq="D", tz="UTC")
    f = pd.Series(0.15, index=idx)  # always far above hurdle
    y = pd.Series(0.04, index=idx)
    fw = pd.Series(idx.weekday < 5, index=idx)
    res = evaluate_daily_regime_states(f, y, fw, spec=FROZEN_REGIME_SPEC, forward_start_utc=fwd)

    pre = res.loc[~res["in_prospective_window"]]
    assert len(pre) > 30
    assert (pre["state"] == MetaState.PASSIVE_USYC.value).all()
    assert (pre["oes_custody_active"] == False).all()  # noqa: E712
    assert (pre["oes_custody_fee_bp_day"] == 0.0).all()
    assert (pre["switch_cost_bp_day"] == 0.0).all()
    # Immediately on forward start day, rolling 30d mean IS already warmed up, so confirmation begins cleanly
    assert np.isfinite(res.loc[pd.Timestamp(fwd), "prior_30d_spread_apr"])
    assert (res.loc[res["in_prospective_window"], "state"] == MetaState.WAITING_OES.value).any()

    # Non-midnight daily timestamps must raise ValueError
    bad_idx = pd.date_range("2026-12-24 06:00:00", periods=10, freq="D", tz="UTC")
    with pytest.raises(ValueError, match="UTC midnight"):
        evaluate_daily_regime_states(
            pd.Series(0.1, index=bad_idx), pd.Series(0.04, index=bad_idx), pd.Series(True, index=bad_idx)
        )


def test_oi_event_pair_sizes_qty_from_prior_close_not_execution_bar_vwap():
    idx = pd.date_range("2025-08-01 00:00Z", periods=15, freq="h")
    leg_l = pd.DataFrame({"close": 100.0, "vwap": 105.0, "quote_volume": 1e7}, index=idx)
    leg_s = pd.DataFrame({"close": 100.0, "vwap": 105.0, "quote_volume": 1e7}, index=idx)
    leg_l.loc[idx[9], "vwap"] = 107.0
    fund = pd.DataFrame(columns=["ts", "fundingRate", "funding_mark_price"])
    ev = _evaluate_event_pair(leg_l, leg_s, -1, fund, entry_ts=idx[1], horizon_h=8, ticket_usd=100_000.0, vol_1h=0.005)
    assert ev is not None
    # qty MUST be 100,000 / 100.0 = 1,000 (from idx[0] close), NOT 100,000 / 105.0!
    assert ev["price_pnl_usd"] == pytest.approx(1_000.0 * (107.0 - 105.0), rel=1e-12)
    # Participation must use actual executed notional (qty * vwap = 1,000 * 107 = 107,000), NOT fixed ticket_usd!
    assert ev["max_part"] == pytest.approx(107_000.0 / 1e7, rel=1e-12)
    # Missing prior-bar close when `close` column exists must return None (never fall back to execution bar VWAP)
    assert _evaluate_event_pair(
        leg_l.drop(idx[0]), leg_s, -1, fund, entry_ts=idx[1], horizon_h=8, ticket_usd=100_000.0, vol_1h=0.005
    ) is None


def test_utility_and_legacy_hardening_guards():
    # 1) Exact fixed-tail-mass ES handles fractional tail (n=66 -> 1.65 obs) and 0%-tie arrays
    r66 = np.zeros(66)
    r66[0] = -0.10
    r66[1] = -0.02
    # 0.025 * 66 = 1.65 -> (1.0 * (-0.10) + 0.65 * (-0.02)) / 1.65
    assert expected_shortfall_returns(r66, alpha=0.975) == pytest.approx((-0.10 - 0.65 * 0.02) / 1.65, abs=1e-12)
    r100 = np.zeros(100)
    r100[:2] = -0.01
    # Exact 5% tail of 100 obs = 5 obs -> (-0.01 * 2 + 0 * 3) / 5 = -0.004
    assert expected_shortfall_returns(r100, alpha=0.95) == pytest.approx(-0.004, abs=1e-12)

    # 2) Calendar T+0 post-settlement guard & negative bdays rejection
    fed = build_fedwire_open_dates("2026-05-01", "2026-05-31")
    req = dt.datetime(2026, 5, 11, 16, 30, tzinfo=ET)
    settle = next_redemption_settlement_et(req, fed, cutoff_hour_et=18, settle_bdays=0, settle_hour_et=16)
    assert settle >= req
    with pytest.raises(ValueError, match="non-negative"):
        next_redemption_settlement_et(req, fed, settle_bdays=-1)

    # 3) Buffer NaN rejection (never return inf)
    with pytest.raises(ValueError, match="finite"):
        max_safe_leverage_short(float("nan"), 0.005)
    with pytest.raises(ValueError, match="finite"):
        max_safe_leverage_long(0.05, float("nan"))

    # 4) McNemar NaN rejection
    with pytest.raises(ValueError, match="NaN"):
        shortfall_mcnemar_fisher(np.array([np.nan, 0.0]), np.array([0.0, 0.0]))

    # 5) Token reports NaT rejection
    clock = pd.date_range("2025-07-25 00:00Z", periods=24, freq="h")
    with pytest.raises(ValueError, match="NaT"):
        hourly_returns(pd.DataFrame({"published": [pd.NaT], "return_rate": [0.001]}), clock)

    # 6) Crowding quantile > 0.5 rejection
    dates = pd.date_range("2026-06-01", periods=5, freq="B")
    df_c = pd.DataFrame(np.ones((5, 5)), index=dates, columns=list("ABCDE"))
    with pytest.raises(ValueError, match="0.5"):
        compute_crowding_signal(df_c, df_c, min_cross_section_n=4, quantile=0.6)

    # 7) Ledger conservation: 100% risky entry with 100bp cost must NOT exceed 100% weight
    d5 = pd.date_range("2026-05-11", periods=5, freq="D")
    w = pd.DataFrame({"A": [1.0] * 5}, index=d5)
    reb = pd.Series([True, False, False, False, False], index=d5)
    ret = pd.DataFrame({"A": [0.0] * 5}, index=d5)
    rf = pd.Series(0.0, index=d5)
    shock = pd.Series(False, index=d5)
    sim = simulate_unified_cash_ledger(w, reb, ret, rf, rf, fed, shock, shock, "USDC_0pct", tc_bps=100.0)
    assert (sim["w_idle"] >= -1e-12).all()
    assert float(sim["total_ret"].iloc[0]) < 0.0
    # Day 1 return with zero asset return must be 0, not amplified by >100% leverage
    assert float(sim["total_ret"].iloc[1]) == pytest.approx(0.0, abs=1e-12)

    # 8) Equity crowding backtest keeps interior flat-day exit/re-entry turnover & drifts only by price return
    d6 = pd.date_range("2026-06-01", periods=6, freq="B")
    w_ec = pd.DataFrame({"A": [0.5, 0.0, 0.5, 0.5, 0.5, 0.5], "B": [-0.5, 0.0, -0.5, -0.5, -0.5, -0.5]}, index=d6)
    pr_ec = pd.DataFrame(0.0, index=d6, columns=["A", "B"])
    fr_ec = pd.DataFrame({"A": [-0.01, 0.0, 0.0, 0.0, 0.0, 0.0], "B": [-0.01, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=d6)
    zeros_df = pd.DataFrame(0.0, index=d6, columns=["A", "B"])
    _, ev_df = evaluate_portfolio_series(
        w_ec, pr_ec, fr_ec, zeros_df, zeros_df, pd.Series(0.0, index=d6), pd.Series(0.0, index=d6), fee_bps_oneway=5.0
    )
    # Day 1 (flat) MUST be present with exact post-fee drifted exit turnover 1 / (1 - 0.0005),
    # and Day 2 re-entry turnover == 1.0!
    assert len(ev_df) == 6
    assert float(ev_df.loc[d6[1], "turnover"]) == pytest.approx(1.0 / (1.0 - 0.0005), abs=1e-9)
    assert float(ev_df.loc[d6[2], "turnover"]) == pytest.approx(1.0, abs=1e-9)
    # With 0bp fee and offsetting funding (-1% on +0.5 long and -1% on -0.5 short -> 0 net funding, 0 price move),
    # Day 1 holding same weights must have EXACT 0.0 turnover (previously 0.01 phantom turnover from funding drift!)
    w_hold = pd.DataFrame({"A": [0.5] * 6, "B": [-0.5] * 6}, index=d6)
    _, ev_0 = evaluate_portfolio_series(
        w_hold, pr_ec, fr_ec, zeros_df, zeros_df, pd.Series(0.0, index=d6), pd.Series(0.0, index=d6), fee_bps_oneway=0.0
    )
    assert float(ev_0.loc[d6[1], "turnover"]) == pytest.approx(0.0, abs=1e-12)

    # Mixed second/millisecond ISO8601 strings in order CSV must parse cleanly in `_window_orders`
    mixed_ords = pd.DataFrame(
        {
            "fill_ts": ["2026-08-21 01:00:00+00:00", "2026-08-21 02:59:59.999000+00:00"],
            "bar_open_ts": ["2026-08-21 01:00:00+00:00", "2026-08-21 02:00:00+00:00"],
            "symbol": ["BTCUSDT", "BTCUSDT"],
            "kind": ["enter", "liquidation"],
            "qty": [1.0, 1.0],
            "spot_price": [100.0, np.nan],
            "perp_price": [100.0, 150.0],
            "short_before": [0.0, 1.0],
            "short_target": [1.0, 0.0],
            "is_equity": [False, False],
        }
    )
    w_mix = _window_orders(mixed_ords, pd.Timestamp("2026-08-21 00:00:00Z"), pd.Timestamp("2026-08-21 05:00:00Z"))
    assert len(w_mix) == 2

    # 9) TradFi fill_delay_hours <= 0 rejected
    with pytest.raises(ValueError, match="strictly positive"):
        build_tradfi_daily_panels(fill_delay_hours=0)
