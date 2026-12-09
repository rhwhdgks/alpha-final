"""Unit tests for orderbook walk-the-book slippage and AUM capacity audit."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.common_capital_capacity_audit import (
    _attach_bars,
    _load_l2_snapshot,
    _solve_target_aum,
    _window_orders,
    sqrt_impact_bp,
    walk_orderbook_slippage_bp,
)


def test_walk_orderbook_sell_and_buy_exact_vwap_slippage():
    mid = 100.0
    bids = [[99.9, 10.0], [99.8, 20.0]]
    asks = [[100.1, 10.0], [100.2, 20.0]]

    s_bp, exh = walk_orderbook_slippage_bp(bids, mid, 1000.0, "sell")
    assert not exh
    assert s_bp == pytest.approx(10.0, abs=1e-10)

    s_bp2, exh2 = walk_orderbook_slippage_bp(bids, mid, 2000.0, "sell")
    assert not exh2
    assert s_bp2 == pytest.approx(15.0, abs=1e-10)

    b_bp, exhb = walk_orderbook_slippage_bp(asks, mid, 2000.0, "buy")
    assert not exhb
    assert b_bp == pytest.approx(15.0, abs=1e-10)

    s_bp3, exh3 = walk_orderbook_slippage_bp(bids, mid, 4000.0, "sell")
    assert exh3
    assert s_bp3 > 15.0


def test_sqrt_impact_scales_monotonically_with_notional():
    c1 = sqrt_impact_bp(1e5, 1e7, 0.005, half_spread_bp=0.5, y_coeff=0.7)
    c4 = sqrt_impact_bp(4e5, 1e7, 0.005, half_spread_bp=0.5, y_coeff=0.7)
    assert (c4 - 0.5) == pytest.approx(2.0 * (c1 - 0.5), rel=1e-12)
    assert np.isfinite(c1) and c1 > 0.5


def test_missing_bar_and_crossed_book_raise_errors(tmp_path):
    t0 = pd.Timestamp("2026-06-08 19:00:00+00:00")
    t1 = pd.Timestamp("2026-06-08 20:00:00+00:00")
    df = pd.DataFrame([{"perp_sym": "COINUSDT", "bar_open_ts": t1}])
    bar_stats = {"COINUSDT": pd.DataFrame({"qvol": [1e6], "vol_1h": [0.005]}, index=[t0])}
    with pytest.raises(KeyError, match="Missing exact realized bar"):
        _attach_bars(df, bar_stats)

    bad_snap = tmp_path / "crossed.json"
    bad_snap.write_text(
        json.dumps(
            {
                "captured_utc": "2026-12-08T08:33:54Z",
                "symbols": {"COINUSDT": {"bids": [[101.0, 5.0]], "asks": [[100.0, 5.0]]}},
            }
        )
    )
    with pytest.raises(ValueError, match="Crossed top-of-book"):
        _load_l2_snapshot(bad_snap)


def test_out_of_bracket_breakeven_returns_nan_and_window_boundary_matches_spec():
    start = pd.Timestamp("2026-05-18 20:00:00+00:00")
    end = pd.Timestamp("2026-05-20 20:00:00+00:00")
    orders = pd.DataFrame(
        [
            # Equity auction at start_close is excluded (already in start NAV)
            {"fill_ts": start, "symbol": "SPY", "kind": "enter", "qty": 1.0, "spot_price": 100.0, "perp_price": 100.0, "short_before": 0.0, "short_target": 1.0},
            # Crypto open fill at start_close IS included
            {"fill_ts": start, "symbol": "BTCUSDT", "kind": "enter", "qty": 0.01, "spot_price": 10000.0, "perp_price": 10000.0, "short_before": 0.0, "short_target": 0.01},
            # Equity terminal at end_close IS included
            {"fill_ts": end, "symbol": "SPY", "kind": "terminal", "qty": 1.0, "spot_price": 100.0, "perp_price": 100.0, "short_before": 1.0, "short_target": 0.0},
        ]
    )
    tr = _window_orders(orders, start, end)
    assert len(tr) == 2
    assert set(tr["symbol"]) == {"BTCUSDT", "SPY"}
    # Equity terminal bar_open_ts is end - 1h; crypto open bar_open_ts is start
    assert tr.loc[tr.symbol == "SPY", "bar_open_ts"].iloc[0] == end - pd.Timedelta(hours=1)
    assert tr.loc[tr.symbol == "BTCUSDT", "bar_open_ts"].iloc[0] == start

    tr["qvol"] = 1e9
    tr["vol_1h"] = 0.005
    books = {
        "BTCUSDT": {"mid": 10000.0, "half_spread_bp": 0.01, "bids": [[9999.0, 1e6]], "asks": [[10001.0, 1e6]]},
        "SPYUSDT": {"mid": 100.0, "half_spread_bp": 0.1, "bids": [[99.9, 1e6]], "asks": [[100.1, 1e6]]},
    }
    # Impossibly tiny target (below lo=$10k cost) or NaN target returns NaN, not boundary
    assert np.isnan(_solve_target_aum(tr, 1.0, 1e-6, "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))
    assert np.isnan(_solve_target_aum(tr, 1.0, float("nan"), "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))
    # Impossibly huge target (above hi=$5bn cost) returns NaN, not boundary
    assert np.isnan(_solve_target_aum(tr, 1.0, 1e9, "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))


def test_per_symbol_capital_cap_waterfilling_is_symmetric_and_order_independent():
    from finda_perp.strategies.common_capital import simulate_common_capital

    idx = pd.date_range("2026-06-08 18:00", periods=6, freq="h", tz="UTC")

    def mk_panel(cap_val: float) -> pd.DataFrame:
        df = pd.DataFrame(
            {
                "spot": 100.0,
                "perp": 100.0,
                "mark": 100.0,
                "spot_value": 100.0,
                "funding_cash_per_short_unit": 0.0,
                "dividend_per_unit": 0.0,
                "enter": False,
                "exit": False,
                "trade": True,
                "rebalance": False,
                "leverage": 4.0,
                "spot_fee": 0.0,
                "perp_fee": 0.0,
                "mmr": 0.01,
                "rf_h": 0.0,
                "capital_cap": cap_val,
            },
            index=idx,
        )
        df.loc[idx[1], "enter"] = True
        return df

    # Thin equity capped at 5%, two liquid peers each capped at 60%; available spendable is 0.98 NAV (< 1.25 sum of caps).
    # Water-filling must give THIN exactly 0.05 NAV and split remaining 0.93 NAV symmetrically (0.465 each) regardless of dict order!
    panels_ab = {"THIN": mk_panel(0.05), "LIQ_A": mk_panel(0.60), "LIQ_B": mk_panel(0.60)}
    panels_ba = {"LIQ_B": mk_panel(0.60), "LIQ_A": mk_panel(0.60), "THIN": mk_panel(0.05)}
    wire = pd.Series(True, index=idx)
    zeros = pd.Series(0.0, index=idx)
    bk1, ord1 = simulate_common_capital(panels_ab, {"THIN", "LIQ_A", "LIQ_B"}, zeros, wire, buffer=0.02, cap=0.60)
    bk2, ord2 = simulate_common_capital(panels_ba, {"THIN", "LIQ_A", "LIQ_B"}, zeros, wire, buffer=0.02, cap=0.60)

    pd.testing.assert_frame_equal(bk1, bk2, check_like=True, atol=1e-12, rtol=1e-12)
    enters = ord1[ord1["kind"] == "enter"].set_index("symbol")["qty"]
    # At leverage 4 and spot=perp=100, pair unit cost = 100 + 25 = 125.
    assert enters["THIN"] * 125.0 == pytest.approx(0.05, abs=1e-10)
    assert enters["LIQ_A"] * 125.0 == pytest.approx(0.465, abs=1e-10)
    assert enters["LIQ_B"] * 125.0 == pytest.approx(0.465, abs=1e-10)
    np.testing.assert_allclose(bk1["nav"], 1.0, atol=1e-12)


def test_rebalance_deadband_skips_minor_resize_preserves_oes_topup_and_crypto_cadence():
    from finda_perp.strategies.common_capital import simulate_common_capital

    idx = pd.date_range("2026-06-08 18:00", periods=40, freq="h", tz="UTC")
    eq = pd.DataFrame(
        {
            "spot": 100.0,
            "perp": 100.0,
            "mark": 100.0,
            "spot_value": 100.0,
            "funding_cash_per_short_unit": 0.0,
            "dividend_per_unit": 0.0,
            "enter": False,
            "exit": False,
            "trade": True,
            "rebalance": False,
            "leverage": 4.0,
            "spot_fee": 0.001,
            "perp_fee": 0.001,
            "mmr": 0.01,
            "rf_h": 0.0,
        },
        index=idx,
    )
    eq.loc[idx[1], "enter"] = True
    # Large +12% price move at idx[3] on a cap=0.80 position: resize delta < 20% deadband -> skipped,
    # AND top_up gap (~0.095 NAV) exceeds 2% cash buffer so it overflows into token under OES 2% haircut!
    eq.loc[idx[3:], ["spot", "perp", "mark", "spot_value"]] = 112.0
    eq.loc[idx[3], "rebalance"] = True
    # Explicit exit at idx[6] must execute unconditionally despite deadband.
    eq.loc[idx[6], "exit"] = True

    wire = pd.Series(True, index=idx)
    zeros = pd.Series(0.0, index=idx)
    bk_db0, ord_db0 = simulate_common_capital(
        {"EQ": eq}, {"EQ"}, zeros, wire, buffer=0.02, cap=0.80, margin_haircut=0.02, rebalance_deadband=0.0
    )
    bk_db20, ord_db20 = simulate_common_capital(
        {"EQ": eq}, {"EQ"}, zeros, wire, buffer=0.02, cap=0.80, margin_haircut=0.02, rebalance_deadband=0.20
    )

    assert "resize" in set(ord_db0["kind"])
    assert "resize" not in set(ord_db20["kind"])
    assert "exit" in set(ord_db20["kind"])
    # On idx[3], deadband skipped the resize (0 fees on idx[3]), AND OES token top_up restored target 4x margin
    # while increasing haircut_lock and posted_principal with exact NAV conservation!
    assert bk_db20.loc[idx[3], "fees"] == pytest.approx(0.0, abs=1e-12)
    qty = ord_db20.loc[ord_db20["kind"] == "enter", "qty"].iloc[0]
    assert bk_db20.loc[idx[3], "margin"] == pytest.approx(qty * 112.0 / 4.0, rel=1e-9)
    assert bk_db20.loc[idx[3], "haircut_lock"] > bk_db20.loc[idx[2], "haircut_lock"]
    # Close-bar top_up happens at end of idx[3], so increased posted_principal begins accruing on idx[4] (no intrabar look-ahead).
    assert bk_db20.loc[idx[4], "margin_accrual_base"] > bk_db20.loc[idx[3], "margin_accrual_base"]
    cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]
    np.testing.assert_allclose(bk_db20[cols].sum(axis=1), bk_db20["nav"], atol=1e-10)
    assert bk_db20["liquidations"].sum() == 0

    # Crypto cadence check (lag=0): entry fills at idx[1] -> next_resize=25. At idx[24] decision (k=25),
    # small price drop (98) triggers DB20 skip with zero margin gap -> at fill bar idx[25], next_resize
    # advances to 49 so a huge drop at idx[25] (decided for k=26) must wait for the 48h mark (matching DB0 cadence)!
    btc = eq.copy()
    btc["enter"] = False
    btc["exit"] = False
    btc["rebalance"] = True
    btc[["spot", "perp", "mark", "spot_value"]] = 100.0
    btc.loc[idx[1], "enter"] = True
    btc.loc[idx[24], ["spot", "perp", "mark", "spot_value"]] = 98.0  # decided at t=24 for k=25 -> skipped by DB20
    btc.loc[idx[25:], ["spot", "perp", "mark", "spot_value"]] = 60.0  # decided at t=25 for k=26 -> blocked by next_resize=49!
    _, ord_c0 = simulate_common_capital(
        {"BTC": btc}, set(), zeros, wire, buffer=0.02, cap=0.50, rebalance_deadband=0.20, crypto_fill_lag_bars=0
    )
    assert "resize" not in set(ord_c0["kind"])

    # Crypto lag=1 check: entry fills at idx[2] -> next_resize=26. Skip planned at idx[25] (k=26) pops at fill bar idx[27]
    # and advances next_resize=51; even a huge drop starting at idx[26] (which queues a resize for idx[28] before
    # idx[27] pops) must be cancelled at idx[28] by `t < state.next_resize`!
    btc_lag = eq.copy()
    btc_lag["enter"] = False
    btc_lag["exit"] = False
    btc_lag["rebalance"] = True
    btc_lag[["spot", "perp", "mark", "spot_value"]] = 100.0
    btc_lag.loc[idx[1], "enter"] = True
    btc_lag.loc[idx[25], ["spot", "perp", "mark", "spot_value"]] = 98.0
    btc_lag.loc[idx[26:], ["spot", "perp", "mark", "spot_value"]] = 60.0
    _, ord_c1 = simulate_common_capital(
        {"BTC": btc_lag}, set(), zeros, wire, buffer=0.02, cap=0.50, rebalance_deadband=0.20, crypto_fill_lag_bars=1
    )
    assert "resize" not in set(ord_c1["kind"])

    # Fedwire-holiday overlapping a NYSE close: cash margin top_up must still fire on the close bar itself.
    eq_hol = eq.copy()
    eq_hol["enter"] = False
    eq_hol["exit"] = False
    eq_hol["rebalance"] = False
    eq_hol[["spot", "perp", "mark", "spot_value"]] = 100.0
    eq_hol.loc[idx[1], "enter"] = True
    eq_hol.loc[idx[3:], ["spot", "perp", "mark", "spot_value"]] = 104.0
    eq_hol.loc[idx[3], "rebalance"] = True
    wire_hol = wire.copy()
    wire_hol.loc[idx[3]] = False  # Fedwire closed on NYSE close bar idx[3]
    bk_hol, _ = simulate_common_capital({"EQ": eq_hol}, {"EQ"}, zeros, wire_hol, buffer=0.02, cap=0.40)
    qty_h = bk_hol.loc[idx[1], "spot_value"] / 100.0
    # Cash buffer immediately covers the 4% mark-rise margin top-up at idx[3] even though wire is closed!
    assert bk_hol.loc[idx[3], "margin"] == pytest.approx(qty_h * 104.0 / 4.0, rel=1e-9)


def test_build_causal_liquidity_caps_strict_causality_holiday_and_early_close():
    from finda_perp.experiments.common_capital_liquidity_cap import build_causal_liquidity_caps

    # Build hourly clock covering 2026-05-11 .. 2026-05-27 (spans Memorial Day 2026-05-25 NYSE holiday)
    st_idx = pd.date_range("2026-05-11 00:00", "2026-05-27 23:00", freq="h", tz="UTC")
    bar_qvol = pd.Series(10_000_000.0, index=st_idx)
    # Set Thu 2026-05-21 = 10M, Fri 2026-05-22 = 20M, and Memorial Day 2026-05-25 (holiday!) = 1.0.
    # For lookback_sessions=2: valid prior NYSE sessions before Tue 2026-05-26 are [Thu=10M, Fri=20M] -> median 15M.
    # If Memorial Day (1.0) were erroneously included, [Fri=20M, Mon=1.0] would give median 10.0000005M != 15M!
    bar_qvol.loc[pd.Timestamp("2026-05-22 19:00", tz="UTC")] = 20_000_000.0
    bar_qvol.loc[pd.Timestamp("2026-05-25 19:00", tz="UTC")] = 1.0

    # Test strict causality at exact decision boundaries:
    # - Equity decision at t_tue (2026-05-26 19:00 UTC) must NOT see t_tue bar (closes at 20:00 UTC).
    # - Crypto decision for bar t_tue is recorded at t_tue - 1ms (`common_capital.py`), so mutating
    #   bar `t_tue - 1h` (whose available_at is `t_tue > t_tue - 1ms`) must NOT leak into `caps["BTCUSDT"].loc[t_tue]`!
    t_tue = pd.Timestamp("2026-05-26 19:00", tz="UTC")
    t_prev_h = t_tue - pd.Timedelta(hours=1)
    bar_qvol_base = bar_qvol.copy()
    bar_qvol_eq_mut = bar_qvol.copy()
    bar_qvol_eq_mut.loc[t_tue:] = 999_000_000.0
    bar_qvol_cr_mut = bar_qvol.copy()
    bar_qvol_cr_mut.loc[t_prev_h:] = 999_000_000.0

    panel_idx = pd.date_range("2026-05-21 00:00", "2026-05-27 23:00", freq="h", tz="UTC")
    panel = pd.DataFrame({"leverage": 4.0}, index=panel_idx)
    st_base = pd.DataFrame({"qvol": bar_qvol_base, "vol_1h": 0.005})
    st_eq_mut = pd.DataFrame({"qvol": bar_qvol_eq_mut, "vol_1h": 0.005})
    st_cr_mut = pd.DataFrame({"qvol": bar_qvol_cr_mut, "vol_1h": 0.005})

    caps_base = build_causal_liquidity_caps(
        {"TEST": panel, "BTCUSDT": panel},
        {"TEST"},
        {"TESTUSDT": st_base, "BTCUSDT": st_base},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.50,
        lookback_sessions=2,
        min_sessions=2,
    )
    caps_eq_mut = build_causal_liquidity_caps(
        {"TEST": panel},
        {"TEST"},
        {"TESTUSDT": st_eq_mut},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.50,
        lookback_sessions=2,
        min_sessions=2,
    )
    caps_cr_mut = build_causal_liquidity_caps(
        {"BTCUSDT": panel},
        set(),
        {"BTCUSDT": st_cr_mut},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.50,
        lookback_sessions=2,
        min_sessions=2,
    )

    # Equity strict causality + exact Memorial Day exclusion ([10M, 20M] -> median 15M -> cap 0.28125)
    pd.testing.assert_series_equal(caps_base["TEST"].loc[:t_tue], caps_eq_mut["TEST"].loc[:t_tue])
    assert caps_base["TEST"].loc[t_tue] == pytest.approx(0.15 * 15e6 * 1.25 / 10e6, abs=1e-12)
    # Right after t_tue completes (at t_tue + 1h), 2-session window becomes [20M, 999M] -> capped at max_cap=0.50
    assert caps_eq_mut["TEST"].loc[t_tue + pd.Timedelta(hours=1)] == pytest.approx(0.50, abs=1e-12)

    # Crypto strict k - 1ms causality with strictly DECREASING qvol: replacing the latest (smallest) element
    # with 999M moves it from rank 1 to rank N, strictly shifting the rolling median up! Thus reverting
    # `idx - 1ms` -> `idx` strictly changes `cr_mut.loc[t_tue]` and immediately fails this test!
    cr_qvol_base = pd.Series(np.linspace(25_000_000.0, 5_000_000.0, len(st_idx)), index=st_idx)
    cr_qvol_mut = cr_qvol_base.copy()
    cr_qvol_mut.loc[t_prev_h:] = 999_000_000.0
    cr_base = build_causal_liquidity_caps(
        {"BTCUSDT": panel},
        set(),
        {"BTCUSDT": pd.DataFrame({"qvol": cr_qvol_base, "vol_1h": 0.005})},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.80,
        lookback_sessions=2,
        min_sessions=2,
    )["BTCUSDT"]
    cr_mut = build_causal_liquidity_caps(
        {"BTCUSDT": panel},
        set(),
        {"BTCUSDT": pd.DataFrame({"qvol": cr_qvol_mut, "vol_1h": 0.005})},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.80,
        lookback_sessions=2,
        min_sessions=2,
    )["BTCUSDT"]
    # Mutating `t_tue - 1h` (available_at = t_tue > decision_ts = t_tue - 1ms) leaves `loc[:t_tue]` identical,
    # while entering cleanly on the very next bar `t_tue + 1h` (where median strictly rises)!
    pd.testing.assert_series_equal(cr_base.loc[:t_tue], cr_mut.loc[:t_tue])
    assert cr_mut.loc[t_tue + pd.Timedelta(hours=1)] > cr_base.loc[t_tue + pd.Timedelta(hours=1)]

    # Stale-window / truncated-file guard: missing or truncated/dropped rows must raise ValueError!
    stale_qvol = bar_qvol_base.loc[:"2026-05-19"]
    with pytest.raises(ValueError, match="Volume stats|Missing causal trailing volume warm-up"):
        build_causal_liquidity_caps(
            {"TEST": panel},
            {"TEST"},
            {"TESTUSDT": pd.DataFrame({"qvol": stale_qvol, "vol_1h": 0.005})},
            target_aum_usd=10e6,
            pov_limit=0.15,
            max_cap=0.50,
            lookback_sessions=2,
            min_sessions=2,
        )
    # Dropped crypto rows beyond 48h window must also raise ValueError!
    with pytest.raises(ValueError, match="Volume stats|Missing causal trailing volume warm-up"):
        build_causal_liquidity_caps(
            {"BTCUSDT": panel},
            set(),
            {"BTCUSDT": pd.DataFrame({"qvol": cr_qvol_base.loc[:"2026-05-20"], "vol_1h": 0.005})},
            target_aum_usd=10e6,
            pov_limit=0.15,
            max_cap=0.50,
            lookback_sessions=2,
            min_sessions=2,
        )

    # Early-close & EST check: Nov 26 is Thanksgiving (closed), Nov 27 closes at 13:00 EST -> close bar opens 17:00 UTC!
    nov_idx = pd.date_range("2026-11-20 00:00", "2026-11-30 23:00", freq="h", tz="UTC")
    nov_qvol = pd.Series(10_000_000.0, index=nov_idx)
    nov_qvol.loc[pd.Timestamp("2026-11-27 17:00", tz="UTC")] = 30_000_000.0  # exact early-close hour (12:00-13:00 EST)
    nov_qvol.loc[pd.Timestamp("2026-11-27 20:00", tz="UTC")] = 1.0  # after-hours 15:00 EST must be ignored!
    nov_panel = pd.DataFrame({"leverage": 4.0}, index=pd.date_range("2026-11-25 00:00", "2026-11-30 23:00", freq="h", tz="UTC"))
    nov_caps = build_causal_liquidity_caps(
        {"TEST": nov_panel},
        {"TEST"},
        {"TESTUSDT": pd.DataFrame({"qvol": nov_qvol, "vol_1h": 0.005})},
        target_aum_usd=10e6,
        pov_limit=0.15,
        max_cap=0.80,
        lookback_sessions=2,
        min_sessions=2,
    )["TEST"]
    # On Mon 2026-11-30 20:00 UTC (15:00 EST), prior 2 NYSE sessions are Wed Nov 25 (10M) & Fri Nov 27 early-close (30M) -> median 20M -> cap 0.375
    assert nov_caps.loc[pd.Timestamp("2026-11-30 20:00", tz="UTC")] == pytest.approx(0.15 * 20e6 * 1.25 / 10e6, abs=1e-12)


def test_prospective_oos_mode_runs_frozen_4_cells_with_flat_start_and_separate_outputs(tmp_path, monkeypatch):
    import finda_perp.experiments.common_capital_liquidity_cap as mod

    # Verify prospective mode runs cleanly on a short 5-session window (NOT hardcoded to 131 May-Nov closes!),
    # starts flat at eval_start_ts (no pre-start equity entries), runs ONLY the 4 frozen 2x2 designs,
    # saves POV quantiles, and writes to `oos_*` without touching historical CSVs!
    eval_start = pd.Timestamp("2026-11-12 21:00:00+00:00")
    end_close = pd.Timestamp("2026-11-20 21:00:00+00:00")
    # Copy required read-only lookup CSVs into tmp_path
    hist_marker = tmp_path / "liquidity_cap_ablation_summary.csv"
    hist_marker.write_text("HISTORICAL_UNTOUCHED\n")
    (tmp_path / "capacity_symbol_liquidity.csv").write_text(
        (mod.OUT / "capacity_symbol_liquidity.csv").read_text()
    )
    oos_df = mod.run(tmp_path, mod.CAP_RAW, end_ts_arg=end_close, eval_start_ts=eval_start)
    assert list(oos_df["design"]) == [
        "Baseline_Uniform15_DB0",
        "LiqCap15_DB0",
        "Uniform15_DB20",
        "LiqCap15_DB20",
    ]
    assert {"p50_1h_pov_10m_pct", "p90_1h_pov_10m_pct", "max_1h_pov_10m_pct"}.issubset(oos_df.columns)
    assert (tmp_path / "oos_liquidity_cap_ablation_summary.csv").exists()
    assert (tmp_path / "oos_liquidity_cap_ablation_capacity.csv").exists()
    assert hist_marker.read_text() == "HISTORICAL_UNTOUCHED\n"
    # Guard against partial OOS bounds or empty prefix overwriting historical CSVs
    with pytest.raises(ValueError, match="requires both eval_start_ts and end_ts_arg"):
        mod.run(tmp_path, mod.CAP_RAW, end_ts_arg=end_close)
    with pytest.raises(ValueError, match="non-empty output_prefix"):
        mod.run(tmp_path, mod.CAP_RAW, end_ts_arg=end_close, eval_start_ts=eval_start, output_prefix="")


def test_exit_hysteresis_variants_and_prospective_oos_mode(tmp_path):
    import finda_perp.experiments.common_capital_exit_hysteresis as ex_mod
    from finda_perp.strategies.arb_replication import FEE_TIERS, HOURS_PER_YEAR, KAPPA_ANN, compute_rho

    # 1. Crypto symmetric exit threshold check (`rho <= -c_in` vs `rho <= 0`)
    idx = pd.date_range("2026-06-08 00:00", periods=5, freq="h", tz="UTC")
    sf, pf = FEE_TIERS["low"]
    c_in = KAPPA_ANN * 2.0 * (sf + pf)
    # Construct spot/perp prices giving rho > +c_in at t=0, -0.5*c_in at t=1 (inside band!), and -1.5*c_in at t=2 (below -c_in!)
    rf_ann = 0.04
    # rho = KAPPA_ANN * (perp - spot) / perp + sign(IOTA - rf)*GAMMA - rf; adjust spot for desired rho
    from finda_perp.strategies.arb_replication import GAMMA_ANN, IOTA_ANN

    const_term = np.sign(IOTA_ANN - rf_ann) * GAMMA_ANN - rf_ann
    target_rhos = [1.5 * c_in, -0.5 * c_in, -1.5 * c_in, 0.0, 0.0]
    perp_v = pd.Series(100.0, index=idx)
    spot_v = pd.Series([100.0 * (1.0 - (r - const_term) / KAPPA_ANN) for r in target_rhos], index=idx)
    rf_h = pd.Series(rf_ann / HOURS_PER_YEAR, index=idx)
    rho_lag = compute_rho(spot_v, perp_v, rf_h * HOURS_PER_YEAR).shift(1)
    btc = pd.DataFrame(
        {
            "spot_value": spot_v,
            "perp_value": perp_v,
            "rf_h": rf_h,
            "enter": rho_lag.gt(c_in).fillna(False),
            "exit": rho_lag.le(0.0).fillna(False),
        },
        index=idx,
    )
    sym = ex_mod.build_exit_variants({"BTCUSDT": btc}, set(), "Exit_SymBand")["BTCUSDT"]
    hold = ex_mod.build_exit_variants({"BTCUSDT": btc}, set(), "Exit_Hold")["BTCUSDT"]
    # At idx[2] (rho_lag = -0.5*c_in): Exit_0 exits, Exit_SymBand holds!
    assert bool(btc.loc[idx[2], "exit"]) is True
    assert bool(sym.loc[idx[2], "exit"]) is False
    # At idx[3] (rho_lag = -1.5*c_in): Exit_SymBand exits!
    assert bool(sym.loc[idx[3], "exit"]) is True
    assert not hold["exit"].any()
    pd.testing.assert_series_equal(btc["enter"], sym["enter"])
    pd.testing.assert_series_equal(btc["enter"], hold["enter"])

    # 2. Prospective OOS end-to-end check on short 6-session window with separate `oos_exit_*` outputs
    eval_start = pd.Timestamp("2026-11-12 21:00:00+00:00")
    end_close = pd.Timestamp("2026-11-20 21:00:00+00:00")
    hist_marker = tmp_path / "exit_hysteresis_summary.csv"
    hist_marker.write_text("HIST_OK\n")
    (tmp_path / "capacity_symbol_liquidity.csv").write_text(
        (ex_mod.OUT / "capacity_symbol_liquidity.csv").read_text()
    )
    oos_df = ex_mod.run(tmp_path, ex_mod.CAP_RAW, end_ts_arg=end_close, eval_start_ts=eval_start)
    assert list(oos_df["design"]) == ["Exit_0", "Exit_SymBand", "Exit_Hold"]
    assert (tmp_path / "oos_exit_summary.csv").exists()
    assert (tmp_path / "oos_exit_capacity.csv").exists()
    assert hist_marker.read_text() == "HIST_OK\n"
    with pytest.raises(ValueError, match="requires both eval_start_ts and end_ts_arg"):
        ex_mod.run(tmp_path, ex_mod.CAP_RAW, end_ts_arg=end_close)
    with pytest.raises(ValueError, match="distinct non-empty output_prefix"):
        ex_mod.run(tmp_path, ex_mod.CAP_RAW, end_ts_arg=end_close, eval_start_ts=eval_start, output_prefix="")
    with pytest.raises(ValueError, match="distinct non-empty output_prefix"):
        ex_mod.run(tmp_path, ex_mod.CAP_RAW, end_ts_arg=end_close, eval_start_ts=eval_start, output_prefix="exit_hysteresis_")

    # 3. Verify intermediate NYSE close boundary cost mapping: equity fill at T1 goes to interval T1,
    # while crypto open fill stamped at T1 opens [T1, T1+1h) and must go to interval T2!
    c_idx = pd.DatetimeIndex([
        pd.Timestamp("2026-06-08 20:00Z"),
        pd.Timestamp("2026-06-09 20:00Z"),
        pd.Timestamp("2026-06-10 20:00Z"),
    ])
    nav_flat = pd.Series([1.0, 1.0, 1.0], index=c_idx)
    books_mock = {
        "BTCUSDT": {"half_spread_bp": 1.0},
        "SPYUSDT": {"half_spread_bp": 1.0},
    }
    tr_mock = pd.DataFrame(
        [
            {"fill_ts": c_idx[1], "is_equity": True, "perp_sym": "SPYUSDT", "perp_notional_nav": 0.1, "spot_notional_nav": 0.1, "qvol": 1e9, "vol_1h": 0.0},
            {"fill_ts": c_idx[1], "is_equity": False, "perp_sym": "BTCUSDT", "perp_notional_nav": 0.1, "spot_notional_nav": 0.1, "qvol": 1e9, "vol_1h": 0.0},
        ]
    )
    adj = ex_mod._post_impact_close_nav(nav_flat, c_idx, tr_mock, books_mock, aum_usd=10e6, y_coeff=0.7, spot_extra_bp=0.0)
    # At c_idx[0]: unchanged 1.0. At c_idx[1]: ONLY equity SPY half-spread cost deducted (0.1 * 1bp = 0.1bp = 1e-5).
    # At c_idx[2]: crypto BTC perp+spot half-spread cost deducted (0.2 * 1bp = 0.2bp = 2e-5; cumulative 3e-5).
    assert adj.loc[c_idx[0]] == pytest.approx(1.0, abs=1e-12)
    assert adj.loc[c_idx[1]] == pytest.approx(1.0 - 1e-5, abs=1e-12)
    assert adj.loc[c_idx[2]] == pytest.approx(1.0 - 3e-5, abs=1e-12)


def test_theory_switching_causality_settlement_and_bellman() -> None:
    """Verify DTCC T+1 calendar, strict causality of equity cost & OU estimates, and Bellman solver properties."""
    from finda_perp.experiments import common_capital_theory_switching as th

    # 1. Exact DTCC regular-way T+1 settlement days (NYSE open vs bank holiday / weekend / DST)
    assert th.equity_t_plus_1_calendar_days(pd.Timestamp("2026-06-16 20:00Z")) == 1  # Tue -> Wed
    assert th.equity_t_plus_1_calendar_days(pd.Timestamp("2026-06-19 20:00Z")) == 3  # Fri -> Mon
    assert th.equity_t_plus_1_calendar_days(pd.Timestamp("2026-10-09 20:00Z")) == 4  # Fri before Columbus Day -> Tue 10/13
    assert th.equity_t_plus_1_calendar_days(pd.Timestamp("2026-11-10 21:00Z")) == 2  # Tue before Veterans Day -> Thu 11/12

    # 2. Bellman solver symmetry, monotonicity, and widening with higher switching cost
    xg1, G1, xin1, xout1 = th.solve_bellman_5session(kappa=48.0, sigma=0.68, c_in=0.0005, c_out=0.0005, r_disc=0.035, dt=7.0 / 365.0)
    xg2, G2, xin2, xout2 = th.solve_bellman_5session(kappa=48.0, sigma=0.68, c_in=0.0012, c_out=0.0012, r_disc=0.035, dt=7.0 / 365.0)
    assert np.all(np.diff(G1) > 0.0)
    assert xin1 == pytest.approx(-xout1, abs=1e-9)
    assert xin2 > xin1 > 0.0
    assert xout2 < xout1 < 0.0
    # Asymmetric T+1 exit drag widens exit magnitude strictly more than entry magnitude
    _, _, xin_a, xout_a = th.solve_bellman_5session(kappa=48.0, sigma=0.68, c_in=0.0010, c_out=0.0013, r_disc=0.035, dt=7.0 / 365.0)
    assert abs(xout_a) > abs(xin_a)

    # 3. Strict causality of causal equity cost & expanding-window OU (mutating future bars cannot affect past)
    idx = pd.date_range("2026-05-18 00:00Z", "2026-07-10 23:00Z", freq="h")
    is_c = (idx.tz_convert("America/New_York").dayofweek < 5) & (idx.tz_convert("America/New_York").hour == 15)
    panel = pd.DataFrame(
        {"is_us_close": is_c, "leverage": 4.0},
        index=idx,
    )
    rng = np.random.default_rng(7)
    raw_bar = pd.DataFrame(
        {"qvol": rng.uniform(5e6, 20e6, len(idx)), "vol_1h": rng.uniform(0.002, 0.008, len(idx))},
        index=idx,
    )
    raw_bar_mut = raw_bar.copy()
    cut = pd.Timestamp("2026-06-25 19:00Z")
    raw_bar_mut.loc[cut:, "qvol"] = 1e3
    raw_bar_mut.loc[cut:, "vol_1h"] = 0.50

    cap_s = pd.Series(0.15, index=idx)
    rb = pd.Series(0.035, index=idx)
    cin1, cout1 = th.build_causal_equity_cost_series({"AAA": panel}, {"AAA"}, {"AAAUSDT": raw_bar}, {"AAA": cap_s}, rb)
    cin2, cout2 = th.build_causal_equity_cost_series({"AAA": panel}, {"AAA"}, {"AAAUSDT": raw_bar_mut}, {"AAA": cap_s}, rb)
    pd.testing.assert_series_equal(cin1["AAA"].loc[:cut], cin2["AAA"].loc[:cut])
    pd.testing.assert_series_equal(cout1["AAA"].loc[:cut], cout2["AAA"].loc[:cut])
    # Strictly after cut + 1 day, mutation MUST take effect
    assert cin2["AAA"].loc[pd.Timestamp("2026-07-08 19:00Z")] > cin1["AAA"].loc[pd.Timestamp("2026-07-08 19:00Z")]

    # OU causality check: mutating fr_regular at >= cut cannot change OU estimates at <= cut
    eq_raw_base = {}
    eq_raw_mut = {}
    for sym in ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8", "A9", "A10"]:
        fr = pd.Series(rng.normal(0.0001, 0.0004, len(idx)), index=idx)
        df_b = pd.DataFrame({"is_us_close": is_c, "fr_regular": fr}, index=idx)
        df_m = df_b.copy()
        df_m.loc[cut:, "fr_regular"] = -0.05
        eq_raw_base[sym] = df_b
        eq_raw_mut[sym] = df_m
    closes = idx[is_c]
    ou1, _, _ = th.build_causal_ou_estimates(eq_raw_base, set(eq_raw_base), rb, closes, min_pairs=20)
    ou2, _, _ = th.build_causal_ou_estimates(eq_raw_mut, set(eq_raw_mut), rb, closes, min_pairs=20)
    pd.testing.assert_frame_equal(ou1.loc[:cut], ou2.loc[:cut])

    # Missing intermediate hourly bar inside a 5-session block must drop that block and its adjacent OU pairs
    eq_raw_gap = {k: v.copy() for k, v in eq_raw_base.items()}
    # Drop 1 intermediate bar inside the 2nd 5-session block for symbol A1
    drop_ts = closes[7] - pd.Timedelta(hours=3)
    eq_raw_gap["A1"] = eq_raw_gap["A1"].drop(index=[drop_ts])
    ou_gap, _, bstate_gap = th.build_causal_ou_estimates(eq_raw_gap, set(eq_raw_gap), rb, closes, min_pairs=20)
    assert len(bstate_gap["A1"]) == len(th.build_causal_ou_estimates(eq_raw_base, set(eq_raw_base), rb, closes, min_pairs=20)[2]["A1"]) - 1
    assert ou_gap["n_pairs"].iloc[-1] == ou1["n_pairs"].iloc[-1] - 2


def test_simplified_primary_baseline_and_collateral_ladder() -> None:
    """Verify simplified default (`Fixed4 + Uniform15 + DB20`), collateral ladder ordering, and 0%->2% buffer safety."""
    from finda_perp.experiments import common_capital_theory_switching as th

    ctx = th._prepare_switching_context()
    summary_df, _ = th.run_theory_switching_comparison(write_outputs=False, ctx=ctx)
    assert bool(summary_df["use_vol_cap"].iloc[0]) is False
    assert bool(summary_df["use_liquidity_cap"].iloc[0]) is False
    primary = summary_df[summary_df["policy"] == "Theory_CostAmort"].iloc[0]
    assert primary["usdt_pct"] < primary["buidl_pct"]
    assert primary["net_10m_y07_bp"] > 0.0
    assert primary["n_pos_6models"] == 6
    assert primary["oes_liqs"] == 0

    ladder_df, buf_df, oes_df = th.run_collateral_ladder(write_outputs=False, ctx=ctx)
    lmap = ladder_df.set_index("tier")
    # Collateral monotonicity on fixed strategy orders: USDT < Idle-only < Idle+Margin
    assert lmap.loc["USDT_Only_SamePath", "net_10m_pct"] < lmap.loc["BUIDL_Idle_Only", "net_10m_pct"] < lmap.loc["BUIDL_Idle_And_Margin", "net_10m_pct"]
    assert lmap.loc["USDT_Only_SamePath", "vs_passive_pp"] < 0.0 < lmap.loc["BUIDL_Idle_And_Margin", "vs_passive_pp"]
    assert lmap.loc["USDT_24x7_NoWire", "vs_passive_pp"] < 0.0
    # 2% cash buffer eliminates the 0% buffer liquidation and cuts margin shortfall hours sharply
    bmap = buf_df.set_index("buffer_pct")
    assert bmap.loc[0, "liqs"] >= 1
    assert bmap.loc[2, "liqs"] == 0
    assert bmap.loc[2, "shortfall_hours"] < bmap.loc[0, "shortfall_hours"]
    # Equity collateral eligibility has material value on OES ledger
    omap = oes_df.set_index("scenario")
    assert omap.loc["OES_2pct_25bp", "ret_pct"] > omap.loc["Equity_Ineligible", "ret_pct"]

    # Optional guards (`use_vol_cap=True, use_liquidity_cap=True`) also run cleanly on shared context
    opt_df, _ = th.run_theory_switching_comparison(write_outputs=False, use_vol_cap=True, use_liquidity_cap=True, ctx=ctx)
    opt_primary = opt_df[opt_df["policy"] == "Theory_CostAmort"].iloc[0]
    assert bool(opt_primary["use_vol_cap"]) is True and bool(opt_primary["use_liquidity_cap"]) is True
    assert opt_primary["net_10m_y07_bp"] > 0.0 and opt_primary["oes_liqs"] == 0
