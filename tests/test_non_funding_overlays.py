"""Regression and causality tests for Deribit VRP and On-Chain RWA Credit Spread modules."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.deribit_vrp import (
    _simulate_cycle_hedge,
    _summarize_weekly_series,
    b76_delta,
    b76_price,
    deribit_expiry_code,
    select_and_fill_weekly_strikes,
)
from finda_perp.experiments.rwa_credit_spread import (
    _daily_series,
    simulate_spread_strategy,
)


def test_b76_parity_delta_validation_and_deribit_code():
    f, k, tau, iv = 100_000.0, 105_000.0, 7.0 / 365.0, 0.55
    c = b76_price(f, k, tau, iv, True)
    p = b76_price(f, k, tau, iv, False)
    assert c - p == pytest.approx(f - k, abs=1e-9)
    dc = b76_delta(f, k, tau, iv, True)
    dp = b76_delta(f, k, tau, iv, False)
    assert dc - dp == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        b76_price(-1.0, k, tau, iv, True)
    with pytest.raises(ValueError):
        b76_delta(f, np.nan, tau, iv, True)
    assert deribit_expiry_code(pd.Timestamp("2025-08-08 08:00Z")) == "8AUG25"
    assert deribit_expiry_code(pd.Timestamp("2025-10-24 08:00Z")) == "24OCT25"


def test_deribit_selection_is_strictly_causal_and_excludes_block_trades():
    s_dec = 100_000.0
    entry = pd.Timestamp("2025-08-01 08:00:00", tz="UTC")
    dec = pd.Timestamp("2025-08-01 09:00:00", tz="UTC")
    exp = pd.Timestamp("2025-08-08 08:00:00", tz="UTC")
    obs_ms = int((entry + pd.Timedelta(minutes=30)).timestamp() * 1000)
    fill_ms = int((dec + pd.Timedelta(minutes=15)).timestamp() * 1000)

    def _tr(ts_ms, k, side, px, mark, amt=5.0, extra=None):
        d = dict(
            timestamp=ts_ms, instrument_name=f"BTC-8AUG25-{k}-{side}",
            iv=55.0, amount=amt, price=px, mark_price=mark, index_price=s_dec, direction="sell",
        )
        if extra:
            d.update(extra)
        return d

    trades = [
        # Observation window [08:00, 09:00)
        _tr(obs_ms, 105000, "C", 0.015, 0.015),
        _tr(obs_ms, 110000, "C", 0.005, 0.005),
        _tr(obs_ms, 95000, "P", 0.015, 0.015),
        _tr(obs_ms, 90000, "P", 0.005, 0.005),
        # Block trade on a closer strike in obs window MUST be ignored
        _tr(obs_ms, 104500, "C", 0.020, 0.020, amt=100.0, extra={"block_trade_id": "BLK-1"}),
        # Post-decision fill window [09:00, 10:00) with distinct executed price
        _tr(fill_ms, 105000, "C", 0.014, 0.0145),
        _tr(fill_ms, 110000, "C", 0.006, 0.0055),
        _tr(fill_ms, 95000, "P", 0.013, 0.0135),
        _tr(fill_ms, 90000, "P", 0.006, 0.0055),
    ]
    sel = select_and_fill_weekly_strikes(trades, "BTC", entry, dec, exp, s_dec)
    assert sel is not None
    assert sel["short_call"]["strike"] == 105000.0
    assert sel["short_call"]["exec_usd"] == pytest.approx(0.014 * s_dec)
    assert sel["short_put"]["strike"] == 95000.0
    assert sel["short_put"]["exec_usd"] == pytest.approx(0.013 * s_dec)
    assert sel["wing_call"]["strike"] == 110000.0
    assert sel["wing_put"]["strike"] == 90000.0

    # Adding a tempting strike ONLY in [09:00, 10:00) MUST NOT alter strike selection
    trades_mut = trades + [_tr(fill_ms, 104800, "C", 0.025, 0.025)]
    sel_mut = select_and_fill_weekly_strikes(trades_mut, "BTC", entry, dec, exp, s_dec)
    assert sel_mut["short_call"]["strike"] == 105000.0

    # Removing post-decision fills MUST return None (never fall back to pre-decision prices)
    obs_only = [t for t in trades if t["timestamp"] < int(dec.timestamp() * 1000)]
    assert select_and_fill_weekly_strikes(obs_only, "BTC", entry, dec, exp, s_dec) is None


def test_deribit_hedge_funding_respects_post_entry_boundary_and_causal_mark():
    entry = pd.Timestamp("2025-08-01 08:00:00", tz="UTC")
    exp = pd.Timestamp("2025-08-08 08:00:00", tz="UTC")
    idx = pd.date_range(entry, exp, freq="h", tz="UTC")
    # Spot/perp moves up by Day 1 07:00 UTC close (prior completed bar) to 107,000,
    # then gaps to 108,000 at Day 1 08:00 UTC open (`d_ts`): delta MUST be computed from 107,000 (`d_ts - 1h` F_close),
    # NOT 108,000 (`d_ts` F_open), enforcing strict `decision_ts < fill_ts`!
    f_open = pd.Series(100_000.0, index=idx)
    f_close = pd.Series(100_000.0, index=idx)
    f_close.loc[entry + pd.Timedelta(days=1) - pd.Timedelta(hours=1):] = 107_000.0
    f_open.loc[entry + pd.Timedelta(days=1):] = 108_000.0
    # Distinct price at 16:00 settlement hour to verify causal mark fallback when funding_mark_price is NaN
    settle_ts = entry + pd.Timedelta(days=1, hours=8)  # Day 1 16:00 UTC
    f_open.loc[settle_ts] = 105_000.0
    panel = pd.DataFrame({"S_open": f_open, "F_open": f_open, "F_close": f_close})
    dvol = pd.Series(50.0, index=pd.date_range("2025-07-25", "2025-08-10", freq="D", tz="UTC"))

    # Two funding events:
    # 1) Day 1 08:00 UTC (exact entry timestamp of first hedge -> MUST NOT apply to newly opened hedge!)
    # 2) Day 1 16:00 UTC (strictly after hedge entry, with NaN mark -> MUST use causal 105,000 open!)
    fund_raw = pd.DataFrame({
        "ts": [entry + pd.Timedelta(days=1), settle_ts],
        "fundingRate": [0.10, 0.001],  # huge 10% rate at Day 1 08:00 must be ignored!
        "funding_mark_price": [108_000.0, np.nan],
    })
    sc = dict(strike=105_000.0, iv=0.50)
    sp = dict(strike=95_000.0, iv=0.50)
    _, fund_pnl, _, _ = _simulate_cycle_hedge(sc, sp, None, None, 10.0, entry, exp, panel, fund_raw, dvol)
    # Expected Day 1 hedge position uses strictly prior completed bar close (107,000), NOT fill open (108,000)
    tau1 = 6.0 / 365.0
    opt_d1 = -b76_delta(107_000.0, 105_000.0, tau1, 0.50, True) - b76_delta(107_000.0, 95_000.0, tau1, 0.50, False)
    pos1 = -10.0 * opt_d1
    expected_fund = -pos1 * 0.001 * 105_000.0
    assert fund_pnl == pytest.approx(expected_fund, rel=1e-9)

    # Mutating Day 1 08:00 F_open (fill price) MUST NOT change Day 1 hedge delta/quantity or funding PnL!
    panel_mut = panel.copy()
    panel_mut.loc[entry + pd.Timedelta(days=1), "F_open"] = 112_000.0
    _, fund_pnl_mut, _, _ = _simulate_cycle_hedge(sc, sp, None, None, 10.0, entry, exp, panel_mut, fund_raw, dvol)
    assert fund_pnl_mut == pytest.approx(expected_fund, rel=1e-9)


def test_deribit_fixed_dollar_nav_recursion_and_stress_only_hurdle():
    exps = pd.date_range("2025-01-10 08:00:00", periods=10, freq="7D", tz="UTC")
    wdf = pd.DataFrame({
        "expiry_utc": exps,
        "strangle_dh_base": [100_000.0] * 10,
        "strangle_dh_stress": [100_000.0] * 10,
        "has_strangle": [True] * 10,
        "strangle_max_part_pct": [50.0] * 10,
    })
    r_p = pd.Series(0.0005, index=exps)
    r_w = pd.Series(0.0004, index=exps)
    res_base = _summarize_weekly_series(wdf, "strangle_dh_base", "has_strangle", r_p, r_w, "BTC", "Test")
    res_stress = _summarize_weekly_series(wdf, "strangle_dh_stress", "has_strangle", r_p, r_w, "BTC", "Test")
    # Fixed-dollar recursion: USDC ending NAV = 10M + 10 * 100k = 11M exactly
    years = 10 * 7.0 / 365.0
    assert res_stress["usdc_cagr_pct"] == pytest.approx(((11_000_000.0 / 10_000_000.0) ** (1.0 / years) - 1.0) * 100.0)
    assert res_base["advance_hurdles_met"] is False  # Base tier must never pass advance hurdle
    assert res_stress["traded_weeks"] == 10


def test_rwa_apy_to_apr_conversion_and_causality_including_same_day():
    # Verify APY -> daily conversion is strictly smaller than linear APY/365
    recs = [{"timestamp": "2025-01-01T23:00:00Z", "apyBase": 20.0}]
    d_apy, apr_eq = _daily_series(recs, "apyBase", is_apy=True)
    d_lin, _ = _daily_series(recs, "apyBase", is_apy=False)
    assert d_apy.iloc[0] == pytest.approx(np.expm1(np.log1p(0.20) / 365.0))
    assert d_apy.iloc[0] < d_lin.iloc[0]
    assert apr_eq.iloc[0] == pytest.approx(365.0 * d_apy.iloc[0])

    idx = pd.date_range("2025-01-01", periods=30, freq="D", tz="UTC")
    col = pd.Series(0.04 / 365.0, index=idx)
    bor = pd.Series(0.03 / 365.0, index=idx)
    tgt = pd.Series(0.08 / 365.0, index=idx)
    sim = simulate_spread_strategy(
        col, bor, tgt,
        leverage_mult=0.50, entry_hurdle_apr=0.01,
        entry_cost_rate=0.0005, exit_cost_rate=0.0005,
        is_loop=False, always_on=False,
    )
    assert not sim["active"].iloc[:7].any()
    assert sim["active"].iloc[7:].all()
    # Entry on day 7 + terminal unwind on day 29 = 2 switches
    assert int(sim["switch"].sum()) == 2
    assert sim["switch"].iloc[7] == 1
    assert sim["switch"].iloc[29] == 1

    # Strict same-day causality: mutating day 20 target rate to -50% MUST NOT alter active[20] or switch[20]!
    tgt_mut = tgt.copy()
    tgt_mut.iloc[20:] = -0.50 / 365.0
    sim_mut = simulate_spread_strategy(
        col, bor, tgt_mut,
        leverage_mult=0.50, entry_hurdle_apr=0.01,
        entry_cost_rate=0.0005, exit_cost_rate=0.0005,
        is_loop=False, always_on=False,
    )
    pd.testing.assert_frame_equal(sim.iloc[:20], sim_mut.iloc[:20])
    assert sim_mut["active"].iloc[20] == sim["active"].iloc[20]
    assert sim_mut["switch"].iloc[20] == sim["switch"].iloc[20]


def test_rwa_asymmetric_fees_and_missing_calendar_days():
    idx = pd.date_range("2025-01-01", periods=20, freq="D", tz="UTC")
    # Zero rates so fee math is exact to the dollar
    col = pd.Series(0.0, index=idx)
    bor = pd.Series(0.0, index=idx)
    # Drop 2 missing days in the middle of borrow series (like Compound 2025-07-28..29)
    bor_gapped = bor.drop([idx[10], idx[11]])
    sim = simulate_spread_strategy(
        col, bor_gapped, col,
        leverage_mult=2.0, entry_hurdle_apr=0.005,
        entry_cost_rate=0.0004, exit_cost_rate=0.0003,
        is_loop=True, always_on=True,
    )
    # Calendar length MUST remain 20 (zero silent missing-day drops!)
    assert len(sim) == 20
    assert int(sim["rate_missing"].sum()) == 2
    # Entry on day 0: 4bp * $20M + $50 = $8,050; terminal exit on day 19: 3bp * $20M + $50 = $6,050
    assert sim["r_strategy"].iloc[0] == pytest.approx(-8_050.0 / 10_000_000.0)
    nav_after_entry = 10_000_000.0 - 8_050.0
    assert sim["r_strategy"].iloc[-1] == pytest.approx(-6_050.0 / nav_after_entry)
    assert sim["turnover_usd"].sum() == pytest.approx(40_000_000.0)
