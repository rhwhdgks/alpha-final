"""Regression and causality guardrails for the exploratory FOMC BTC event study."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.fomc_event import (
    MIN, benchmark, probe, side_prices, summarize,
)
from finda_perp.experiments.fomc_protocol import (
    FEE, NAV, SLICES, START, STOP, STRESS, TARGET, schedule,
)


def _synthetic_window(entry, exit_at, *, ref_close=100_000.0, buy_vwap=100_100.0,
                      sell_vwap=101_100.0, buy_vol=10.0, sell_vol=10.0,
                      funding_rates=(0.0001, 0.0001, 0.0001), mark_price=100_500.0):
    decision = entry - 5 * MIN
    ref_time = decision - 2 * MIN
    end = exit_at + SLICES * MIN
    idx = pd.date_range(ref_time, end, freq="min", inclusive="left")
    bars = pd.DataFrame({
        "close": ref_close,
        "low": ref_close * 0.99,
        "volume": buy_vol + sell_vol,
        "quote_volume": buy_vol * buy_vwap + sell_vol * sell_vwap,
        "taker_buy_volume": buy_vol,
        "taker_buy_quote_volume": buy_vol * buy_vwap,
    }, index=idx)
    f_times = pd.date_range(entry.ceil("8h"), exit_at, freq="8h") + pd.Timedelta(milliseconds=12)
    funding = pd.DataFrame({
        "fundingRate": list(funding_rates),
        "funding_mark_price": [mark_price] * len(f_times),
    }, index=f_times)
    return bars, funding


def test_schedule_handles_ny_dst_transitions_and_placebo_week():
    # 2024-11-07 is EST (UTC-5 -> 18:50Z), while 7 days earlier 2024-10-31 is EDT (UTC-4 -> 17:50Z).
    ev_in, ev_out = schedule("2024-11-07", placebo=False)
    assert ev_in == pd.Timestamp("2024-11-06 18:50:00Z")
    assert ev_out == pd.Timestamp("2024-11-07 18:50:00Z")
    pl_in, pl_out = schedule("2024-11-07", placebo=True)
    assert pl_in == pd.Timestamp("2024-10-30 17:50:00Z")
    assert pl_out == pd.Timestamp("2024-10-31 17:50:00Z")

    # 2025-03-19 is EDT (UTC-4 -> 17:50Z), placebo 2025-03-12 is also EDT after Mar 9 DST jump.
    s_in, s_out = schedule("2025-03-19", placebo=False)
    assert s_in == pd.Timestamp("2025-03-18 17:50:00Z")
    assert s_out == pd.Timestamp("2025-03-19 17:50:00Z")


def test_probe_sizing_is_strictly_causal_and_funding_sign_matches_long():
    entry, exit_at = schedule("2025-07-30")
    bars, funding = _synthetic_window(
        entry, exit_at,
        ref_close=100_000.0, buy_vwap=100_000.0, sell_vwap=101_000.0,
        buy_vol=5.0, sell_vol=4.0,
        funding_rates=(0.0002, -0.0001, 0.0003), mark_price=100_500.0,
    )
    res = probe(bars, funding, entry, exit_at)
    # TARGET = $1,000,000, ref_close = 100,000 -> 2.000 BTC per slice -> 10.0 BTC total.
    assert res["qty"] == pytest.approx(10.0)
    # Positive net funding rate (+0.0004) means long PAYS.
    expected_funding = -10.0 * (0.0002 - 0.0001 + 0.0003) * 100_500.0
    expected_gross = 10.0 * (101_000.0 - 100_000.0)
    expected_traded = 10.0 * (100_000.0 + 101_000.0)
    assert res["funding"] == pytest.approx(expected_funding)
    assert res["gross"] == pytest.approx(expected_gross)
    assert res["fees"] == pytest.approx(FEE * expected_traded)
    assert res["net"] == pytest.approx(expected_gross + expected_funding - FEE * expected_traded)
    assert res["stressed"] == pytest.approx(res["net"] - STRESS * expected_traded)
    assert res["max_side_fraction"] == pytest.approx(2.0 / 4.0)

    # Mutating the 13:44 bar (between reference 13:43 and decision 13:45) must NOT change qty.
    bars_mut = bars.copy()
    bars_mut.loc[entry - 6 * MIN, "close"] = 250_000.0
    res_mut = probe(bars_mut, funding, entry, exit_at)
    assert res_mut["qty"] == res["qty"]
    assert res_mut["reference"] == res["reference"]


def test_probe_and_side_prices_reject_missing_minutes_impossible_volumes_and_zero_qty():
    entry, exit_at = schedule("2025-07-30")
    bars, funding = _synthetic_window(entry, exit_at)

    # Missing execution minute -> ValueError
    with pytest.raises(ValueError, match="Incomplete price history"):
        probe(bars.drop(entry + MIN), funding, entry, exit_at)

    # Impossible taker_buy_volume > volume -> ValueError
    bad_vol = bars.copy()
    bad_vol.loc[entry, "taker_buy_volume"] = bad_vol.loc[entry, "volume"] + 1.0
    with pytest.raises(ValueError, match="Impossible taker-buy volume"):
        side_prices(bad_vol.loc[entry:entry + (SLICES - 1) * MIN], True)

    # Reference price so high that floor(TARGET / ref / 5 * 1000) / 1000 == 0 -> ValueError
    huge_ref = bars.copy()
    huge_ref.loc[entry - 7 * MIN, "close"] = 3e8
    with pytest.raises(ValueError, match="positive"):
        probe(huge_ref, funding, entry, exit_at)

    # Missing one of the 3 funding settlements -> ValueError
    with pytest.raises(ValueError, match="three complete settlements"):
        probe(bars, funding.iloc[:2], entry, exit_at)


def test_benchmark_validates_buffer_nav_and_gap_identity():
    base = pd.DataFrame([dict(
        window="usyc_launch", token="USYC",
        external_custody_bp=25, haircut_pct=2,
        start_utc=START, end_exclusive_utc=STOP,
        buffer_pct=5.0, initial_nav_usd=NAV,
        passive_cum_pct=4.312, waiting_cum_pct=3.778, preparation_cost_pp=0.534,
    )])
    assert benchmark(base) == pytest.approx(53_400.0)

    # Wrong cash buffer must fail even if passive/waiting/preparation_cost_pp are internally consistent.
    with pytest.raises(ValueError, match="5% cash buffer"):
        benchmark(base.assign(buffer_pct=10.0))

    # Missing required metadata columns must fail.
    with pytest.raises(ValueError, match="buffer_pct"):
        benchmark(base.drop(columns=["buffer_pct"]))

    # Inconsistent gap must fail.
    with pytest.raises(ValueError, match="Inconsistent benchmark gap"):
        benchmark(base.assign(preparation_cost_pp=0.100))


def test_summarize_only_advances_on_stressed_hurdles_and_excludes_pre_start_placebo():
    rows = pd.DataFrame([
        # Event inside START..STOP, but placebo is BEFORE START -> excluded from paired stats, kept in P&L.
        dict(entry=START + pd.Timedelta(days=4), end=START + pd.Timedelta(days=5),
             placebo_entry=START - pd.Timedelta(days=3),
             gross=40_000.0, funding=0.0, net=39_000.0, stressed=38_000.0,
             placebo_net=100_000.0, placebo_stressed=99_000.0),
        dict(entry=START + pd.Timedelta(days=30), end=START + pd.Timedelta(days=31),
             placebo_entry=START + pd.Timedelta(days=23),
             gross=25_000.0, funding=0.0, net=24_000.0, stressed=14_000.0,
             placebo_net=5_000.0, placebo_stressed=4_000.0),
        dict(entry=START + pd.Timedelta(days=60), end=START + pd.Timedelta(days=61),
             placebo_entry=START + pd.Timedelta(days=53),
             gross=25_000.0, funding=0.0, net=24_000.0, stressed=14_000.0,
             placebo_net=5_000.0, placebo_stressed=4_000.0),
    ])
    # Gap = 40,000:
    # - net: sum=87k, ex_best=87k-39k-40k = +8k > 0, paired_delta = (48k-10k)=+38k > 0 -> hurdles met, advance=False
    # - stressed: sum=66k, ex_best=66k-38k-40k = -12k < 0 -> hurdles NOT met, advance=False
    stats = summarize(rows, gap=40_000.0).set_index("scenario")
    assert stats.loc["net", "events"] == 3
    assert stats.loc["net", "pairs"] == 2
    assert bool(stats.loc["net", "passes_scenario_hurdles"]) is True
    assert bool(stats.loc["net", "advance"]) is False
    assert bool(stats.loc["stressed", "passes_scenario_hurdles"]) is False
    assert bool(stats.loc["stressed", "advance"]) is False

    # With gap = 20,000, stressed also passes (66k - 38k - 20k = +8k > 0) -> stressed.advance is True.
    stats_pass = summarize(rows, gap=20_000.0).set_index("scenario")
    assert bool(stats_pass.loc["net", "advance"]) is False
    assert bool(stats_pass.loc["stressed", "advance"]) is True
