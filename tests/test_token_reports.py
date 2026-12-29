"""UTC reporting, oracle identity and collateral comparison guardrails."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.collateral.token_reports import _buidl, _usyc, hourly_returns
from finda_perp.experiments.crypto_token_carry import custodian_hourly, waiting_comparison, waiting_nav
from finda_perp.strategies.net_carry import CUSTODY_H


def test_price_report_is_a_single_mark_change_after_publication():
    # A weekend and a February release. No income is backdated over the gap.
    publication = pd.to_datetime(["2026-02-06 12:13:33Z", "2026-02-09 12:35:00Z",
                                  "2026-02-10 12:18:00Z"])
    raw = [10**18, 1000300000000000010, 1000400000000000010]
    new = pd.DataFrame(dict(seq=[1, 2, 3], published=publication, raw=raw))
    old = new.assign(raw=new.raw // 10**10, seq=new.seq + 290)
    events = _usyc(new, old)
    hours = pd.date_range("2026-02-07", "2026-02-10 23:00", tz="UTC", freq="h")
    rates = hourly_returns(events, hours)
    assert rates.loc[:"2026-02-09 11:00"].eq(0).all()
    assert rates.loc["2026-02-09 12:00"] == pytest.approx(0.0003)
    assert rates.ne(0).sum() == 2
    assert (1 + rates).prod() == pytest.approx(raw[-1] / raw[0])
    altered = _usyc(new.assign(raw=[*raw[:2], 10**18]), old.assign(raw=[10**8, 100030000, 10**8]))
    pd.testing.assert_series_equal(rates.iloc[:-12], hourly_returns(altered, hours).iloc[:-12])
    with pytest.raises(ValueError, match="missing rounds"):
        _usyc(new.iloc[[0, 2]], old.iloc[[0, 2]])
    with pytest.raises(ValueError, match="prices disagree"):
        _usyc(new, old.assign(raw=old.raw + 1))


def test_bny_valuation_dates_and_repeat_publications():
    # UTC date alone would collapse Monday's delayed release and Tuesday's distribution.
    published = pd.to_datetime(["2025-11-18 01:21Z", "2025-11-18 23:13Z", "2025-11-18 23:52Z"])
    dates = pd.to_datetime(["2025-11-17 05:00Z", "2025-11-18 05:00Z", "2025-11-18 05:00Z"])
    dist = pd.DataFrame(dict(tx=["a", "b", "c"], block=[1, 2, 3], log_index=[3, 4, 7],
                             published=published, raw=[95000, 95100, 95100]))
    values = dist.assign(raw=[int(ts.timestamp()) for ts in dates])
    hours = pd.date_range("2025-11-18", periods=24, tz="UTC", freq="h")
    rate = hourly_returns(_buidl(dist, values), hours)
    assert rate.ne(0).sum() == 2
    assert (1 + rate).prod() == pytest.approx(1.000095 * 1.0000951)
    with pytest.raises(ValueError, match="conflicting"):
        _buidl(dist.assign(raw=[95000, 95100, 95101]), values)
    with pytest.raises(ValueError, match="Missing"):
        _buidl(dist, values.iloc[:2])


def test_report_gaps_and_external_cost_units():
    clock = pd.date_range("2025-07-25", periods=24, tz="UTC", freq="h")
    prices = pd.DataFrame(dict(published=[clock[0]], return_rate=[np.nan]))
    with pytest.raises(ValueError, match="invalid report"):
        hourly_returns(prices, clock)
    with pytest.raises(ValueError, match="consecutive"):
        hourly_returns(prices, clock.delete(2))
    assert custodian_hourly(0) == 0
    assert custodian_hourly(25) == pytest.approx(CUSTODY_H, abs=1e-15)


def test_trading_can_beat_waiting_but_miss_full_token_ownership():
    index = pd.date_range("2025-07-25", periods=2, tz="UTC", freq="h")
    strategy, passive, buffered, waiting = [
        pd.Series([1., end], index=index) for end in (1.040, 1.043, 1.041, 1.038)
    ]
    result = waiting_comparison(strategy, passive, buffered, waiting)
    assert result["buffer_cost_pp"] == pytest.approx(0.2)
    assert result["custody_cost_pp"] == pytest.approx(0.3)
    assert result["preparation_cost_pp"] == pytest.approx(0.5)
    assert result["oes_vs_waiting_pp"] == pytest.approx(0.2)
    assert result["oes_vs_passive_pp"] == pytest.approx(-0.3)
    assert waiting_comparison(waiting, passive, buffered, waiting)["oes_vs_waiting_pp"] == 0
    with pytest.raises(ValueError, match="horizons"):
        waiting_comparison(strategy, passive, buffered, waiting.shift(freq="h"))


def test_publication_changes_closing_wealth_but_not_same_hour_orders():
    from finda_perp.experiments.crypto_conference_validation import prepare_tiered_krestenko_schedules
    from finda_perp.experiments.crypto_dynamic_collateral import prepare_crypto_context
    from finda_perp.experiments.crypto_net_carry import replay
    from finda_perp.experiments.crypto_simple_carry import carry_panels

    start = pd.Timestamp("2025-07-25 00:00Z")
    end = pd.Timestamp("2025-07-28 23:00Z")
    ctx = prepare_crypto_context(start=start, end=end)
    panels = carry_panels(ctx, prepare_tiered_krestenko_schedules(ctx), start, end)
    clock = ctx["wire"].index
    flat, orders = replay(panels, pd.Series(0., index=clock), ctx["wire"], custody_h=0)
    # Inject a report 20 minutes AFTER a filled order.
    hour = orders.loc[orders.kind.eq("enter"), "fill_ts"].min()
    news = pd.DataFrame(dict(published=[hour + pd.Timedelta(minutes=20)], return_rate=[0.0001]))
    paid, changed = replay(panels, hourly_returns(news, clock), ctx["wire"], custody_h=0)
    # Only the 95% invested balance earns the one posted return. The control
    # must not change the active strategy's signals or trade the cash reserve.
    waiting = waiting_nav(panels, hourly_returns(news, clock), ctx["wire"], 0)
    np.testing.assert_allclose(waiting, 1 + 0.95 * hourly_returns(news, clock).cumsum(), atol=1e-12, rtol=0)
    assert any(panel.enter.any() for panel in panels.values())
    pd.testing.assert_frame_equal(orders.loc[orders.fill_ts <= hour], changed.loc[changed.fill_ts <= hour])
    pd.testing.assert_frame_equal(flat.loc[flat.index < hour], paid.loc[paid.index < hour])
    cols = ["margin_accrual_base", "idle_accrual_base", "liquidations", "crypto_short", "fees"]
    pd.testing.assert_series_equal(flat.loc[hour, cols], paid.loc[hour, cols])
    owed = 0.0001 * (flat.at[hour, "idle_accrual_base"] + flat.at[hour, "margin_accrual_base"])
    assert owed > 0
    assert paid.at[hour, "nav"] - flat.at[hour, "nav"] == pytest.approx(owed)


def test_cached_reports_reconcile_periods_and_no_opening_windfall():
    from finda_perp.collateral.token_reports import CACHE, COMMON, FEEDS, START, STOP, load_reports

    if not all((CACHE / f"{name}.json").is_file() for name in FEEDS):
        pytest.skip("Requires the local Ethereum report cache")
    feeds, sources = load_reports()
    assert set(sources.name) == set(FEEDS)
    for name, start, count in [("USYC", START, 318), ("USYC", COMMON, 240), ("BUIDL", COMMON, 239)]:
        events = feeds[name]
        clock = pd.date_range(start, STOP, freq="h", inclusive="left")
        returns = hourly_returns(events, clock)
        assert returns.ne(0).sum() == count
        if name == "USYC":
            initial = events.loc[events.published < start, "value"].iloc[-1]
            expected = events.value.iloc[-1] / initial
        else:
            assert events.date.is_unique
            expected = (1 + events.loc[events.published >= start, "raw"] / 1e9).prod()
        np.testing.assert_allclose((1 + returns).prod(), expected, rtol=0, atol=1e-12)


def test_hourly_returns_enforces_utc_alignment_handles_dst_and_weekend_windows():
    # Non-on-the-hour UTC clock must be rejected instead of silently dropping reports to 0.
    half_hour = pd.date_range("2025-07-25 00:30Z", periods=24, freq="h")
    sample = pd.DataFrame(dict(published=[pd.Timestamp("2025-07-25 12:15Z")], return_rate=[0.0002]))
    with pytest.raises(ValueError, match="aligned"):
        hourly_returns(sample, half_hour)

    # Fall-back DST America/New_York timestamp at 01:30 EDT (05:30Z) must convert to UTC before floor.
    ny_ts = pd.Timestamp("2025-11-02 05:30:00Z").tz_convert("America/New_York")
    dst_clock = pd.date_range("2025-11-02 00:00Z", periods=12, freq="h")
    dst_rates = hourly_returns(pd.DataFrame(dict(published=[ny_ts], return_rate=[0.00015])), dst_clock)
    assert dst_rates.loc["2025-11-02 05:00Z"] == pytest.approx(0.00015)
    assert dst_rates.ne(0).sum() == 1

    # Weekend-only window with no publications inside the window returns all zeros cleanly.
    weekend = pd.date_range("2025-07-26 00:00Z", periods=48, freq="h")
    assert hourly_returns(sample, weekend).eq(0.0).all()


def test_zero_exposure_funding_attribution_and_intraday_liq_haircut_accrual():
    from finda_perp.experiments.crypto_conference_validation import _funding_attribution, _summarize_onledger_run
    from finda_perp.strategies.common_capital import simulate_common_capital

    # 1. Zero-exposure funding attribution should return NaN APRs rather than raising.
    idx = pd.date_range("2025-07-25 00:00Z", periods=24, freq="h")
    tok = pd.Series(0.0001, index=idx)
    book = pd.DataFrame({
        "nav": (1.0 + tok).cumprod(),
        "crypto_short": 0.0,
        "funding": 0.0,
        "fees": 0.0,
        "idle_yield": tok * (1.0 + tok).cumprod().shift(fill_value=1.0),
        "margin_yield": 0.0,
    }, index=idx)
    attr = _funding_attribution(
        book, tok, "Main", "simple_carry", "Krestenko", 1e7, allow_zero_exposure=True,
    )
    assert np.isnan(attr["held_funding_apr_pct"])
    assert np.isnan(attr["breakeven_funding_apr_pct"])

    # 2. _summarize_onledger_run MDD includes initial NAV=1.0 when first observed NAV < 1.0.
    book_dip = book.assign(
        nav=[0.99] + [1.01] * (len(idx) - 1),
        margin=0.0,
        end_underfunded_target_margin=0.0,
        rejections=0,
        margin_shortfall=0.0,
        missing_price_emerg_deferrals=0,
    )
    empty_ords = pd.DataFrame(columns=["decision_ts", "fill_ts", "symbol", "kind", "qty", "spot_price", "perp_price", "old_qty", "new_qty"])
    summ = _summarize_onledger_run(book_dip, empty_ords, None, len(idx) / 8760.0, 0.0, "Main", "test")
    assert summ["mdd_onledger10m_pct"] == pytest.approx(-1.0)

    # 3. Haircut reserve returned during an intrabar high liquidation must be included in idle_accrual_base.
    t_idx = pd.date_range("2025-07-25 00:00Z", periods=5, freq="h")
    panel = pd.DataFrame({
        "spot": 100.0,
        "spot_value": 100.0,
        "perp": 100.0,
        "mark": 100.0,
        "mark_open": 100.0,
        "mark_high": [100.0, 100.0, 200.0, 100.0, 100.0],  # Spike on hour 2 triggers intrabar liquidation
        "funding_cash_per_short_unit": 0.0,
        "enter": [True, True, False, False, False],
        "exit": False,
        "trade": True,
        "rebalance": False,
        "leverage": 4.0,
        "mmr": 0.01,
        "spot_fee": 0.0,
        "perp_fee": 0.0,
        "dividend_per_unit": 0.0,
        "rf_h": 0.0,
    }, index=t_idx)
    rates = pd.Series([0.0, 0.0, 0.01, 0.0, 0.0], index=t_idx)
    wire = pd.Series(True, index=t_idx)
    bk, _ = simulate_common_capital(
        {"BTC": panel}, set(), rates, wire,
        buffer=0.05, cap=0.25, margin_haircut=0.05, margin_yield_on=True,
    )
    assert int(bk.loc[t_idx[2], "liquidations"]) == 1
    # After intrabar liquidation, idle_accrual_base includes the returned haircut reserve:
    # exact total token = hour-1 end token (0.70) + returned haircut_lock (~0.002604).
    assert bk.loc[t_idx[2], "idle_accrual_base"] > bk.loc[t_idx[1], "token"]
    assert bk.loc[t_idx[2], "idle_yield"] == pytest.approx(bk.loc[t_idx[2], "idle_accrual_base"] * 0.01)


def test_post_stop_conflicting_bny_log_does_not_invalidate_completed_sample(tmp_path):
    import json
    import shutil
    from finda_perp.collateral.token_reports import CACHE, FEEDS, LAST_BLOCK, STOP, load_reports

    if not all((CACHE / f"{name}.json").is_file() for name in FEEDS):
        pytest.skip("Requires the local Ethereum report cache")
    for name in FEEDS:
        shutil.copy(CACHE / f"{name}.json", tmp_path / f"{name}.json")
    # Inject two conflicting BNY distributions AFTER STOP but inside LAST_BLOCK for the same valuation date.
    dist_path = tmp_path / "buidl_distribution.json"
    val_path = tmp_path / "buidl_valuation.json"
    dist_payload = json.loads(dist_path.read_text())
    val_payload = json.loads(val_path.read_text())
    after_stop_ts = int((STOP + pd.Timedelta(days=2)).timestamp())
    val_day_ts = int((STOP + pd.Timedelta(days=2)).normalize().timestamp())
    for idx_i, raw_val in enumerate((100_000, 100_001)):
        tx = f"0x{'ab' * 31}{idx_i:02x}"
        blk = hex(LAST_BLOCK - 10 + idx_i)
        d_rec = dict(dist_payload["result"][-1])
        d_rec.update(blockNumber=blk, logIndex=hex(1), transactionHash=tx,
                     timeStamp=hex(after_stop_ts + idx_i), data=f"0x{raw_val:064x}")
        v_rec = dict(val_payload["result"][-1])
        v_rec.update(blockNumber=blk, logIndex=hex(2), transactionHash=tx,
                     timeStamp=hex(after_stop_ts + idx_i), data=f"0x{val_day_ts:064x}")
        dist_payload["result"].append(d_rec)
        val_payload["result"].append(v_rec)
    dist_path.write_text(json.dumps(dist_payload))
    val_path.write_text(json.dumps(val_payload))
    feeds, _ = load_reports(cache=tmp_path)
    assert len(feeds["BUIDL"]) == 240  # Unchanged completed sample despite post-STOP conflict
