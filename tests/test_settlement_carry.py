from datetime import timedelta
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.crypto_settlement_carry import score
from finda_perp.experiments.funding_premium import read_month
from finda_perp.strategies.net_carry import CUSTODY_H, apply_signals
from finda_perp.strategies.settlement_carry import (
    HOUR, premium_forecast, realized_rates, settlement_rule,
)


def example():
    clock = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    minutes = pd.Series(.002, index=pd.date_range(clock[0], periods=48 * 60, freq="min"))
    p = pd.DataFrame(dict(
        decision_ts=clock - timedelta(milliseconds=1), terminal_close_valid=True,
        decision_spot=100., decision_perp=100., decision_mark=100., leverage=2.,
        qvol_prev=2e6, vol_1h_prev=0., spot_fee=.000225, perp_fee=.000018,
        funding_events=[((15, .0001, 100.),) if t.hour % 8 == 0 else () for t in clock],
    ), index=clock)
    return p, minutes, pd.Series(.000004, index=clock)


def test_premium_uses_only_first_420_minutes_and_increasing_weights():
    _, m, _ = example()
    m.iloc[:420] = np.arange(420) * 1e-5
    out = premium_forecast(m)
    repeated = np.repeat(m.iloc[:420].to_numpy(), 12)
    expected = np.average(repeated, weights=np.arange(1, len(repeated)+1))
    assert out.premium.iloc[0] == pytest.approx(expected)
    assert out.available_at.iloc[0] == pd.Timestamp("2025-01-01 06:59:59.999Z")
    m.iloc[420:480] = np.nan
    pd.testing.assert_frame_equal(out, premium_forecast(m))


@pytest.mark.parametrize("premium,expected", [(0., .0001), (.0004, .0001), (.002, .0015), (-.002, -.0015)])
def test_clamp_is_a_single_payment_not_an_annual_rate(premium, expected):
    _, m, _ = example()
    m[:] = premium
    np.testing.assert_allclose(premium_forecast(m).predicted_rate, expected, atol=1e-14)


def test_three_daily_fills_and_eight_hour_forgone_interest():
    p, m, token = example()
    f = premium_forecast(m)
    d = settlement_rule(p, f, token, "premium")
    assert d.index.hour.tolist() == [7, 15, 23, 7, 15]
    assert (d.target == d.index + HOUR).all()
    assert d.enter_raw.all() and not d.exit_raw.any()
    assert not settlement_rule(p, f, token, "last").enter_raw.any()
    a = (1 + token.iloc[0])**8 - 1
    b = (1 + token.iloc[0] - CUSTODY_H)**8 - 1
    assert d.opportunity.iloc[0] == pytest.approx(a + .5 / .98 * (a-b))
    allowed = pd.Series(True, index=p.index)
    allowed.iloc[7] = False
    apply_signals(p, d, allowed)
    assert p.enter.sum() == 4 and p.exit.iloc[7]
    assert not p.enter.iloc[-1]  # no trade beyond the reporting period


def test_target_funding_and_unfinished_premium_cannot_change_open_signal():
    p, m, token = example()
    d = settlement_rule(p, premium_forecast(m), token, "premium")
    m.iloc[420:] = -.005
    p.at[p.index[8], "funding_events"] = ((0, -.01, 88.),)
    altered = settlement_rule(p, premium_forecast(m), token, "premium")
    pd.testing.assert_series_equal(d.iloc[0], altered.iloc[0])
    assert altered.last_rate.iloc[1] == -.01
    assert realized_rates(altered, p).iloc[0] == -.01
    assert altered.exit_raw.iloc[1]


def test_incomplete_or_observed_short_cycle_does_not_open():
    p, m, token = example()
    m.iloc[100] = np.nan
    p.at[p.index[12], "funding_events"] = ((1, .02, 100.),)
    for name in ("premium", "last"):
        d = settlement_rule(p, premium_forecast(m), token, name)
        assert d.rate.iloc[:2].isna().all() and d.exit_raw.iloc[:2].all()
        assert not d.enter_raw.iloc[:2].any()
        assert d.regular.tolist()[:3] == [True, False, True]


def test_missing_target_does_not_gate_signal_and_is_not_scored_as_zero():
    p, m, token = example()
    p.at[p.index[8], "funding_events"] = ()
    d = settlement_rule(p, premium_forecast(m), token, "premium")
    assert d.enter_raw.iloc[0] and not d.enter_raw.iloc[1]
    summary = score(d.assign(actual_rate=realized_rates(d, p), window="Main", symbol="BTC"))
    assert summary.n.eq(3).all() and summary.missing_targets.eq(1).all()
    assert summary[summary.model == "premium"].mae_bp.iloc[0] == pytest.approx(14.)


def test_unavailable_minute_rejected():
    p, m, token = example()
    f = premium_forecast(m)
    f["available_at"] = f.index
    with pytest.raises(ValueError, match="Unavailable"):
        settlement_rule(p, f, token, "premium")


@pytest.mark.parametrize("header", [True, False])
def test_archive_has_explicit_holes_and_no_interpolation(header):
    buffer = BytesIO()
    row = "1735689600000,0,0,0,0.001,0,1735689659999,0,12\n"
    if header:
        row = "open_time,open,high,low,close,volume,close_time,quote_volume,count\n" + row
    with ZipFile(buffer, "w") as z:
        z.writestr("sample.csv", row)
    m = read_month(buffer.getvalue(), pd.Timestamp("2025-01-01", tz="UTC"))
    assert m.iloc[0] == .001 and m.iloc[1:].isna().all()


def test_missing_prior_price_masks_a_signal_not_the_entire_study():
    p, m, token = example()
    p.at[p.index[6], "terminal_close_valid"] = False
    p.at[p.index[7], "decision_spot"] = np.nan
    d = settlement_rule(p, premium_forecast(m), token, "premium")
    assert not d.enter_raw.iloc[0] and not d.exit_raw.iloc[0]
    assert d.enter_raw.iloc[1]


def test_hindsight_diagnostics_do_not_mutate_inputs_or_count_missing_targets():
    from finda_perp.experiments.crypto_settlement_carry import audit_payments, cost_screen

    p, m, token = example()
    d = settlement_rule(p, premium_forecast(m), token, "premium")
    before = d.copy()
    p.at[p.index[16], "funding_events"] = ()
    audit = audit_payments(d, p)
    pd.testing.assert_frame_equal(d, before)
    assert audit.settled_at.iloc[0] == p.index[8] + timedelta(milliseconds=15)
    assert pd.isna(audit.settled_at.iloc[1])
    screen = cost_screen(audit.assign(window="Main", symbol="BTC")).iloc[0]
    assert screen.n == 5 and screen.hindsight_n == 4 and screen.above_full_cost == 5 and screen.hindsight_above_cost == 0


def test_watch_preserves_last_hour_and_never_reads_later_minutes_or_events():
    p, m, token = example()
    m.iloc[:] = np.random.default_rng(119).normal(.0002, .003, len(m))

    def scan():
        return settlement_rule(p, premium_forecast(m, watch=True), token, "premium", watch=True)

    fixed = settlement_rule(p, premium_forecast(m), token, "premium")
    d = scan()
    pd.testing.assert_frame_equal(d.loc[fixed.index], fixed)
    assert len(d) == 35 and d.target.nunique() == 5
    assert d.index.hour[:7].tolist() == list(range(1, 8))
    assert d.target.max() == p.index[40]
    assert (d.available_at == d.decision_ts).all()
    # A hole in hour four cannot invalidate the first three decisions.
    m.iloc[180] = np.nan
    p.at[p.index[3], "funding_events"] = ((0, -.04, 100.),)
    after = scan()
    pd.testing.assert_frame_equal(d.iloc[:3], after.iloc[:3])
    assert after.iloc[3:7].exit_raw.all() and not after.iloc[3:7].regular.any()
    pd.testing.assert_frame_equal(d.iloc[7:], after.iloc[7:])


def test_watch_can_reverse_before_payment_and_uses_each_prefix_weight():
    p, m, token = example()
    m.iloc[60:120] = -.005
    d = settlement_rule(p, premium_forecast(m, watch=True), token, "premium", watch=True)
    assert d.enter_raw.iloc[0] and d.exit_raw.iloc[1]
    for elapsed in range(1, 8):
        values = np.repeat(m.iloc[:elapsed * 60].to_numpy(), 12)
        assert d.premium.iloc[elapsed-1] == pytest.approx(
            np.average(values, weights=np.arange(1, len(values)+1)))


def test_monthly_dar_uses_adjacent_clean_cycles_and_never_bridges_missing_payments():
    from finda_perp.experiments.btc_funding_forecast import fit_dar_pairs
    from finda_perp.experiments.settlement_calibration import dar_month

    cutoff = pd.Timestamp("2025-01-01 00:00Z")
    slots = pd.date_range(end=cutoff, periods=541, freq="8h")
    values = np.sin(np.arange(len(slots)))
    raw = pd.DataFrame(dict(fundingTime_ms=slots.as_unit("ms").asi8 + 16, fundingRate=values/1e4))
    raw = raw.drop(5)
    raw.loc[541] = [slots[12].value // 1_000_000 + 7_200_000, .01]
    raw.loc[542] = [slots[0].value // 1_000_000 - 28_800_000 + 3, .0001]
    raw = raw.sort_values("fundingTime_ms")
    result = dar_month(raw, cutoff)
    # Slots 6 and 13 also have non-eight-hour incoming intervals. Their
    # outgoing pairs are excluded even though the next cycle looks normal.
    expected = np.delete(np.arange(539), [4, 5, 6, 11, 12, 13])
    assert result["pairs"] == 533
    assert result["phi"] == pytest.approx(fit_dar_pairs(values[expected], values[expected+1])[0])
    raw.loc[540, "fundingRate"] = 1.
    assert result == dar_month(raw, cutoff)
    raw.loc[13, "fundingRate"] = 1.
    assert result == dar_month(raw, cutoff)


def test_basis_fit_excludes_prices_on_or_after_month_and_raw_holes():
    from finda_perp.experiments.settlement_calibration import LOOKBACK, basis_month

    month = pd.Timestamp("2025-01-01 00:00Z")
    grid = pd.date_range(month - LOOKBACK, month + HOUR, freq="h")
    gap = np.random.default_rng(308).normal(0, .2, len(grid))
    h = pd.DataFrame(dict(spot_missing=False, perp_missing=False, S_close=100., S_open=101.,
                          F_close=100.+gap, F_open=101.+gap), index=grid)
    h.at[grid[45], "spot_missing"] = True
    before = basis_month({"BTC": h}, month)
    h.loc[month:, "F_open"] *= 100
    h.loc[grid[45], ["F_open", "F_close"]] = 0.
    assert before == basis_month({"BTC": h}, month)
    assert before["n_24"] == 4320 - 24 - 1 - 3


def test_plans_value_three_payments_only_once_and_drop_out_of_window_exits():
    from finda_perp.strategies.settlement_carry import HORIZONS, holding_plans

    p, m, token = example()
    m[:] = .0011  # 6bp for the first payment, 3bp then 1.5bp in expectation
    d = settlement_rule(p, premium_forecast(m, watch=True), token, "premium", watch=True)
    fit = pd.DataFrame([dict(month=p.index[0], last_event=p.index[0]-8*HOUR,
                             fit_cutoff=p.index[0]-timedelta(milliseconds=1), phi=.5,
                             **{f"intercept_{h}": 0. for h in HORIZONS},
                             **{f"slope_{h}": 0. for h in HORIZONS})])
    plans = holding_plans(d, p, token, fit)
    row = plans.iloc[0]
    assert row.horizon == 24 and row.enter_raw and not d.enter_raw.iloc[0]
    assert row.funding_8h == pytest.approx(.0006)
    assert row.funding_16h == pytest.approx(.0009)
    assert row.g == pytest.approx(.00105 - row.opportunity_24h)
    assert row.dar_rate == pytest.approx(.00005)
    assert plans.horizon.iloc[-1] == 8 and np.isnan(plans.g_16h.iloc[-1])
    assert ((plans.index + pd.to_timedelta(plans.horizon, unit="h")) <= p.index[-1]).all()
    fit["last_event"] = p.index[0]
    with pytest.raises(ValueError, match="unavailable"):
        holding_plans(d, p, token, fit)


def test_first_payment_excludes_early_exit_and_preserves_millisecond_ordering():
    from finda_perp.experiments.crypto_settlement_carry import entry_targets

    p, _, _ = example()
    idx = p.index
    opened = [idx[1], idx[9], idx[17]]
    target = [idx[8], idx[16], idx[24]]
    episodes = pd.DataFrame(dict(symbol="X", window="Main", opened=opened,
                                 closed=[idx[2], idx[16], idx[24]], reason="exit"))
    forecasts = pd.DataFrame(dict(symbol="X", window="Main", fill_ts=opened, target=target,
                                  settled_at=[idx[8], idx[16], idx[24]+timedelta(milliseconds=3)],
                                  actual_rate=.0001, lead_h=7))
    assert entry_targets(episodes, forecasts).at_payment.tolist() == [False, True, False]


def test_joint_entry_diagnostics_keep_control_horizon_and_fixed_unit_separate():
    from finda_perp.experiments.crypto_settlement_carry import audit_entry_plans, entry_targets

    p, _, _ = example()
    clock = p.index
    entries = pd.DataFrame(dict(window="Main", policy=["joint", "last"], symbol="BTC",
                                opened=clock[2], closed=clock[4], reason="exit"))
    forecasts = pd.DataFrame([dict(
        window="Main", symbol="BTC", fill_ts=clock[2], target=clock[8],
        settled_at=clock[8], actual_rate=.001, lead_h=6, horizon=16, last_horizon=8,
        funding_16h=.001, convergence_16h=.0003, one_way=.0004, opportunity_16h=.0001,
    )])
    episodes = entry_targets(entries, forecasts, [("Main", clock[0], clock[-1])])
    assert episodes.horizon.tolist() == [16, 8] and not episodes.at_payment.any()
    history = pd.DataFrame(dict(
        time=clock, spot_missing=False, perp_missing=False, S_open=100., F_open=101., S_close=100.,
        M_open=100., funding_mark=np.nan, has_funding=clock.hour % 8 == 0, fr=.001,
    ))
    history.at[16, "fr"] = -.0002
    history.at[18, "F_open"] = 100.5
    report = audit_entry_plans(episodes, forecasts, {"BTC": history})
    assert len(report) == 1 and report.exited_early.item()
    assert report.unit_funding.item() == pytest.approx(.0008)
    assert report.unit_convergence.item() == pytest.approx(.005)
    assert report.round_trip.item() == pytest.approx(.0008)
    history.at[18, "spot_missing"] = True
    assert audit_entry_plans(episodes, forecasts, {"BTC": history}).unit_convergence.isna().all()


def test_partial_final_cycle_does_not_send_a_data_exit_after_plans_expire():
    from finda_perp.experiments.crypto_settlement_carry import entry_targets
    from finda_perp.strategies.settlement_carry import HORIZONS, holding_plans

    p, m, token = example()
    p = p.iloc[:27]  # last hour 02:00, no eight-hour plan remains from 19:00
    clock = p.index
    m.iloc[18*60] = np.nan
    d = settlement_rule(p, premium_forecast(m, watch=True), token, "premium", watch=True)
    fit = pd.DataFrame([dict(month=clock[0], last_event=clock[0]-8*HOUR,
                             fit_cutoff=clock[0]-timedelta(milliseconds=1), phi=.8,
                             **{f"intercept_{h}": 0. for h in HORIZONS},
                             **{f"slope_{h}": 0. for h in HORIZONS})])
    plans = holding_plans(d, p, token, fit)
    assert d.at[clock[19], "exit_raw"]
    assert plans.loc[clock[19]:, ["enter_raw", "exit_raw"]].eq(False).all().all()
    episodes = pd.DataFrame([dict(window="Main", policy="joint", symbol="BTC",
                                  opened=clock[17], closed=clock[20], reason="exit")])
    forecast = pd.DataFrame([dict(
        window="Main", symbol="BTC", fill_ts=clock[17], target=clock[24],
        settled_at=clock[24], actual_rate=.001, lead_h=7, horizon=8, last_horizon=8,
    )])
    out = entry_targets(episodes, forecast, [("Main", clock[0], clock[-1])])
    assert out.at_plan_expiry.item() and not out.at_payment.item()
