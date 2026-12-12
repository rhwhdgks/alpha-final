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
    screen = cost_screen(audit.assign(window="Main")).iloc[0]
    assert screen.n == 4 and screen.above_full_cost == 4 and screen.hindsight_above_cost == 0
