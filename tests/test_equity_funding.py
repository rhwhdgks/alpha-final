from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments import equity_funding as ef

START = ef.START


def build(days):
    index = pd.date_range(START, START+days*ef.DAY, freq="8h", inclusive="left")
    return pd.DataFrame(dict(stamp=index+timedelta(milliseconds=1), nominal=index,
                             rateType="Regular", mark=100., cash=.01, rate_bp=1.))


def test_forecast_zero_interest_damper_cap_and_prefix_missing():
    p = np.full((3, 480), .0004)
    p[0, 2] = np.nan
    p[1, :2] = [.0008, .0011]
    p[2, :2] = [-.05, .08]
    pred = ef.forecast_bp(p)
    np.testing.assert_allclose(pred[:, 0], [0, 3, -200])
    assert pred[1, 1] == pytest.approx(5)
    assert pred[2, 1] == 200
    assert np.isnan(pred[0, 2:]).all()


def test_first_signal_and_recheck_precede_event():
    minutes = pd.date_range(START, periods=480, freq="min")
    p = pd.Series(0., index=minutes)
    p.iloc[0] = .005
    mark = pd.Series(100., index=minutes)
    data = build(1)
    data.loc[1, ["rate_bp", "mark", "cash"]] = [50., 120., .6]
    row = ef.single_screen("AAPL", START, START+2*ef.H8, data, p, mark)[0]
    assert row["decision"] == START + timedelta(seconds=61)
    assert row["arrival"] == START + timedelta(seconds=121.1)
    assert row["hit"] and not row["recheck"] and not row["passed"]
    assert row["target_cash_bp"] == pytest.approx(60.)
    assert row["exit_probe"] == row["target_time"]+ef.MINUTE
    data.loc[1, ["rate_bp", "cash"]] = [-10., -.12]
    p.iloc[2:] = .02
    updated = ef.single_screen("AAPL", START, START+2*ef.H8, data, p, mark)[0]
    for col in ("decision", "forecast_bp", "recheck_bp", "hit", "recheck"):
        assert row[col] == updated[col]


def test_irregular_cash_is_not_the_scheduled_target():
    data = build(1)
    extra = data.iloc[[0]].copy()
    extra[["stamp", "nominal"]] += timedelta(hours=4)
    extra["cash"] = 1.
    special = data.iloc[[1]].copy()
    special["stamp"] += ef.SECOND_TD
    special["rateType"], special["cash"] = "Special", -.1
    data = pd.concat([data, extra, special]).sort_values("stamp")
    p = pd.Series(.01, index=pd.date_range(START, periods=480, freq="min"))
    row = ef.single_screen("NVDA", START, START+2*ef.H8, data, p, 100+0*p)[0]
    assert not row["standard"] and not row["passed"]
    assert row["first_cash_bp"] == 100
    assert row["target_cash_bp"] == 1
    assert row["all_regular_bp"] == 101
    assert row["special_bp"] == -10


def test_weekly_and_continuous_hold_ignore_special_in_signal():
    events = build(15)
    extra = events.iloc[[25]].copy()
    extra[["stamp", "nominal"]] += timedelta(hours=1)
    special = extra.copy()
    special["rateType"] = "Special"
    special["cash"] = -1.
    events = pd.concat([events, extra, special]).sort_values("stamp")
    rows = ef.weekly_screen("NVDA", START, START+15*ef.DAY, events)
    assert len(rows) == 2
    r = rows[0]
    assert r["prior_end"] < r["decision"] < r["arrival"] < r["first"]
    assert r["event_21"] < r["last"] < r["end"]
    assert r["forecast_bp"] == 21
    assert r["cash_21_bp"] == pytest.approx(21)
    assert r["all_regular_bp"] == pytest.approx(22)
    assert r["special_bp"] == -100
    hold = ef.holding("NVDA", START, START+15*ef.DAY, events)[0]
    assert hold["regular_count"] == 45 and hold["special_count"] == 1
    assert hold["regular_bp"] == pytest.approx(45)
    assert hold["special_bp"] == -100


def test_replicate_on_different_dates_and_never_select_smaller_size():
    later = ef.LATER
    rows = [dict(size=size, decision=d, passed=size < 2e6, hit=True)
            for size in ef.SIZES for d in (START, later)]
    assert not ef.replication(pd.DataFrame(rows)).advance.any()
    assert ef.replication(pd.DataFrame(rows).assign(passed=True)).advance.tolist() == [True, False]


def test_capacity_requires_same_shares_at_all_three_instants(monkeypatch):
    def book(venue, symbol, day, points):
        b = np.zeros((len(points), 25, 4))
        b[:, 0, 2] = 101.
        b[:, 0, 3] = 19800.
        b[121, 0, 2:] = [200., 10000.]
        return b, np.column_stack([points, points])
    monkeypatch.setattr(ef, "snapshots", book)
    r = ef.capacity("AAPL", START)[0]
    assert r["initial"] == r["all_three"]+1
    assert r["cme_book"] == "not_observed"
