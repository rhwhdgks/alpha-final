from datetime import timedelta
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.crypto_intraday import count_opportunities, prefixes, scan_month
from finda_perp.experiments.intraday_depth import price, reconstruct
from finda_perp.experiments.intraday_liquidity import asof_books, depth_at, flow_windows, sweep
from finda_perp.strategies.settlement_carry import HORIZONS, premium_forecast


START = pd.Timestamp("2025-01-01 00:00Z")
STEP = timedelta(minutes=1)


def test_prefix_matches_hourly_and_does_not_use_later_closes():
    rng = np.random.default_rng(101)
    m = pd.Series(rng.normal(.0001, .003, 960), index=pd.date_range(START, periods=960, freq="min"))
    old = premium_forecast(m, watch=True)
    before = prefixes(m)
    np.testing.assert_allclose(before.loc[old.index], old.predicted_rate, atol=1e-14)
    m.iloc[13] = np.nan
    after = prefixes(m)
    pd.testing.assert_series_equal(before.iloc[:13], after.iloc[:13])
    assert after.iloc[13:480].isna().all()
    pd.testing.assert_series_equal(before.iloc[480:], after.iloc[480:])


def panel():
    clock = pd.date_range(START, periods=32, freq="h")
    marks = pd.date_range(START, periods=480, freq="min")
    bars = pd.DataFrame(dict(decision_spot=100., decision_perp=100.1, decision_mark=100.,
                             high=100., low=100., quote_volume=2e6),
                        index=pd.date_range(START-60*STEP, periods=540, freq="min"))
    events = pd.DataFrame(dict(fundingTime_ms=clock[::8].as_unit("ms").asi8 + 40,
                               bar_time=clock[::8], fundingRate=.0001))
    schedule = pd.DataFrame(dict(leverage=2., spot_fee=.000225, perp_fee=.000018,
                                 decision_ts=clock-timedelta(milliseconds=1)), index=clock)
    fit = pd.DataFrame([dict(month=START, fit_cutoff=START-timedelta(milliseconds=1),
                             last_event=START-480*STEP, phi=.9,
                             **{f"intercept_{k}": 0. for k in HORIZONS},
                             **{f"slope_{k}": 0. for k in HORIZONS})])
    return dict(bars=bars, premium=pd.Series(.002, index=marks), events=events, hourly=schedule,
                token=pd.Series(.000004, index=clock), wire=pd.Series(True, index=clock),
                feasible=pd.Series(True, index=clock), fits=fit, stop=clock[-1])


def test_minute_decision_excludes_current_prices_target_rate_and_later_books():
    data = panel()
    initial = scan_month(**data)
    assert len(initial) == 479 and initial.index[0] == START+STEP
    assert initial.target.eq(START+480*STEP).all()
    assert initial.decision_ts.iloc[0] == START+STEP+timedelta(seconds=1)
    assert initial.joint_hit.all() and initial.single_hit.all()
    data["events"].at[1, "fundingRate"] = -.05
    data["bars"].loc[START+STEP:, ["decision_spot","high"]] = 200.
    data["premium"].iloc[1:] = -.005
    changed = scan_month(**data)
    pd.testing.assert_series_equal(initial.iloc[0], changed.iloc[0])
    assert not changed.single_hit.iloc[1] and not changed.joint_hit.iloc[1]


def test_minute_clock_cannot_see_delayed_or_extra_funding_and_counts_no_hits():
    data = panel()
    data["events"].at[0, "fundingTime_ms"] += 60000
    frame = scan_month(**data)
    assert not frame.regular.iloc[0] and frame.regular.iloc[1]
    data["wire"][:] = False
    frame = scan_month(**data)
    rows, first = count_opportunities("BTC", frame, data["events"])
    assert not first and len(rows) == 2
    assert all(row.hours.item() == row.minutes.item() == 0 for row in rows)
    data["wire"][:] = True
    rows, first = count_opportunities("BTC", scan_month(**data), data["events"])
    assert all(row.hours.item() == 7 and row.minutes.item() == 478 for row in rows)
    assert all(row.boundary.item() == START+2*STEP for row in first)


@pytest.mark.parametrize("micro,header", [(False,True),(True,False)])
def test_aggtrade_flags_units_and_half_open_boundaries(micro, header):
    arrival = START + timedelta(seconds=1, milliseconds=100)
    unit = 1000 if micro else 1
    rows = ["id,price,qty,first,last,time,is_buyer_maker"] if header else []
    for i, t in enumerate((-1, 0, 999, 1000, 59999, 60000)):
        for maker, qty in ((True, 1.), (False, 5.)):
            rows.append(f"{i},100,{qty},1,1,{(arrival.value//10**6+t)*unit},{maker}")
    buf = BytesIO()
    with ZipFile(buf, "w") as archive:
        archive.writestr("x.csv", "\n".join(rows))
    np.testing.assert_equal(flow_windows(buf.getvalue(),arrival,True), [10.,20.])
    np.testing.assert_equal(flow_windows(buf.getvalue(),arrival,False), [2.,4.])


def levels():
    return np.array([[101.+i, 1., 99.-i, 2.] for i in range(25)])


def encoded(book):
    return b",".join(str(x).encode() for x in book.ravel())


def test_depth_requires_both_sides_without_extending_last_level_or_using_stale_rows():
    ladder = levels()
    assert sweep(ladder, 1.5, True) == pytest.approx((1., (101.+51.)/1.5))
    assert sweep(ladder, 4, False) == pytest.approx((1., 98.5))
    point = 2_000_000
    quotes = {leg:{point:(point-300,point-100,encoded(ladder))} for leg in ("spot","perp")}
    assert depth_at(quotes,point,5)["status"] == "both"
    partial = depth_at(quotes,point,26)
    assert partial["status"] == "perp_only" and "spot_vwap" not in partial
    for stamp in (point-1_000_000,point+1):
        quotes["spot"][point] = stamp,point,encoded(ladder)
        assert depth_at(quotes,point,5)["status"] == "invalid"
    ladder[0,2] = 105.
    assert np.isnan(sweep(ladder,1,True)[0])


def test_books_asof_includes_equal_receipt_and_excludes_later_messages():
    fields = [f"{side}[{i}].{key}" for i in range(25)
              for side in ("asks","bids") for key in ("price","amount")]
    header = "exchange,symbol,timestamp,local_timestamp,"+",".join(fields)+"\n"
    stream = BytesIO(header.encode()+b"binance,BTC,10,12,A\nbinance,BTC,14,17,B\n")
    out = asof_books(stream,[11,12,16,17],"binance","BTC")
    assert out[11] is None and out[12][2] == out[16][2] == b"A" and out[17][2] == b"B"


def test_incremental_reset_delete_and_equal_timestamps_across_chunks():
    levels0 = levels()
    updates = [(10,10,False,"bid",100.,9.)]
    for ask, a, bid, b in levels0:
        updates.extend([(12,12,True,"ask",ask,a),(12,12,True,"bid",bid,b)])
    updates.extend([(13,13,False,"ask",101.,0.),(13,13,False,"ask",101.,3.),
                    (13,13,False,"bid",99.,1.),(15,15,False,"ask",101.,10.)])
    df = pd.DataFrame(updates,columns=["timestamp","local_timestamp","is_snapshot","side","price","amount"])
    levels0[0,1],levels0[0,3] = 3.,1.
    top = {13:(13,13,encoded(levels0))}
    view = reconstruct([df.iloc[:8],df.iloc[8:52],df.iloc[52:]], [13],top)[13]
    assert price(view,4.,True)["vwap"] == pytest.approx(101.25)
    assert price(view,2.,False)["vwap"] == pytest.approx(98.5)
    assert price(view,200.,True) is None


def test_three_payment_diagnostics_are_post_selection_and_do_not_change_orders():
    data = panel()
    raw = scan_month(**data)
    _, before = count_opportunities("BTC", raw, data["events"])
    data["events"].loc[1:, "fundingRate"] = [-.001,.002,.004]
    _, after = count_opportunities("BTC", scan_month(**data), data["events"])
    for a, b in zip(before, after):
        pd.testing.assert_frame_equal(a.filter(regex="^(?!observed_)"), b.filter(regex="^(?!observed_)"))
    one, joint = after
    assert pd.isna(one.observed_2.item()) and pd.isna(one.expected_3.item())
    assert joint.observed_3.item() == .004
    assert joint.expected_3.item() == pytest.approx(.0015 * .9**2)


@pytest.mark.parametrize("hours,rate_sum", [(16, .001), (24, .005)])
def test_rate_only_gap_keeps_plan_and_costs_and_requires_all_due_rates(hours, rate_sum):
    data = panel()
    data["bars"]["decision_mark"] = 101.
    data["stop"] = START + timedelta(hours=hours+4)
    data["fits"][f"intercept_{hours}"] = .0003
    data["events"].loc[1:, "fundingRate"] = [-.001, .002, .004]
    raw = scan_month(**data)
    _, (single, joint) = count_opportunities("BTC", raw, data["events"])
    row = raw.iloc[0]
    assert joint.horizon.item() == hours
    assert single.observed_rate_only_gap.item() == pytest.approx(
        -.001 * 1.01 - row.one_payment_opportunity - 2 * row.one_way)
    assert joint.observed_rate_only_gap.item() == pytest.approx(
        rate_sum * 1.01 + .0003 - row[f"opportunity_{hours}h"] - 2 * row.one_way)
    _, (short, long) = count_opportunities("BTC", raw, data["events"].iloc[:hours // 8])
    assert short.observed_rate_only_gap.item() == single.observed_rate_only_gap.item()
    assert pd.isna(long.observed_rate_only_gap.item())


def test_book_probe_is_separate_from_historical_order_time():
    from finda_perp.experiments.intraday_liquidity import book_checks

    stamp = START + timedelta(days=3, seconds=1)
    candidates = pd.DataFrame([dict(strategy="legacy_enter", symbol="BTC", qty=1., probe_ts=stamp)])
    levels_seen = book_checks(candidates, [])
    assert levels_seen.status.eq("no_data").all()
    assert (levels_seen.observed_at == stamp + pd.to_timedelta(levels_seen.latency_ms, unit="ms")).all()
