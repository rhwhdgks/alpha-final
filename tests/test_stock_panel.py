import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments import stock_panel as p
from finda_perp.experiments.stock_panel_sources import locked_assets, panel

T = next(p.anchors())


def test_identity_calendar_and_budget():
    a = locked_assets().set_index('symbol')
    assert a.loc[['BB', 'STX', 'QNT'], 'contract'].tolist() == ['BBXUSDT','STXXUSDT','QNTXUSDT']
    assert a.loc["SOXL", "kind"] == "etf"
    assert a.loc["TENCENT", "kind"] == "other_market"
    assert a.loc['ANT', 'perp_from'].year == 2026
    assert a.loc['ANT', 'observed'].year == 2021
    rows = panel(a.reset_index())
    assert len(list(p.anchors())) == 13
    assert not rows.symbol.isin(['ANT','NU','COST']).any()
    assert not rows.decision.eq(pd.Timestamp('2026-11-09 16:01Z')).any()
    assert p.BUDGET == pytest.approx(42.26712328767)


def test_displayed_oi_and_premium_are_complete_prior_days_only():
    day = T.normalize()
    oi = pd.DataFrame(dict(contracts=np.arange(1,16), dollars=26e6, observations=288),
                      index=pd.date_range(day-2*p.WEEK,periods=15))
    prem = pd.Series(.001, index=pd.date_range(day-p.WEEK,periods=170,freq="h"))
    f = p.market_features(T, oi, prem)
    assert f['doi'] == pytest.approx(np.log(2))
    assert f['premium'] == pytest.approx(10)
    oi.iloc[-1,:] = 0
    prem.iloc[-2:] = -.5
    assert f == p.market_features(T, oi, prem)
    oi.iloc[0,2] = 285
    assert np.isnan(p.market_features(T, oi, prem)['oi_14d'])
    oi.iloc[0,2] = 286
    assert p.market_features(T, oi, prem)['oi_14d'] == 26e6


def test_session_uses_new_york_dst_holiday_and_early_close():
    ix = pd.to_datetime(["2026-09-07 14:00Z", "2026-09-08 14:00Z", "2026-11-27 17:00Z",
                         "2026-11-27 18:00Z", "2026-11-30 14:00Z"])
    assert p.session_mask(ix).tolist() == [False, True, True, False, False]


def test_timestamp_lag_and_irregular_cash():
    ix = pd.date_range(T-p.WEEK+pd.Timedelta("07:59:00"),periods=42,freq='8h')
    h = pd.DataFrame(dict(stamp=ix, rateType="Regular", bp=2., mark=100.))
    f = pd.DataFrame(dict(available=[T,T+p.DAY],daysToCoverQuantity=[7.,80.],settlementDate=['a','b']))
    before = p.prior_features(T,h,f)
    assert before['past'] == 42 and before['cover'] == 7
    h.loc[h.stamp>T,'mark'] = 120.
    h.loc[len(h)] = [T+p.DAY, 'Special', -5., 110.]
    h.loc[len(h)] = [T+p.WEEK-p.timedelta(seconds=1), 'Regular', 1., 100.]
    h = h.sort_values('stamp')
    p.audit_clock(T,h)
    assert before == p.prior_features(T,h,f)
    out = p.outcome(T,h,100.)
    assert out['realized'] == pytest.approx(50.4)
    assert out['seven_days'] == pytest.approx(51.4)
    assert out['special'] == -5.5
    with pytest.raises(ValueError):
        p.audit_clock(T,h.iloc[1:])


def test_pair_rule_no_future_selection_and_no_substitution():
    sample = pd.DataFrame(dict(symbol=['B','A','C'],past=[55.,55.,p.BUDGET],
                               premium=[10.,5.,20.],doi=[1.,-1.,2.],
                               realized=[-1.,90.,10.],seven_days=2.,special=0.))
    scored = p.score(sample)
    assert p.choose(scored,'past') == 'A'
    assert p.choose(scored,'crowding') == 'B'
    scored.realized = np.nan
    assert p.choose(scored,'crowding') == 'B'
    with pytest.raises(ValueError):
        p.pick(scored,'past')
    scored.past = p.BUDGET
    assert p.pick(scored,'past')['net'] == 0


def test_single_outlier_cannot_pass():
    weeks = pd.DataFrame(dict(universe="new_only",gate="liquid",decision=list(p.anchors()),
                              eligible=4,above=2,actual=2,both=1,past_symbol='A',crowding_symbol='B',
                              past_net=2.,crowding_net=1.))
    weeks.loc[0, 'crowding_net'] = 90.
    weeks['diff'] = weeks.crowding_net - weeks.past_net
    row = p.summarize(weeks).iloc[0]
    assert row.mean_diff > 0 and row.worst_leave_one_out == -1 and not row.advance
