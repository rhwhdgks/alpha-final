from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.crypto_net_carry import forecast_errors, holding_periods
from finda_perp.strategies.net_carry import (
    CUSTODY_H, DAY, apply_rule, daily_observations, net_rule, walk_forward,
)


def sample():
    slots = pd.date_range("2024-03-01", periods=12*24, freq="h", tz="UTC")
    rng = np.random.default_rng(4)
    h = pd.DataFrame(dict(time=slots, S_close=100., F_close=100 + rng.normal(size=len(slots)),
                          S_open=100., F_open=100 + rng.normal(size=len(slots)),
                          M_open=105., funding_mark=100., has_funding=slots.hour % 8 == 0,
                          spot_missing=False, perp_missing=False,
                          fr=rng.normal(size=len(slots))/1e4))
    return h


def settlements(h):
    x = h.loc[h.has_funding]
    return pd.DataFrame(dict(fundingTime_ms=pd.DatetimeIndex(x.time).as_unit("ms").asi8 + 3,
                             fundingRate=x.fr.to_numpy(), funding_mark_price=x.funding_mark.to_numpy()))


def test_targets_use_signed_cash_and_equal_quantity_convergence():
    h = sample()
    t = 24 + 15
    h.loc[t:t+23, "has_funding"] = False
    events = [t+1, t+3, t+5, t+9]
    h.loc[events, "has_funding"] = True
    h.loc[events, "fr"] = [-0.0001, 0.0002, 0.0001, -0.0001]
    h.loc[t+1, "funding_mark"] = np.nan
    h.loc[t+1, "M_open"] = 200.
    h.loc[t+9, "funding_mark"] = 50.
    h.loc[t, ["S_open", "F_open"]] = [100., 104.]
    h.loc[t+24, ["S_open", "F_open"]] = [150., 151.]
    d = daily_observations(h, settlements(h))
    assert d.iloc[1].funding_24h == pytest.approx(0.00005)
    assert d.iloc[2].prior_funding == pytest.approx(0.00005)
    assert d.iloc[1].convergence_24h == pytest.approx(0.03)
    assert pd.isna(d.iloc[-1].funding_24h)


@pytest.mark.parametrize("corruption", ["boundary", "missing", "mismatch", "mark"])
def test_invalid_events_fail_closed(corruption):
    h = sample()
    if corruption == "boundary":
        h.loc[15, "has_funding"] = True
    e = settlements(h)
    if corruption == "missing":
        e = e.iloc[1:]
    elif corruption == "mismatch":
        e.loc[0, "fundingRate"] = 1.
    elif corruption == "mark":
        e.loc[0, "funding_mark_price"] += 1.
    with pytest.raises(ValueError):
        daily_observations(h, e)


def test_open_and_future_shocks_cannot_change_same_day_cross_asset_predictions():
    h = sample()
    t = 24*8 + 15
    cut = h.time.iloc[t]
    shock = h.copy()
    shock.loc[t:, ["F_open", "F_close"]] += 20
    shock.loc[t:, "fr"] -= .01
    other = daily_observations(h, settlements(h)).assign(symbol="B")

    def predict(raw):
        a = daily_observations(raw, settlements(raw)).assign(symbol="A")
        return walk_forward(pd.concat([a, other]), cut)

    base, changed = predict(h), predict(shock)
    assert base.loc[cut, "n_fit"].eq(12).all()
    cols = ["pred_funding", "pred_convergence"]
    pd.testing.assert_frame_equal(base.loc[[cut], cols], changed.loc[[cut], cols])
    assert not base.loc[[cut+DAY], cols].equals(changed.loc[[cut+DAY], cols])
    # No target from the day at the boundary enters the error report.
    assert list(forecast_errors(base, cut+DAY))[0]["n"] == 2


def test_opportunity_cost_charges_only_foregone_yield_and_rule_has_no_sunk_entry_fee():
    idx = pd.date_range("2024-01-02 15:00Z", periods=5, freq="D")
    market = pd.DataFrame(dict(decision_spot=100., decision_perp=100., decision_mark=100.,
                               leverage=2., vol_1h_prev=0., qvol_prev=2e6,
                               spot_fee=.000225, perp_fee=.000018), index=idx)
    token = pd.Series(0.000004, index=idx)
    day = pd.DataFrame(dict(prior_funding=0., basis=0., pred_funding=0., pred_convergence=0.), index=idx)
    cost = net_rule(day, market, token)
    expected = ((1 + token)**24 - 1) + 0.5 / .98 * ((1 + token)**24 - (1 + token - CUSTODY_H)**24)
    np.testing.assert_allclose(cost.opportunity, expected, atol=1e-14)
    np.testing.assert_allclose(cost.one_way, 0.000343)
    day["pred_funding"] = cost.opportunity + [0., .0004, .0008, np.nan, -.0001]
    signals = net_rule(day, market, token)
    assert signals.enter_raw.tolist() == [False, False, True, False, False]
    assert signals.exit_raw.tolist() == [True, False, False, False, True]
    panel = pd.DataFrame(index=pd.date_range(idx[0], idx[-1], freq="h"))
    feasible = pd.Series(True, index=panel.index)
    feasible.loc[idx[2]] = False
    feasible.iloc[3] = False
    apply_rule(panel, signals, feasible)
    assert panel.enter_raw.sum() == 1 and panel.enter.sum() == 0
    assert panel.exit.iloc[3] and not panel.exit_raw.iloc[3]


def test_hold_continues_past_resize_rejection_and_partial_deleveraging():
    start = pd.Timestamp("2024-11-01 15:00Z")
    o = pd.DataFrame({
        "symbol": ["BTC"] * 5, "fill_ts": [start + timedelta(hours=t) for t in (0, 6, 8, 24, 48)],
        "kind": ["enter", "rejected", "emergency_deleverage", "resize", "terminal"],
        "short_before": [0, 3, 3, 1, 2], "short_target": [3, 0, 1, 2, 0],
    })
    h = holding_periods(o)
    assert h.hours.tolist() == [48] and h.reason.tolist() == ["terminal"]
    with pytest.raises(ValueError):
        holding_periods(o.iloc[:-1])


def test_raw_missing_close_blocks_even_a_repaired_feature():
    h = sample()
    h.loc[8*24+14, "spot_missing"] = True
    t = h.loc[8*24+15, "time"]
    d = daily_observations(h, settlements(h))
    assert pd.isna(d.at[t, "basis"])
    assert pd.isna(walk_forward(d, t).at[t, "pred_funding"])


def test_funding_attribution_uses_remaining_quantity_and_event_order():
    from finda_perp.experiments.crypto_net_carry import funding_by_source

    ts = pd.date_range("2025-01-01 00:00Z", periods=3, freq="8h")
    panel = pd.DataFrame({"funding_events": [((0, .001, 100.),), ((2, .001, 110.),),
                                              ((0, -.001, 90.),)]}, index=ts)
    history = pd.DataFrame({"time": ts, "has_funding": True, "fr": [.001, .001, -.001],
                            "funding_mark": [100., np.nan, np.nan], "M_open": [99., 110., np.nan],
                            "F_open": [98., 109., 90.]})
    orders = pd.DataFrame({"symbol": "BTC", "kind": ["enter", "emergency_deleverage", "exit"],
                           "fill_ts": ts, "short_target": [2., 1., 0.]})
    ledger = pd.DataFrame({"funding": [0., .11, -.09]})
    by_source = funding_by_source({"BTC": panel}, {"BTC": history}, orders, ledger).set_index("source")
    assert by_source.loc["settlement", "held"] == 0
    assert by_source.loc["mark_open", "funding_nav"] == pytest.approx(.11)
    assert by_source.loc["perp_open", "funding_nav"] == pytest.approx(-.09)
    assert by_source.loc["mark_open", "at_perp_open_nav"] == pytest.approx(.109)
    orders.loc[2, "kind"] = "liquidation"
    unallocated = funding_by_source({"BTC": panel}, {"BTC": history}, orders, ledger).iloc[0]
    assert unallocated.source == "unresolved_liquidation" and pd.isna(unallocated.held)
    assert unallocated.funding_nav == pytest.approx(ledger.funding.sum())
