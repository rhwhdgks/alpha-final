"""Decision-time cash targets for the two-venue equity carry ledger."""
import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.equity_carry_overlay import weekend_cash_rates
from finda_perp.strategies.equity_carry_sim import EquityCarryConfig, simulate_equity_carry
from test_equity_carry import _make_equity_hourly_df


@pytest.mark.parametrize("auction_spot", [100.0, 105.0])
def test_prefunded_reserve_and_quantity_use_preauction_prices(auction_spot):
    df = _make_equity_hourly_df(fr_8h=0.0, rwa_ann=0.0)
    first = df.index[df.is_us_close][0]
    df.loc[first, "S_close_obs"] = auction_spot
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, spot_fee=0.0, perp_fee=0.0)
    _, curve = simulate_equity_carry(df, cfg, reserve_per_notional=np.full(len(df), 0.1))
    fill = curve.iloc[first]
    q = 1.0 / (100 + 25 + 10)
    assert fill.planned_qty == pytest.approx(q)
    assert fill.perp_qty == pytest.approx(q)
    assert fill.cash_target == pytest.approx(10 * q)
    assert fill.planned_cash_target == pytest.approx(fill.cash_target)
    assert fill.ex_cash == pytest.approx(1.0 - (auction_spot + 25) * q)
    assert fill.margin_bal == pytest.approx(25 * q)
    assert fill.idle_tt == pytest.approx(0)
    assert fill.nav == pytest.approx(1.0)


def test_reserve_increase_is_limited_by_settled_cash_on_spot_sale():
    df = _make_equity_hourly_df(fr_8h=0.0, rwa_ann=0.0)
    closes = df.index[df.is_us_close]
    rates = np.zeros(len(df))
    rates[closes[1]] = 0.10
    cfg = EquityCarryConfig(always_on=True, leverage=4.0, spot_fee=0.0, perp_fee=0.0)
    _, curve = simulate_equity_carry(df, cfg, reserve_per_notional=rates)
    fill = curve.iloc[closes[1]]
    # Only the previous 20 cents of posted IM can fund new IM and the reserve.
    q = .20 / (25 + 10)
    assert fill.perp_qty == pytest.approx(q)
    assert fill.ex_cash == pytest.approx(10 * q)
    assert fill.unsettled_cash == pytest.approx(0.80 - 100 * q)
    assert fill.nav == pytest.approx(1.0)


def test_missing_rate_blocks_increases_but_allows_reductions_and_exit():
    df = _make_equity_hourly_df(fr_8h=0, n=144, rwa_ann=0).drop(columns="fr_regular")
    closes = df.index[df.is_us_close]
    df["ann_fr_7d_lag"] = 0.1
    df.loc[closes[4]:, "ann_fr_7d_lag"] = -0.1
    cfg = EquityCarryConfig(leverage=4.0, spot_fee=0, perp_fee=0)
    rates = np.full(len(df), np.nan)
    rates[closes[1]] = 0.10
    scale = np.ones(len(df))
    scale[closes[2]] = 0.6
    _, curve = simulate_equity_carry(df, cfg, reserve_per_notional=rates, exposure_scale=scale)
    q = curve.iloc[closes].perp_qty.to_numpy()
    assert q[0] == 0
    assert 0 < q[2] < q[1]
    assert q[3] == pytest.approx(q[2])
    assert q[4] == 0


def test_weekend_cash_rule_uses_exchange_calendar_including_friday_holidays():
    times = pd.Series(pd.to_datetime(["2026-06-18 19:00", "2026-07-02 19:00",
                                     "2026-07-06 19:00", "2026-07-10 18:00",
                                     "2026-07-10 19:00"], utc=True))
    np.testing.assert_equal(weekend_cash_rates(times, pd.Series([True, True, True, False, True])),
                            [0.10, 0.10, 0.0, 0.0, 0.10])


def test_fixed2_settled_prefunds_nav_reserve_when_spot_sale_proceeds_are_pending():
    df = _make_equity_hourly_df(fr_8h=0.0, rwa_ann=0.0)
    first, sale = df.index[df.is_us_close][:2]
    df.loc[sale, ["F_open", "F_close", "M_open", "M_close", "M_high"]] = 110.0
    cfg = EquityCarryConfig(always_on=True, leverage=4, spot_fee=0, perp_fee=0, exchange_buffer_target=.02)
    _, legacy = simulate_equity_carry(df, cfg)
    _, protected = simulate_equity_carry(df, cfg, protect_nav_buffer_on_sale=True)
    assert protected.iloc[0].ex_cash == pytest.approx(.02)
    assert protected.iloc[first].perp_qty == pytest.approx(legacy.iloc[first].perp_qty)
    old = protected.iloc[first]
    cash = old.ex_cash + old.margin_bal - 10 * old.perp_qty
    pretrade_capital = cash + 100 * old.perp_qty
    q = (cash - .02 * pretrade_capital) / (110 / 4)
    assert legacy.iloc[sale].perp_qty == pytest.approx(cash / (110 / 4))
    assert legacy.iloc[sale].ex_cash == pytest.approx(0)
    assert protected.iloc[sale].perp_qty == pytest.approx(q)
    assert protected.iloc[sale].ex_cash == pytest.approx(.02 * pretrade_capital)
    assert protected.iloc[sale].nav == pytest.approx(legacy.iloc[sale].nav)
    assert protected.iloc[sale].unsettled_cash == pytest.approx(100 * (old.perp_qty - q))


def test_postopen_funding_cannot_increase_submitted_quantity():
    df = _make_equity_hourly_df(fr_8h=0, rwa_ann=0)
    closes = df.index[df.is_us_close]
    cfg = EquityCarryConfig(always_on=True, leverage=4, spot_fee=0, perp_fee=0)
    rates = np.full(len(df), .1)
    df["funding_events"] = [()] * len(df)
    _, reference = simulate_equity_carry(df, cfg, reserve_per_notional=rates)
    df.at[closes[1], "has_funding"] = True
    df.at[closes[1], "funding_events"] = ((1, .01, 100),)
    _, paid = simulate_equity_carry(df, cfg, reserve_per_notional=rates)
    assert paid.iloc[closes[1]].planned_qty == pytest.approx(reference.iloc[closes[1]].planned_qty)
    assert paid.iloc[closes[1]].idle_tt > reference.iloc[closes[1]].idle_tt
