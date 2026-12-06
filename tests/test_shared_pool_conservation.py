import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.equity_carry_and_shared_pool import (
    _cash_feasible_pool_weights,
    build_shared_pool_comparison,
    paired_pool_collateral_interaction,
)


def test_full_equity_pool_can_fund_an_eighth_sleeve():
    drifted = np.r_[np.full(7, 1.0 / 7), 0.0]
    locked = np.zeros(8)
    weights, transit, fee, turnover, idle = _cash_feasible_pool_weights(
        drifted, locked, np.full(8, 0.125), np.full(8, 0.8),
        np.full(8, 0.00038), np.ones(8, dtype=bool),
    )
    np.testing.assert_allclose(weights, weights[0], atol=1e-13)
    assert 0 < weights[-1] < 0.125
    assert turnover == pytest.approx(np.abs(weights - drifted).sum())
    assert fee == pytest.approx(turnover * 0.00038)
    assert transit == pytest.approx(0.8 * (drifted[:7] - weights[:7]).sum())
    assert weights.sum() + transit + fee + idle == pytest.approx(1.0, abs=1e-12)
    assert idle == pytest.approx(0.0, abs=1e-12)


def test_infeasible_locked_pool_raises():
    with pytest.raises(ValueError, match="exceed"):
        _cash_feasible_pool_weights(
            np.array([1.1]), np.array([1.1]), np.zeros(1),
            np.zeros(1), np.zeros(1), np.array([False]),
        )


def test_settlement_uses_withdrawn_spot_and_prior_session_decision():
    dates = pd.bdate_range("2026-05-18", periods=5, tz="UTC")
    def sleeve(held, ret):
        ret = pd.Series(ret, index=dates)
        flag = pd.Series(held, index=dates, dtype=float)
        return {"nav": (1.0 + ret).cumprod(), "ret": ret, "held": flag,
                "ex_frac": flag * 0.0, "dep_frac": flag}

    crypto = {"BTC": sleeve([0] * 5, [0] * 5)}
    equity = {"SPY": sleeve([1, 1, 0, 0, 0], [0, 0.1, 0.2, 0, 0])}
    rates = pd.Series(0.01, index=dates)
    options = dict(shared_buf=0.0, max_single_w=1.0, equity_one_way_fee=0.0,
                   require_equity_transit_data=True, signal_lag_sessions=1)
    with pytest.raises(ValueError, match="settlement fractions"):
        build_shared_pool_comparison(dates, crypto, equity, rates, **options)
    equity["SPY"]["spot_transit_frac"] = pd.Series([0.6, 0.6, 0.7, 0, 0], index=dates)
    policies, diagnostic = build_shared_pool_comparison(dates, crypto, equity, rates, **options)
    # Entry on Monday becomes eligible at Tuesday close. Wednesday exit proceeds
    # represent 70% of sleeve NAV and remain unavailable until Thursday close.
    np.testing.assert_allclose(policies["Dynamic_Shared_Pool"][0], [0.01, 0.2, 0.003, 0.01])
    assert diagnostic["EquityTransitProxySleeves"] == 0
    assert diagnostic["MaxBudgetResidual_NAV"] < 1e-12
    assert diagnostic["AvgUnsettledTransit_pct"] == pytest.approx(17.5)


def test_four_path_interaction_resamples_common_dates():
    shared = np.linspace(-0.009, 0.01, 24)
    separate = shared[::-1] * 0.9
    result = paired_pool_collateral_interaction(shared, separate, shared, separate, 35)
    assert result["interaction_cagr_pp"] == 0.0
    assert result["paired_percentile_ci95_pp"] == [0.0, 0.0]


def test_equity_transit_remains_unavailable_on_october_12_trading_day():
    dates = pd.bdate_range("2026-10-08", periods=5, tz="UTC")
    def snapshot(flags):
        held = pd.Series(flags, index=dates, dtype=float)
        return {"nav": held * 0 + 1.0, "ret": held * 0, "held": held,
                "dep_frac": held, "ex_frac": held * 0}

    equity = snapshot([1, 0, 0, 0, 0])
    equity["spot_transit_frac"] = pd.Series(0.7, index=dates)
    paths, _ = build_shared_pool_comparison(
        dates, {"BTC": snapshot([0] * 5)}, {"SPY": equity},
        pd.Series(0.01, index=dates), shared_buf=0.0, max_single_w=1.0,
        equity_one_way_fee=0.0, require_equity_transit_data=True,
    )
    # Thursday close opens a fully funded position. On Friday 70% of capital
    # enters transit. Monday is open for stock trading but closed to settlement.
    np.testing.assert_allclose(paths["Dynamic_Shared_Pool"][0], [
        0.0, 0.003, 0.01 * (1.0 - 0.7 / 1.003), 0.01,
    ])
