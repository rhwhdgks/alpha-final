import numpy as np
import pandas as pd

from finda_perp.experiments.joint_carry_overlay import fixed_path_interest, portfolio_rows
from finda_perp.strategies.carry_overlay import carry_crowding_scales


def test_completed_score_does_not_use_future_sessions_or_fill_missing_oi():
    rng = np.random.default_rng(12)
    days = pd.date_range("2026-03-01", periods=56, tz="UTC")
    premium = pd.DataFrame(rng.normal(size=(56, 5)), index=days)
    oi = pd.DataFrame(np.exp(rng.normal(size=(56, 5))), index=days)
    oi.iloc[40, 0] = np.nan
    full = carry_crowding_scales(premium, oi)
    prefix = carry_crowding_scales(premium.iloc[:48], oi.iloc[:48])
    for before, after in zip(prefix, full):
        pd.testing.assert_frame_equal(before, after.iloc[:48])
    _, scale, valid = full
    assert not valid.iloc[40:42, 0].any()
    assert scale.iloc[40:42, 0].eq(1.0).all()
    assert not valid.iloc[:31].any().any()
    assert valid.iloc[31].all()


def test_frozen_short_stress_uses_synchronous_marks_and_start_quantity():
    time = pd.date_range("2026-05-18 19:00", periods=3, freq="h", tz="UTC")
    idx = pd.MultiIndex.from_product([time, ["A", "B"]], names=["time", "symbol"])
    book = pd.DataFrame(
        0.0,
        index=idx,
        columns=[
            "nav",
            "short_qty",
            "short_to_nav",
            "mark_close",
            "rf_h",
            "liquidated",
            "shortfall_amount",
            "ex_cash",
            "idle_yield",
            "idle_accrual_base",
            "margin_accrual_base",
        ],
    )
    book["nav"] = [1, 1, 1, 1, 1.02, 0.99]
    book["mark_close"] = [100, 100, 110, 90, 95, 109]
    book["short_qty"] = [0.005, 0.005, 0.1, 0, 0, 0]
    book["idle_accrual_base"] = 0.5
    book["margin_accrual_base"] = 0.1
    weights = pd.Series([0.5, 0.5], index=["A", "B"])
    row = portfolio_rows(book, time[[0, 2]], weights, "combined").iloc[0]
    assert np.isclose(row.frozen_short_stress, 0.01)
    assert np.isclose(row.ret, 0.005)
    rates = pd.DataFrame({"token": [0.01, 0.02], "aave": [0.01, 0.01]}, index=time[1:])
    attrib = fixed_path_interest(book, weights, rates)
    assert np.isclose(attrib["idle_only_pct_initial"], 1.5)
    assert np.isclose(attrib["both_pct_initial"], 1.8)
    book.loc[(time[1], "B"), "mark_close"] = np.nan
    assert np.isnan(portfolio_rows(book, time[[0, 2]], weights, "combined").iloc[0].frozen_short_stress)


def test_cash_stress_budget_uses_only_prior_marks_and_equal_total_cash():
    from finda_perp.experiments.carry_cash_horizon import HISTORY_HOURS, measure
    from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols

    assert "SOXL" not in invested_equity_symbols()
    assert set(invested_equity_symbols(include_soxl=True)) == {*invested_equity_symbols(), "SOXL"}
    clock = pd.date_range("2026-05-16", periods=HISTORY_HOURS + 25, freq="h", tz="UTC")
    start, end = clock[HISTORY_HOURS], clock[-1]
    index = pd.MultiIndex.from_product([clock, ("A", "B")], names=("time", "symbol"))
    book = pd.DataFrame({"nav": 1., "ex_cash": 0.02, "weight": 0.5, "short_qty": 0.01}, index=index)
    marks = np.ones((len(clock), 2)) * 100.
    marks[:HISTORY_HOURS:2, 0] = 101.
    book["mark_close"] = marks.ravel()

    def evaluate():
        return measure(book, [start, end]).set_index("rule")

    first = evaluate()
    book.loc[(end, "B"), "mark_close"] = 110.
    second = evaluate()
    np.testing.assert_allclose(first.cash_pct_nav, second.cash_pct_nav)
    np.testing.assert_allclose(second.loc["vol_95pct_max", "cash_pct_nav"],
                               second.loc["uniform_same_cash", "cash_pct_nav"])
    # A 10-unit move on B costs 0.10 sleeve NAV. B has zero prior volatility.
    assert np.isclose(second.loc["vol_95pct_max", "peak_uncovered_pct_nav"], 5.)
    assert np.isclose(second.loc["fixed_2pct", "peak_uncovered_pct_nav"], 4.)
