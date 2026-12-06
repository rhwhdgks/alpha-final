import numpy as np
import pandas as pd
import pytest

from finda_perp.strategies.common_capital import simulate_common_capital


def constant_market(index):
    """A USD 100 spot/perp pair with free execution and no carry."""
    return pd.DataFrame(
        {
            "spot": 100.0,
            "perp": 100.0,
            "mark": 100.0,
            "spot_value": 100.0,
            "funding_cash_per_short_unit": 0.0,
            "dividend_per_unit": 0.0,
            "enter": False,
            "exit": False,
            "trade": True,
            "rebalance": False,
            "leverage": 4.0,
            "spot_fee": 0.0,
            "perp_fee": 0.0,
            "mmr": 0.01,
            "rf_h": 0.0,
        },
        index=index,
    )


def run(panels, equities=(), *, cap=0.15, wire=None):
    index = next(iter(panels.values())).index
    if wire is None:
        wire = pd.Series(True, index=index)
    return simulate_common_capital(
        panels, set(equities), pd.Series(0.0, index=index), wire, buffer=0.02, cap=cap
    )


def test_simultaneous_equity_orders_share_cash_without_a_market_quota():
    index = pd.date_range("2026-06-08 18:00", periods=6, freq="h", tz="UTC")
    symbols = ["EQ_D", "EQ_B", "EQ_C", "EQ_A"]
    panels = {s: constant_market(index) for s in ["CRYPTO", *symbols]}
    for s in symbols:
        panels[s].loc[index[1], "enter"] = True

    first, orders = run(panels, symbols, cap=0.4)
    reordered, other_orders = run(dict(reversed(panels.items())), symbols, cap=0.4)
    pd.testing.assert_frame_equal(first, reordered, check_like=True, atol=1e-12, rtol=1e-12)
    cols = ["symbol", "kind", "qty"]

    def sorted_orders(frame):
        return frame[cols].sort_values(cols).reset_index(drop=True)

    pd.testing.assert_frame_equal(sorted_orders(orders), sorted_orders(other_orders), atol=1e-12, rtol=1e-12)
    assert set(orders.symbol) == set(symbols)
    by_symbol = orders.groupby("symbol").qty.sum()
    assert by_symbol.min() == pytest.approx(by_symbol.max())
    assert first.loc[index[1], "spot_value"] > 0.5 * first.loc[index[1], "nav"]
    # Neither changing asset location nor a two-leg trade creates capital.
    np.testing.assert_allclose(first.nav, 1.0, atol=1e-12)
    assets = first[["cash", "token", "unsettled", "margin", "spot_value"]]
    np.testing.assert_allclose(assets.sum(axis=1), first.nav, atol=1e-12)
    assert assets.min().min() >= -1e-12
    assert first.loc[index[1], "cash"] >= 0.02 - 1e-12


def test_closed_wire_blocks_access_to_token_for_new_orders():
    index = pd.date_range("2026-06-08 18:00", periods=6, freq="h", tz="UTC")
    btc = constant_market(index)
    btc.loc[index[1], "enter"] = True
    open_run, _ = run({"BTC": btc}, cap=1.0)
    # Two independent starts isolate the availability of the BUIDL funding leg.
    closed_run, _ = run({"BTC": btc}, cap=1.0, wire=pd.Series(False, index=index))
    assert open_run.loc[index[1], "spot_value"] > 0.5
    assert closed_run.loc[index[1], "token"] >= 0.98 - 1e-12
    assert closed_run.loc[index[1], "spot_value"] <= 0.02 + 1e-12


def test_cash_buffer_can_top_up_open_short_while_wire_is_closed():
    index = pd.date_range("2026-06-08 18:00", periods=30, freq="h", tz="UTC")
    btc = constant_market(index)
    btc.loc[index[1], "enter"] = True
    # A 1% hourly loss for the short leaves the pair safely above maintenance.
    btc.loc[index[24], "funding_cash_per_short_unit"] = -1.0
    btc.loc[index[25:27], "rebalance"] = True
    wire = pd.Series(True, index=index)
    wire.loc[index[2:]] = False
    ledger, _ = run({"BTC": btc}, cap=1.0, wire=wire)
    initial = ledger.loc[index[1]]
    restored = ledger.loc[index[26]]
    qty = initial.spot_value / 100
    assert qty > 0
    assert restored.spot_value == pytest.approx(initial.spot_value)
    assert restored.margin == pytest.approx(initial.margin)
    assert restored.nav == pytest.approx(initial.nav - qty)
    assert restored.cash == pytest.approx(initial.cash - qty)
    assert restored.token == pytest.approx(initial.token)
    # Funding loss and a subsequent cash rescue affect derivative equity, not
    # the principal pledged as yield-bearing token collateral at entry.
    assert initial.margin_accrual_base == pytest.approx(initial.margin)
    assert ledger.loc[index[24], "margin"] < initial.margin
    np.testing.assert_allclose(ledger.loc[index[24:27], "margin_accrual_base"], initial.margin)


def test_equity_sale_cash_cannot_fund_new_crypto_until_settlement():
    index = pd.date_range("2026-06-08 18:00", "2026-06-10 21:00", freq="h", tz="UTC")
    equity = constant_market(index)
    btc = constant_market(index)
    buy = pd.Timestamp("2026-06-08 19:00", tz="UTC")
    sale = pd.Timestamp("2026-06-09 19:00", tz="UTC")
    next_bar = sale + pd.Timedelta(hours=1)
    equity.loc[buy, "enter"] = True
    equity.loc[sale, "exit"] = True
    btc.loc[next_bar, "enter"] = True

    ledger, _ = run({"EQ": equity, "BTC": btc}, ["EQ"], cap=1.0)
    sold = ledger.loc[buy, "spot_value"]
    assert sold > 0.5
    assert ledger.loc[sale, "unsettled"] == pytest.approx(sold)
    assert ledger.loc[next_bar, "unsettled"] == pytest.approx(sold)
    assert ledger.loc[next_bar, "spot_value"] < 1.0 - sold
    assert ledger.loc["2026-06-10 17:00", "unsettled"] == pytest.approx(sold)
    assert ledger.loc["2026-06-10 20:00", "unsettled"] == pytest.approx(0.0)
    np.testing.assert_allclose(ledger.nav, 1.0, atol=1e-12)


def test_auction_quantity_uses_observable_prices_before_fill():
    index = pd.date_range("2026-06-08 18:00", periods=5, freq="h", tz="UTC")
    equity = constant_market(index)
    equity["decision_spot"] = equity["decision_perp"] = equity["decision_mark"] = 100.0
    auction = index[1]
    equity.loc[auction, "enter"] = True
    first, _ = run({"EQ": equity}, ["EQ"], cap=0.2)

    discounted = equity.copy()
    discounted.loc[auction:, ["spot", "perp", "mark", "spot_value"]] = 90.0
    second, _ = run({"EQ": discounted}, ["EQ"], cap=0.2)
    assert first.loc[auction, "spot_value"] > 0
    assert second.loc[auction, "spot_value"] / 90 == pytest.approx(first.loc[auction, "spot_value"] / 100)


def test_two_legs_pay_round_trip_fees_and_funding_only_while_open():
    index = pd.date_range("2026-06-08 18:00", periods=7, freq="h", tz="UTC")
    btc = constant_market(index)
    btc["spot_fee"], btc["perp_fee"] = 0.001, 0.002
    btc.loc[index[1], "enter"] = True
    btc.loc[index[4], "exit"] = True
    btc.loc[index[1], "funding_cash_per_short_unit"] = 1.5  # Before the opening fill
    btc.loc[index[3], "funding_cash_per_short_unit"] = 0.7
    btc.loc[index[6], "funding_cash_per_short_unit"] = 2.0
    ledger, _ = run({"BTC": btc}, cap=0.5)
    qty = ledger.loc[index[2], "spot_value"] / 100
    assert qty > 0
    assert ledger.iloc[-1].spot_value == pytest.approx(0)
    expected = 1 + qty * (0.7 - 2 * 100 * (0.001 + 0.002))
    assert ledger.iloc[-1].nav == pytest.approx(expected)


def test_equity_short_liquidation_cannot_sell_spot_outside_cash_hours():
    index = pd.date_range("2026-06-08 18:00", "2026-06-09 20:00", freq="h", tz="UTC")
    equity = constant_market(index)
    equity["trade"] = False
    equity["mark_open"] = equity["mark_high"] = 100.0
    entry, gap, next_close = index[1], index[3], index[-2]
    equity.loc[[entry, next_close], "trade"] = True
    equity.loc[entry, "enter"] = True
    equity.loc[gap, "mark_high"] = 150.0
    ledger, _ = run({"EQ": equity}, ["EQ"], cap=0.3)
    before = ledger.loc[entry, "spot_value"]
    assert before > 0
    assert ledger.loc[gap, "equity_short"] == pytest.approx(0.0)
    assert ledger.loc[gap, "spot_value"] == pytest.approx(before)
    assert ledger.loc[next_close, "spot_value"] == pytest.approx(0.0)
    assert ledger.loc[next_close, "unsettled"] > 0


def test_affordable_auction_order_fills_when_peer_gaps_beyond_its_budget():
    index = pd.date_range("2026-06-08 18:00", periods=5, freq="h", tz="UTC")
    auction = index[1]
    good = constant_market(index)
    good["decision_spot"] = good["decision_mark"] = good["decision_perp"] = 100.0
    good["mark_open"] = 100.0
    good.loc[auction, "enter"] = True
    bad = good.copy()
    bad.loc[auction:, ["spot", "perp", "mark", "spot_value"]] = 140.0
    ledger, orders = run({"GOOD": good, "GAP": bad}, ["GOOD", "GAP"], cap=1.0)
    fills = orders.loc[orders.kind == "enter"]
    rejected = orders.loc[orders.kind == "rejected"]
    assert list(fills.symbol) == ["GOOD"]
    assert list(rejected.symbol) == ["GAP"]
    assert ledger.loc[auction, "equity_short"] == pytest.approx(fills.qty.iloc[0] * 100)
    np.testing.assert_allclose(ledger.nav, 1.0, atol=1e-12)


def test_two_simultaneous_margin_calls_share_depleted_closed_wire_buffer():
    index = pd.date_range("2026-06-08 18:00", periods=29, freq="h", tz="UTC")
    market = constant_market(index)
    market.loc[index[1], "enter"] = True
    market.loc[index[24], "funding_cash_per_short_unit"] = -4.0
    market.loc[index[25], "rebalance"] = True
    wire = pd.Series(True, index=index)
    wire.loc[index[24] :] = False
    ledger, _ = run({"BTC": market, "ETH": market.copy()}, cap=1.0, wire=wire)
    before_call, after_call = ledger.loc[index[23]], ledger.loc[index[25]]
    loss = before_call.spot_value / 100 * 4
    assert loss > before_call.cash
    assert after_call.cash == pytest.approx(0.0, abs=1e-12)
    assert after_call.token == pytest.approx(before_call.token)
    assert after_call.margin_shortfall == pytest.approx(loss - before_call.cash)
    assert after_call.nav == pytest.approx(before_call.nav - loss)
    assert after_call.crypto_short == pytest.approx(before_call.crypto_short)


def test_zero_affordable_quantity_cannot_create_an_exit_on_a_flat_symbol():
    index = pd.date_range("2026-06-08 18:00", periods=6, freq="h", tz="UTC")
    first = constant_market(index)
    other = first.copy()
    first.loc[index[1], "enter"] = True
    other.loc[index[3], "enter"] = True
    _, orders = run({"EQ": first, "CRYPTO": other}, ["EQ"], cap=1.0)
    assert not ((orders.symbol == "CRYPTO") & orders.kind.isin(["enter", "exit"])).any()


def test_fixed_order_collateral_income_follows_the_auction_clock():
    from finda_perp.experiments.common_capital_carry import _fixed_order_cells

    clock = pd.date_range("2026-06-08 18:00", periods=5, freq="h", tz="UTC")
    equity = constant_market(clock)
    equity.loc[clock[1], "enter"] = True
    equity.loc[clock[3], "exit"] = True
    book, _ = run({"EQ": equity}, ["EQ"], cap=0.5)
    # Entry is at the end of bar 1. Exit at the end of bar 3 earns through bar 3.
    np.testing.assert_allclose(book.margin_accrual_base, [0, 0, 0.1, 0.1, 0])
    np.testing.assert_allclose(book.equity_margin_accrual_base, book.margin_accrual_base)
    rates = pd.Series([0.5, 0.2, 0.01, 0.02, 0.03], index=clock)
    # First close excludes all flows in bar 1, including its unusually high rate.
    periods = [{"period": "sample", "start_close": clock[2], "end_close": clock[4]}]
    rows = pd.DataFrame(_fixed_order_cells(book, rates, periods, "volonly")).set_index(
        ["idle_yield_on", "margin_yield_on"]
    )
    both = rows.loc[(True, True)]
    assert both.margin_interest_bp == pytest.approx(30.0)
    assert both.equity_margin_interest_bp == pytest.approx(30.0)
    assert both.crypto_margin_interest_bp == pytest.approx(0.0)
    idle_bp = (book.idle_accrual_base.loc[clock[2:4]] * rates.loc[clock[2:4]]).sum() * 10000
    assert both.idle_interest_bp == pytest.approx(idle_bp)
    assert both.period_return_pct == pytest.approx((idle_bp + 30) / 100)
    assert rows.loc[(False, False), "period_return_pct"] == pytest.approx(0)
    assert rows.loc[(True, False), "total_interest_bp"] == pytest.approx(idle_bp)
    assert rows.loc[(False, True), "total_interest_bp"] == pytest.approx(30)


def test_buidl_effective_apy_recovers_provider_daily_accrual(monkeypatch):
    from finda_perp.experiments import common_capital_carry as carry

    daily = 0.00012
    apy = np.expm1(365 * np.log1p(daily))
    clock = pd.date_range("2026-06-08", periods=24, freq="h", tz="UTC")
    monkeypatch.setattr(carry, "load_empirical_rwa_hourly", lambda _pool, _times: np.full(len(clock), apy))
    assert (1 + carry.buidl_hourly_return(clock)).prod() - 1 == pytest.approx(daily, abs=1e-14)
