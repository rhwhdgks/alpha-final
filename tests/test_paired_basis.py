import gzip
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments import paired_basis as replay
from finda_perp.experiments.basis_protocol import cost_bp, markets, sessions

DAY = pd.Timestamp("2026-09-01", tz="UTC")


def test_frozen_calendar_and_cost_units():
    days = sessions()
    assert len(days) == 86 and len(days[days >= replay.LATER]) == 12
    assert list(days[days.day == 1].month) == [9, 10, 12]
    assert not days.isin(pd.date_range("2026-10-26", "2026-11-01", tz="UTC")).any()
    assert len(set(replay.files())) == 546
    assert markets("AAPL", DAY) == ("AAPLBUSDT", "AAPLUSDT")
    assert markets("BTC", DAY)[1] == "BTCUSDT_260925"
    assert markets("ETH", days[-1])[1] == "ETHUSDT_261225"
    assert cost_bp(2e6) == pytest.approx(30 + 5.5 + 400 / 365)
    assert cost_bp(2e6, 23) == pytest.approx(30 + 3.5 + 400 * 24 / 365)
    assert cost_bp(1e5) == pytest.approx(30 + 400 / 365)
    grid = replay.clock(DAY)
    assert replay.utc(replay.triggers(grid)[-1]).startswith("2026-09-01T19:57:58")
    assert len(replay.triggers(grid)) == 14219


def test_missing_and_equal_cost_break_a_run():
    s = replay.summary(np.array([4., 4., np.nan, 4., 3., 4., -1.]), 3)
    assert (s["paired"], s["positive"], s["above"], s["longest_s"]) == (6, 5, 4, 2)


@pytest.mark.parametrize("spot", [True, False])
def test_direction_adverse_prices_and_trade_units(tmp_path, spot):
    f = tmp_path / "trade.zip"
    second = DAY.value // 10**9
    ts = second * (10**6 if spot else 1000)
    records = [(100, False), (101, False), (103, True), (104, True)]
    with ZipFile(f, "w") as z:
        z.writestr("trade.csv", "".join(f"{i},{p},10,0,0,{ts+i},{b}\n"
                                         for i, (p, b) in enumerate(records)))
    prices = replay.trade_side(f, DAY, spot)
    assert prices.to_dict() == {second: 101 if spot else 103}
    with pytest.raises(ValueError):
        replay.trade_side(f, DAY, not spot)


def test_replay_uses_past_receipt_and_exchange_time_and_keeps_top(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "CACHE", tmp_path)
    f = tmp_path / "tardis/binance/book_snapshot_25/2026/09/01/NVDABUSDT.csv.gz"
    f.parent.mkdir(parents=True)
    header = [f"{side}[{i}].{field}" for i in range(25)
              for side in ("asks", "bids") for field in ("price", "amount")]
    def make_line(exchange, receipt, price):
        cols = [str(x) for i in range(25) for x in [price+i, 10, price-1-i, 10]]
        cols[8] = ""
        return f"binance,NVDABUSDT,{exchange},{receipt}," + ",".join(cols) + "\n"
    with gzip.open(f, "wt") as stream:
        stream.write("exchange,symbol,timestamp,local_timestamp," + ",".join(header) + "\n")
        stream.write(make_line(100, 120, 101))
        stream.write(make_line(150, 160, 201))
    book, _ = replay.snapshots("binance", "NVDABUSDT", DAY, [119, 120, 159, 160, 1000150])
    np.testing.assert_allclose(book[:, 0, 0], [np.nan, 101, 101, 201, np.nan])
    assert np.isnan(book[1, 2:, 0]).all()


def test_vwap_consumes_only_needed_levels_and_no_extrapolation():
    b = np.array([[[101, 2, 99, 1], [102, 1, 98, 1]]], dtype=float)
    price, depth = replay.vwap(b, np.array([2.5]), True)
    assert price[0] == pytest.approx(101.2) and depth[0] == 3
    assert np.isnan(replay.vwap(b, np.array([2.5]), False)[0][0])


def path_data():
    g = replay.clock(DAY)[:65]
    s, f = (np.tile(np.asarray(row, dtype=float), (2*len(g), 1, 1))
            for row in ([100, 5, 99.9, 5], [101.1, 5, 101, 5]))
    stamps = [np.repeat(g, 2)[:, None].repeat(2, axis=1)] * 2
    return g, (s, f), stamps


@pytest.mark.parametrize("idx,reason", [(0, "initial_depth"), (120, "funded_depth"),
                                        (121, "arrival_depth")])
def test_fixed_first_signal_no_retry(idx, reason):
    g, books, stamps = path_data()
    books[0][idx, 0, 1] = 1
    result = replay.quote_path(g, books, stamps, 0, 2, 30, True)
    assert result["status"] == reason and not result["passed"]


def test_exit_after_arrival_uses_opposite_sides_and_preserves_loss():
    g, books, stamps = path_data()
    r = replay.quote_path(g, books, stamps, 0, 2, 30, True)
    assert r["exit_reason"] == "timeout" and not r["passed"]
    assert r["spread_after_budget_bp"] == pytest.approx(-50)
    books[1][122, 0, :] = [99.9, 5, 99.8, 5]
    books[1][123, 0, :] = [100.1, 5, 100, 5]
    r = replay.quote_path(g, books, stamps, 0, 2, 30, True)
    assert r["exit_reason"] == "converged" and r["passed"]
    assert r["spread_after_budget_bp"] == pytest.approx(50)
    books[1][123, 0, 1] = 1
    r = replay.quote_path(g, books, stamps, 0, 2, 30, True)
    assert r["status"] == "exit_depth" and "spread_after_budget_bp" not in r
    assert replay.quote_path(g, books, stamps, 0, 2, 30, False)["status"] == "dated_entry_only"


def test_replication_counts_dates_not_tickers_or_small_size():
    rows = [dict(size=2_000_000, market="equity", day="09-01", segment="early",
                 passed=True, above=1, status="closed")] * 3
    rows.append(dict(rows[0], size=100_000, day="12-01", segment="later"))
    assert not replay.replication(pd.DataFrame(rows)).advance.iloc[0]
    rows.append(dict(rows[-1], size=2_000_000))
    assert replay.replication(pd.DataFrame(rows)).advance.iloc[0]
