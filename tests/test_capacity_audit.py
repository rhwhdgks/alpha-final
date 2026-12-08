"""Unit tests for orderbook walk-the-book slippage and AUM capacity audit."""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.common_capital_capacity_audit import (
    _attach_bars,
    _load_l2_snapshot,
    _solve_target_aum,
    _window_orders,
    sqrt_impact_bp,
    walk_orderbook_slippage_bp,
)


def test_walk_orderbook_sell_and_buy_exact_vwap_slippage():
    mid = 100.0
    bids = [[99.9, 10.0], [99.8, 20.0]]
    asks = [[100.1, 10.0], [100.2, 20.0]]

    s_bp, exh = walk_orderbook_slippage_bp(bids, mid, 1000.0, "sell")
    assert not exh
    assert s_bp == pytest.approx(10.0, abs=1e-10)

    s_bp2, exh2 = walk_orderbook_slippage_bp(bids, mid, 2000.0, "sell")
    assert not exh2
    assert s_bp2 == pytest.approx(15.0, abs=1e-10)

    b_bp, exhb = walk_orderbook_slippage_bp(asks, mid, 2000.0, "buy")
    assert not exhb
    assert b_bp == pytest.approx(15.0, abs=1e-10)

    s_bp3, exh3 = walk_orderbook_slippage_bp(bids, mid, 4000.0, "sell")
    assert exh3
    assert s_bp3 > 15.0


def test_sqrt_impact_scales_monotonically_with_notional():
    c1 = sqrt_impact_bp(1e5, 1e7, 0.005, half_spread_bp=0.5, y_coeff=0.7)
    c4 = sqrt_impact_bp(4e5, 1e7, 0.005, half_spread_bp=0.5, y_coeff=0.7)
    assert (c4 - 0.5) == pytest.approx(2.0 * (c1 - 0.5), rel=1e-12)
    assert np.isfinite(c1) and c1 > 0.5


def test_missing_bar_and_crossed_book_raise_errors(tmp_path):
    t0 = pd.Timestamp("2026-06-08 19:00:00+00:00")
    t1 = pd.Timestamp("2026-06-08 20:00:00+00:00")
    df = pd.DataFrame([{"perp_sym": "COINUSDT", "bar_open_ts": t1}])
    bar_stats = {"COINUSDT": pd.DataFrame({"qvol": [1e6], "vol_1h": [0.005]}, index=[t0])}
    with pytest.raises(KeyError, match="Missing exact realized bar"):
        _attach_bars(df, bar_stats)

    bad_snap = tmp_path / "crossed.json"
    bad_snap.write_text(
        json.dumps(
            {
                "captured_utc": "2026-12-08T08:33:54Z",
                "symbols": {"COINUSDT": {"bids": [[101.0, 5.0]], "asks": [[100.0, 5.0]]}},
            }
        )
    )
    with pytest.raises(ValueError, match="Crossed top-of-book"):
        _load_l2_snapshot(bad_snap)


def test_out_of_bracket_breakeven_returns_nan_and_window_boundary_matches_spec():
    start = pd.Timestamp("2026-05-18 20:00:00+00:00")
    end = pd.Timestamp("2026-05-20 20:00:00+00:00")
    orders = pd.DataFrame(
        [
            # Equity auction at start_close is excluded (already in start NAV)
            {"fill_ts": start, "symbol": "SPY", "kind": "enter", "qty": 1.0, "spot_price": 100.0, "perp_price": 100.0, "short_before": 0.0, "short_target": 1.0},
            # Crypto open fill at start_close IS included
            {"fill_ts": start, "symbol": "BTCUSDT", "kind": "enter", "qty": 0.01, "spot_price": 10000.0, "perp_price": 10000.0, "short_before": 0.0, "short_target": 0.01},
            # Equity terminal at end_close IS included
            {"fill_ts": end, "symbol": "SPY", "kind": "terminal", "qty": 1.0, "spot_price": 100.0, "perp_price": 100.0, "short_before": 1.0, "short_target": 0.0},
        ]
    )
    tr = _window_orders(orders, start, end)
    assert len(tr) == 2
    assert set(tr["symbol"]) == {"BTCUSDT", "SPY"}
    # Equity terminal bar_open_ts is end - 1h; crypto open bar_open_ts is start
    assert tr.loc[tr.symbol == "SPY", "bar_open_ts"].iloc[0] == end - pd.Timedelta(hours=1)
    assert tr.loc[tr.symbol == "BTCUSDT", "bar_open_ts"].iloc[0] == start

    tr["qvol"] = 1e9
    tr["vol_1h"] = 0.005
    books = {
        "BTCUSDT": {"mid": 10000.0, "half_spread_bp": 0.01, "bids": [[9999.0, 1e6]], "asks": [[10001.0, 1e6]]},
        "SPYUSDT": {"mid": 100.0, "half_spread_bp": 0.1, "bids": [[99.9, 1e6]], "asks": [[100.1, 1e6]]},
    }
    # Impossibly tiny target (below lo=$10k cost) or NaN target returns NaN, not boundary
    assert np.isnan(_solve_target_aum(tr, 1.0, 1e-6, "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))
    assert np.isnan(_solve_target_aum(tr, 1.0, float("nan"), "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))
    # Impossibly huge target (above hi=$5bn cost) returns NaN, not boundary
    assert np.isnan(_solve_target_aum(tr, 1.0, 1e9, "hist_1h", books, {"SPYUSDT": 0.2}, {}, 0.0, 0.7))
