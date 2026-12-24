"""Audit fixed-order BUIDL income, turnover, execution-cost headroom and valuation clocks.

Run after `python -m finda_perp.experiments.common_capital_carry`. Extra costs
apply per executed dollar, on both legs. The linear sensitivity holds the
observed orders, quantities and collateral balances fixed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments.common_capital_carry import HOUR, OUT, buidl_hourly_return
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols


def _traded_notional(orders: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> float:
    """Measure trades booked after the starting NAV through the last close."""
    accepted = orders.loc[orders.kind.ne("rejected")].copy()
    paired = accepted.kind.isin(["enter", "resize", "exit", "terminal", "emergency_deleverage"])
    if not (paired | accepted.kind.isin(["unwind", "liquidation"])).all():
        raise ValueError("Unknown order kind")
    if "bar_open_ts" in accepted.columns and accepted["bar_open_ts"].notna().all():
        bar_open = pd.to_datetime(accepted["bar_open_ts"], utc=True, format="ISO8601")
        include = (bar_open >= start) & (bar_open < end)
    else:
        # Legacy 9-column fallback: a liquidation dated exactly on start/end boundary needs its phase.
        fill_utc = pd.to_datetime(accepted["fill_ts"], utc=True, format="ISO8601")
        if (accepted.kind.eq("liquidation") & fill_utc.isin([start, end])).any():
            raise ValueError("Liquidation at a measurement boundary requires its execution phase")
        opening = ~accepted.symbol.isin(invested_equity_symbols()) & ~accepted.kind.isin(
            ["terminal", "liquidation"]
        )
        include = ((fill_utc > start) | (opening & fill_utc.eq(start))) & (
            (fill_utc < end) | (~opening & fill_utc.eq(end))
        )
    traded = accepted.loc[include]
    legs = pd.concat(
        [
            traded.loc[traded.kind.ne("liquidation"), ["qty", "spot_price"]].rename(
                columns={"spot_price": "price"}
            ),
            traded.loc[traded.kind.ne("unwind"), ["qty", "perp_price"]].rename(
                columns={"perp_price": "price"}
            ),
        ],
        ignore_index=True,
    )
    if not np.isfinite(legs[["price", "qty"]]).all().all() or (legs.price <= 0).any() or (legs.qty < 0).any():
        raise ValueError("Invalid executed quantity or price")
    return float((legs.qty * legs.price).sum())


def _mdd(nav: pd.Series) -> float:
    return 100 * float((nav / nav.cummax() - 1).min())


def _paired_interval(nav: pd.Series, benchmark: pd.Series, block: int = 5) -> tuple[float, float]:
    """Full-window return difference in pp; prior study rule, paired US sessions."""
    paired = pd.concat([nav, benchmark], axis=1).pct_change(fill_method=None).iloc[1:]
    if not np.isfinite(paired).all().all() or len(paired) < block:
        raise ValueError("Incomplete common-close paths")
    n = len(paired)
    starts = np.random.default_rng(42).integers(n, size=(10000, int(np.ceil(n / block))))
    pick = ((starts[:, :, None] + np.arange(block)) % n).reshape(len(starts), -1)[:, :n]
    returns = paired.to_numpy()
    diff = 100 * ((1 + returns[pick, 0]).prod(axis=1) - (1 + returns[pick, 1]).prod(axis=1))
    low, high = np.percentile(diff, [2.5, 97.5])
    return float(low), float(high)


def run(directory: Path = OUT) -> pd.DataFrame:
    session_nav = pd.read_csv(directory / "session_nav.csv", parse_dates=["close_ts"])
    benchmark = (
        session_nav.loc[session_nav.strategy.eq("token_only") & session_nav.collateral.eq("BUIDL")]
        .set_index("close_ts")
        .nav
    )
    if len(benchmark) != 131 or not benchmark.index.is_unique or not benchmark.index.is_monotonic_increasing:
        raise ValueError("Expected 131 unique chronological US close valuations")
    fixed = pd.read_csv(directory / "fixed_order_yield.csv")
    fixed = fixed.loc[fixed.period.eq("full") & fixed.idle_yield_on & fixed.margin_yield_on].set_index(
        "strategy"
    )
    start, end = benchmark.index[[0, -1]]
    passive_return = benchmark.iloc[-1] / benchmark.iloc[0] - 1
    rows = []
    close_nav_by_strategy: dict[str, pd.Series] = {}
    for strategy, cell in fixed.iterrows():
        hourly = pd.read_csv(
            directory / f"{strategy}_usdt_hourly.csv", parse_dates=["bar_open_ts"]
        ).set_index("bar_open_ts")
        orders = pd.read_csv(directory / f"{strategy}_usdt_orders.csv", parse_dates=["fill_ts"])
        hourly = hourly.loc[start - HOUR : end - HOUR].copy()
        expected = pd.date_range(start - HOUR, end - HOUR, freq="h")
        if not hourly.index.equals(expected) or hourly.idle_yield.ne(0).any():
            raise ValueError("Expected continuous zero-yield reference book")
        # The hourly starting snapshot already includes trades at the first
        # equity auction. No interest from that bar belongs in this window.
        rates = buidl_hourly_return(hourly.index)
        earnings = ((hourly.idle_accrual_base + hourly.margin_accrual_base) * rates).cumsum()
        nav = hourly.nav + (earnings - earnings.iloc[0])
        nav.index = hourly.index + HOUR
        close_nav = nav.loc[benchmark.index]
        close_nav_by_strategy[strategy] = close_nav
        base = close_nav.iloc[0]
        total_return = close_nav.iloc[-1] / base - 1
        if not np.isclose(100 * total_return, cell.period_return_pct, atol=1e-10, rtol=0):
            raise ArithmeticError("Reconstructed return differs from fixed-order attribution")
        turnover = _traded_notional(orders, start, end) / base
        if turnover <= 0:
            raise ValueError("Execution-cost headroom undefined without trades")
        delta_bp = (total_return - passive_return) * 10000
        low, high = _paired_interval(close_nav, benchmark)
        rows.append(
            {
                "strategy": strategy,
                "start_close": start,
                "end_close": end,
                "both_yield_return_pct": total_return * 100,
                "passive_return_pct": passive_return * 100,
                "premium_over_passive_bp": delta_bp,
                "traded_notional_both_legs_per_start_nav": turnover,
                "additional_1bp_per_leg_return_drag_bp": turnover,
                "breakeven_additional_bps_per_traded_dollar": delta_bp / turnover,
                "both_yield_hourly_marked_mdd_pct": _mdd(nav),
                "both_yield_us_close_mdd_pct": _mdd(close_nav),
                "excess_return_5session_paired_ci95_low_pp": low,
                "excess_return_5session_paired_ci95_high_pp": high,
                "opening_auction_bar_fees_bp_start_nav": float(hourly.iloc[0].fees / base * 10000),
                "window_fees_bp_start_nav": float(hourly.iloc[1:].fees.sum() / base * 10000),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(directory / "execution_audit.csv", index=False)

    # Consistent paired circular block bootstrap DIRECTLY on the two-balance-yield daily NAV paths
    boot_rows = []
    pairs = [
        ("volonly", "token_only", close_nav_by_strategy["volonly"], benchmark),
        ("fixed4", "token_only", close_nav_by_strategy["fixed4"], benchmark),
        ("crowding", "token_only", close_nav_by_strategy["crowding"], benchmark),
        ("volonly", "fixed4", close_nav_by_strategy["volonly"], close_nav_by_strategy["fixed4"]),
        ("volonly", "crowding", close_nav_by_strategy["volonly"], close_nav_by_strategy["crowding"]),
    ]
    for strat_a, strat_b, nav_a, nav_b in pairs:
        low, high = _paired_interval(nav_a, nav_b, block=5)
        obs = 100.0 * ((nav_a.iloc[-1] / nav_a.iloc[0] - 1.0) - (nav_b.iloc[-1] / nav_b.iloc[0] - 1.0))
        boot_rows.append(
            {
                "treatment": strat_a,
                "control": strat_b,
                "path": "fixed_order_both_yield",
                "block_sessions": 5,
                "draws": 10000,
                "seed": 42,
                "observed_pp": obs,
                "ci95_low_pp": low,
                "ci95_high_pp": high,
            }
        )
    pd.DataFrame(boot_rows).to_csv(directory / "paired_bootstrap_both_yield.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT, help="Existing common-capital run directory")
    print(run(parser.parse_args().directory).to_string(index=False))
