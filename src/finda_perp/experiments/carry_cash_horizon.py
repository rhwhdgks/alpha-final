"""Fixed-inventory cash stress to the next US close on the ex-SOXL carry book.

This is a price-only, per-sleeve cash budget for restoring initial short equity
after a mark loss. It neither simulates trading/settlement nor estimates an
actual maintenance-margin call or the effect of changing ledger cash on NAV.
"""
from __future__ import annotations

from statistics import NormalDist

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_tradfi import build_nyse_trading_dates_2026, us_market_close_utc
from finda_perp.experiments.crypto_carry_overlay import run_crypto
from finda_perp.experiments.equity_carry_overlay import run_equity
from finda_perp.experiments.joint_carry_overlay import CLOCK, ROOT

OUT = ROOT / "results" / "runs" / "carry_cash_horizon"
HISTORY_HOURS = 480
BAR_LENGTH = pd.offsets.Hour()
# A driftless arithmetic Brownian price approximation: 95th percentile of
# the running maximum = Phi^-1(1 - .05/2) * sigma * sqrt(horizon).
RUNNING_MAX_FACTOR = NormalDist().inv_cdf(0.975)


def reference_book():
    end = pd.Timestamp("2026-11-20 20:00Z")
    crypto, _ = run_crypto(collateral="BUIDL", buffer=0.02, end=end)
    equity, _ = run_equity(collateral="BUIDL", buffer=0.02, end=end, include_soxl=False)
    clocks = pd.DatetimeIndex(equity.loc[equity.is_us_close, "time"].unique()).sort_values()
    dates = build_nyse_trading_dates_2026("2026-05-18", "2026-11-20")
    scheduled_bars = pd.DatetimeIndex([us_market_close_utc(day) - BAR_LENGTH for day in dates])
    if not clocks.equals(scheduled_bars):
        raise ValueError("Observed decision bars differ from the scheduled NYSE closes")
    columns = ["time", "symbol", "short_qty", "mark_close", "nav", "ex_cash"]
    components = []
    for size, frame in [(5, crypto), (10, equity)]:
        held = frame.loc[frame.policy == "volonly", columns].copy()
        if held.symbol.nunique() != size or held.symbol.eq("SOXL").any():
            raise ValueError("Unexpected ex-SOXL investment universe")
        held["weight"] = 0.5 / size
        components.append(held)
    return pd.concat(components).set_index(["time", "symbol"]).sort_index(), clocks


def measure(book, clocks):
    prices = book.mark_close.unstack().sort_index()
    if not prices.index.equals(pd.date_range(prices.index[0], prices.index[-1], freq="h")):
        raise ValueError("Expected an unbroken UTC hourly grid")
    # At the decision the starting bar has closed. Only its completed return
    # and earlier hourly returns enter the forecast.
    vol = prices.where(prices > 0).pct_change(fill_method=None).rolling(
        HISTORY_HOURS, min_periods=HISTORY_HOURS
    ).std(ddof=1)
    rows = []
    for start, end in zip(clocks[:-1], clocks[1:]):
        elapsed = (end - start).total_seconds() / 3600
        hours = int(elapsed)
        snapshot = book.xs(start, level="time")
        if (snapshot.nav <= 0).any() or snapshot[["nav", "short_qty", "ex_cash", "weight"]].isna().any().any():
            raise ValueError("Missing opening account state")
        active = snapshot.loc[snapshot.short_qty > 0]
        path = prices.loc[start:end, active.index]
        if elapsed != hours or len(path) != hours + 1 or not np.isfinite(path.to_numpy()).all() or (path <= 0).any().any():
            raise ValueError(f"Missing or invalid mark in frozen-inventory interval starting {start}")
        loss = (path - path.iloc[0]).mul(active.short_qty).clip(lower=0)
        estimates = vol.loc[start, active.index]
        ready = bool(np.isfinite(estimates.to_numpy()).all())
        # Budgets are sized per active, separately funded sleeve (no transfers).
        budgets = {
            "zero": 0.0 * active.nav,
            "fixed_2pct": 0.02 * active.nav,
            "fixed_5pct": 0.05 * active.nav,
            "observed_exchange_cash": active.ex_cash,
        }
        if ready:
            risk_cash = active.short_qty * path.iloc[0] * estimates * np.sqrt(hours) * RUNNING_MAX_FACTOR
            budgets["vol_95pct_max"] = risk_cash
            # Reallocate the same total cash at this decision in proportion
            # to active sleeve NAV, isolating cross-sectional cash allocation.
            active_nav = active.nav.dot(active.weight)
            matched_fraction = risk_cash.dot(active.weight) / active_nav if active_nav > 0 else 0.0
            budgets["uniform_same_cash"] = matched_fraction * active.nav
        wealth = snapshot.nav.dot(snapshot.weight)
        for name, cash in budgets.items():
            above = (loss - cash).clip(lower=0)
            max_gap = float(above.mul(active.weight).sum(axis=1).max()) / wealth
            rows.append({
                "end": end + BAR_LENGTH, "start": start + BAR_LENGTH,
                "period": "primary" if end <= CLOCK[-1] else "extension",
                "horizon_hours": hours, "rule": name, "prior_vol_ready": ready,
                "active_sleeves": len(active), "exceeded_sleeves": int((above.max() > 1e-12).sum()),
                "cash_pct_nav": 100 * float(cash.dot(active.weight)) / wealth,
                "peak_uncovered_pct_nav": 100 * max_gap,
            })
    return pd.DataFrame(rows)


def summarize(paths):
    rows = []
    for sample, panel in [("all", paths), ("matched", paths[paths.prior_vol_ready])]:
        if sample == "all":
            panel = panel[~panel.rule.isin(["vol_95pct_max", "uniform_same_cash"])]
        for (period, rule), group in panel.groupby(["period", "rule"], sort=False):
            active = group[group.active_sleeves > 0]
            peaks = active.peak_uncovered_pct_nav
            rows.append({
                "sample": sample, "period": period, "rule": rule,
                "first_start": group.start.min(), "last_end": group.end.max(),
                "sessions": len(group), "active_sessions": len(active),
                "active_sleeve_intervals": int(active.active_sleeves.sum()),
                "exceeded_sleeve_intervals": int(active.exceeded_sleeves.sum()),
                "sessions_with_gap": int((peaks > 1e-10).sum()),
                "mean_open_cash_pct_nav": active.cash_pct_nav.mean(),
                "mean_peak_gap_pct_nav": peaks.mean(),
                "max_peak_gap_pct_nav": peaks.max(),
            })
    return pd.DataFrame(rows)


def main():
    paths = measure(*reference_book())
    summary = summarize(paths)
    OUT.mkdir(parents=True, exist_ok=True)
    paths.to_csv(OUT / "sessions.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
