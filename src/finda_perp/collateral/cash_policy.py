"""Additional cash per dollar of intended short exposure at the order decision."""
from statistics import NormalDist

import numpy as np
import pandas as pd


def replenishment_hours(times):
    """Hours to the first open Fedwire hour on or after a 24h cash review."""
    from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask

    times = pd.DatetimeIndex(times)
    if times.empty or times.tz is None or times.has_duplicates or not times.is_monotonic_increasing:
        raise ValueError("Expected unique chronological timezone-aware decision hours")
    times = times.tz_convert("UTC")
    if not times.equals(times.floor("h")):
        raise ValueError("Expected hourly decisions")
    due = times + pd.Timedelta(hours=24)
    grid = pd.date_range(due[0], due[-1] + pd.Timedelta(days=7), freq="h")
    eligible = grid[build_fedwire_hourly_mask(pd.Series(grid))]
    arrival = eligible[eligible.searchsorted(due)]
    return (arrival - times) / pd.Timedelta(hours=1)


def horizon_risk_rates(times, mark_close):
    """Lagged 480-hour mark volatility, scaled to the running maximum at 95%."""
    times = pd.DatetimeIndex(times)
    hours = replenishment_hours(times)
    mark = pd.Series(np.asarray(mark_close, dtype=float), index=times).asfreq("h")
    returns = mark.where(np.isfinite(mark) & (mark > 0)).pct_change(fill_method=None)
    sigma = returns.rolling(480, min_periods=480).std(ddof=1).shift(1).reindex(times)
    return sigma.to_numpy() * np.sqrt(np.asarray(hours)) * NormalDist().inv_cdf(0.975)
