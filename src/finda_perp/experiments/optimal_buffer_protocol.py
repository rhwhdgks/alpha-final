"""Frozen pre-registered protocol for the M3 Optimal Cash Buffer Study.

All buffer grids, causal dynamic quantile formula constants, evaluation windows,
arrival-delay scenarios, and paired inference rules are frozen BEFORE running
the OU common-capital buffer study. No parameter tuning is performed after
observing backtest outcomes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DynamicBufferSpec:
    """Strictly causal volatility x Fedwire-closure quantile cash buffer.

    At bar `t`, using ONLY completed mark prices strictly prior to `t` (`<= t - 1`)
    and the deterministic official Fedwire closure duration starting at `t + 1`:

        b_t* = clip(exposure_factor * z_quantile * sigma_1h_{t-1} * sqrt(tau_closed(t)),
                    b_min, b_max)

    where `tau_closed(t) = max(min_horizon_hours, consecutive_closed_hours_starting_at(t + 1))`.
    During an active Fedwire closure (`wire_open[t] == False`), the target carries forward
    the pre-close target until Fedwire reopens (`sweep()` is inactive off-wire).
    """

    vol_window_hours: int = 480        # 20-day trailing hourly realized mark volatility
    vol_min_periods: int = 72          # 3-day warm-up minimum
    z_quantile: float = 2.326347874    # 99% one-sided standard normal quantile
    exposure_factor: float = 0.50      # Net top-up sensitivity after isolated-margin cushion
    min_horizon_hours: float = 2.0     # Routine weekday Fedwire maintenance (19:00-21:00 ET)
    b_min: float = 0.015               # 1.5% weekday operational cash floor
    b_max: float = 0.120               # 12.0% hard cap to prevent over-hoarding cash


# Frozen static cash buffer grid (fractions of NAV)
STATIC_BUFFER_GRID: tuple[float, ...] = (0.00, 0.02, 0.05, 0.075, 0.10)
BASELINE_BUFFER: float = 0.05

# Frozen causal dynamic quantile buffer parameters
DYNAMIC_BUFFER_SPEC = DynamicBufferSpec()

# Frozen evaluation windows (matching existing repository benchmark windows)
# - Stress: 2021-04-01 .. 2024-03-31 (DTB3 - 15bp)
# - Main: 2024-04-01 .. 2026-10-31 (DTB3 - 15bp)
# - USYC_Published: 2025-07-25 .. 2026-10-31 (464d observed Ethereum USYC NAV oracle)
# - Pre_USYC_Main: 2024-04-01 .. 2025-07-24 (non-overlapping prior window for USYC causal control)
STUDY_WINDOWS: tuple[tuple[str, str, str, str], ...] = (
    ("Stress", "2021-04-01 00:00:00+00:00", "2024-03-31 23:00:00+00:00", "dtb3_proxy"),
    ("Main", "2024-04-01 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "dtb3_proxy"),
    ("USYC_Published", "2025-07-25 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "usyc_oracle"),
)
PRE_USYC_PRIOR_WINDOW: tuple[str, str] = (
    "2024-04-01 00:00:00+00:00",
    "2025-07-24 23:00:00+00:00",
)

# Frozen OES baseline ledger terms (identical to crypto_ou_carry.py)
CUSTODY_BP_BASE: float = 25.0
HAIRCUT_BASE: float = 0.02
CAP_PER_SYMBOL: float = 0.25
REBALANCE_DEADBAND: float = 0.20
AUM_USD_BASE: float = 1e7
IMPACT_Y_BASE: float = 0.7

# Cash-arrival sensitivity scenarios:
# 1. official_fedwire: standard Fedwire calendar (token transfers blocked during closures)
# 2. instant_24x7_pool: atomic 24/7 USDC redemption pool (wire_open = True every hour)
ARRIVAL_SCENARIOS: tuple[str, ...] = ("official_fedwire", "instant_24x7_pool")

# Bootstrap inference parameters
BOOTSTRAP_BLOCK_DAYS: int = 30
BOOTSTRAP_REPS: int = 5000
BOOTSTRAP_SEED: int = 42
ES_ALPHA: float = 0.975  # 97.5% Expected Shortfall (mean of worst 2.5% daily returns)


def compute_fedwire_forward_closure_hours(
    clock: pd.DatetimeIndex,
    wire_open_full: pd.Series,
    min_horizon_hours: float = 2.0,
) -> pd.Series:
    """Return deterministic Fedwire closure duration starting at `t + 1` for each hour `t`.

    Pure calendar function (depends only on official Fedwire open/close schedule, zero market data).
    - If `t + 1` is Fedwire-closed, counts consecutive closed hours from `t + 1` forward.
    - While Fedwire is already closed at `t`, carries forward the pre-close closure length until reopen.
    - Bounded below by `min_horizon_hours`.
    """
    if not wire_open_full.index.is_monotonic_increasing:
        raise ValueError("wire_open_full index must be monotonic increasing")
    full_idx = wire_open_full.index
    w = wire_open_full.to_numpy(dtype=bool)
    n = len(w)
    # Consecutive closed hours starting at position i (0 if w[i] is True)
    closed_from = np.zeros(n, dtype=float)
    for i in range(n - 1, -1, -1):
        if not w[i]:
            closed_from[i] = 1.0 + (closed_from[i + 1] if i + 1 < n else 0.0)
    # Forward closure starting at t + 1; carry pre-close length across closed hours
    tau = np.full(n, float(min_horizon_hours), dtype=float)
    active_closure = float(min_horizon_hours)
    for i in range(n):
        if w[i]:
            nxt_closed = closed_from[i + 1] if (i + 1) < n else 0.0
            active_closure = max(float(min_horizon_hours), nxt_closed)
            tau[i] = active_closure
        else:
            tau[i] = max(float(min_horizon_hours), active_closure, closed_from[i])
    s = pd.Series(tau, index=full_idx, dtype=float)
    out = s.reindex(clock)
    if out.isna().any():
        raise ValueError("wire_open_full does not cover all timestamps in clock")
    return out


def compute_causal_dynamic_buffer(
    mark_close_frame: pd.DataFrame,
    wire_open_full: pd.Series,
    clock: pd.DatetimeIndex,
    spec: DynamicBufferSpec = DYNAMIC_BUFFER_SPEC,
) -> pd.Series:
    """Build strictly causal hourly target cash buffer series `b_t*` aligned to `clock`.

    Strict causality guarantee:
      At bar `t`, volatility uses ONLY `mark_close` values at timestamps `<= t - 1`
      (`shift(1)` applied AFTER rolling std on 1h log returns). Mutating any price at
      hour `>= t` leaves `b_s*` unchanged for all `s <= t`.
    """
    if mark_close_frame.empty:
        raise ValueError("mark_close_frame cannot be empty")
    mc = mark_close_frame.sort_index().astype(float)
    log_rets = np.log(mc / mc.shift(1))
    # Cross-sectional RMS of trailing 1h log-return volatility, shifted by 1 bar for strict causality
    per_sym_vol = log_rets.rolling(spec.vol_window_hours, min_periods=spec.vol_min_periods).std(ddof=1)
    # Equal-weight portfolio RMS hourly volatility across available symbols
    rms_vol = np.sqrt((per_sym_vol ** 2).mean(axis=1))
    # Strictly lagged: bar `t` only sees completed bars `<= t - 1`
    lagged_vol = rms_vol.shift(1).reindex(clock)
    if lagged_vol.isna().any():
        # Warm-up fallback: use strictly prior expanding RMS vol, or 0.006/hr (~3%/day) if no prior bars exist
        exp_vol = np.sqrt((log_rets.expanding(min_periods=2).std(ddof=1) ** 2).mean(axis=1)).shift(1).reindex(clock)
        lagged_vol = lagged_vol.fillna(exp_vol).ffill().fillna(0.006)

    tau_h = compute_fedwire_forward_closure_hours(clock, wire_open_full, spec.min_horizon_hours)
    raw = spec.exposure_factor * spec.z_quantile * lagged_vol * np.sqrt(tau_h)
    clipped = raw.clip(lower=spec.b_min, upper=spec.b_max)
    # Hold target steady during Fedwire-closed hours (matches pre-close sweep)
    wire_c = wire_open_full.reindex(clock).to_numpy(dtype=bool)
    vals = clipped.to_numpy(dtype=float).copy()
    for i in range(1, len(vals)):
        if not wire_c[i]:
            vals[i] = vals[i - 1]
    return pd.Series(vals, index=clock, dtype=float, name="dynamic_buffer_target")


def count_shortfall_episodes(shortfall_series: pd.Series, eps: float = 1e-12) -> tuple[int, int]:
    """Return `(distinct_contiguous_episodes, distinct_utc_days)` with `margin_shortfall > eps`."""
    active = (shortfall_series.to_numpy(dtype=float) > eps)
    if not active.any():
        return 0, 0
    starts = active & np.r_[True, ~active[:-1]]
    n_episodes = int(starts.sum())
    n_days = int(pd.DatetimeIndex(shortfall_series.index[active]).normalize().nunique())
    return n_episodes, n_days


def expected_shortfall_daily(nav: pd.Series, alpha: float = ES_ALPHA) -> float:
    """Return daily Expected Shortfall (mean of worst `(1 - alpha)` daily simple returns, in %)."""
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha must be in (0.5, 1.0)")
    daily_nav = nav.resample("1D").last().dropna()
    rets = daily_nav.pct_change().dropna().to_numpy(dtype=float)
    if len(rets) == 0:
        return 0.0
    q = float(np.quantile(rets, 1.0 - alpha))
    tail = rets[rets <= q]
    if len(tail) == 0:
        tail = np.array([rets.min()])
    return float(tail.mean() * 100.0)
