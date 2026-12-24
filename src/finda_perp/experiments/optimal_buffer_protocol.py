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

from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask


@dataclass(frozen=True)
class DynamicBufferSpec:
    """Strictly causal volatility x Fedwire-closure rule-based cash buffer.

    At bar `t`, using ONLY completed mark prices strictly prior to `t` (`<= t - 1`)
    and the deterministic official Fedwire closure duration starting at `t + 1`:

        b_t* = clip(exposure_factor * z_quantile * sigma_1h_{t-1} * sqrt(tau_closed(t)),
                    b_min, b_max)

    where `tau_closed(t) = max(min_horizon_hours, consecutive_closed_hours_starting_at(t + 1))`.
    During an active Fedwire closure (`wire_open[t] == False`), the target carries forward
    the pre-close target until Fedwire reopens (`sweep()` is inactive off-wire).
    Note: `z_quantile = 2.3263` is a pre-registered normal-quantile scaling constant (not a
    calibrated empirical 1% account-depletion probability).
    """

    vol_window_hours: int = 480        # 20-day trailing hourly realized mark volatility
    vol_min_periods: int = 72          # 3-day warm-up minimum
    z_quantile: float = 2.326347874    # 99% one-sided standard normal scaling constant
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
# - Stress: 2021-04-01 .. 2024-03-31 (DTB3 - 20bp continuous hourly accrual, matching crypto_dynamic_collateral.py)
# - Main: 2024-04-01 .. 2026-10-31 (DTB3 - 20bp continuous hourly accrual, matching crypto_dynamic_collateral.py)
# - USYC_Published: 2025-07-25 .. 2026-10-31 (464d exact Ethereum USYC NAV oracle prints)
# - USYC_Published_UniformAccrual: 464d USYC economic accrual sensitivity distributing each
#     inter-report compounded return evenly across elapsed hours to eliminate Monday lump-sum
#     weekend-sweep timing artifacts (ex-post accrual-timing sensitivity; exact cumulative NAV).
STUDY_WINDOWS: tuple[tuple[str, str, str, str], ...] = (
    ("Stress", "2021-04-01 00:00:00+00:00", "2024-03-31 23:00:00+00:00", "dtb3_proxy"),
    ("Main", "2024-04-01 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "dtb3_proxy"),
    ("USYC_Published", "2025-07-25 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "usyc_oracle"),
    ("USYC_Published_UniformAccrual", "2025-07-25 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "usyc_uniform"),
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
# 2. instant_24x7_pool: atomic 24/7 USDC redemption pool (wire_open = True every hour;
#    fixed-leverage availability sensitivity holding Krestenko_Fedwire_AlphaL schedules constant)
ARRIVAL_SCENARIOS: tuple[str, ...] = ("official_fedwire", "instant_24x7_pool")

# Bootstrap inference parameters (moving-block bootstrap, MBB30, matching crypto_dynamic_collateral.py)
BOOTSTRAP_BLOCK_DAYS: int = 30
BOOTSTRAP_REPS: int = 5000
BOOTSTRAP_SEED: int = 42
ES_ALPHA: float = 0.975  # 97.5% Expected Shortfall (exact fixed tail mass 2.5% of daily returns)


def build_extended_fedwire_series(clock: pd.DatetimeIndex, pad_days: int = 7) -> pd.Series:
    """Build contiguous hourly UTC Fedwire-open series padded on both sides of `clock`."""
    if not len(clock) or clock.tz is None:
        raise ValueError("clock must be a non-empty timezone-aware DatetimeIndex")
    ext_idx = pd.date_range(
        clock[0].floor("h") - pd.Timedelta(days=pad_days),
        clock[-1].ceil("h") + pd.Timedelta(days=pad_days),
        freq="h",
        tz="UTC",
    )
    return pd.Series(build_fedwire_hourly_mask(pd.Series(ext_idx)), index=ext_idx, dtype=bool)


def usyc_uniform_accrual_hourly(report: pd.DataFrame, clock: pd.DatetimeIndex) -> pd.Series:
    """Distribute each inter-report USYC NAV return uniformly across elapsed hours.

    Preserves the exact cumulative compounded USYC return over every pair of consecutive
    on-chain reports inside `clock` while removing the Monday lump-sum weekend-accrual spike
    (where 3 days of repo accrual post on a single Monday UTC hour). Used explicitly as an
    economic accrual-timing sensitivity alongside exact oracle timestamps.
    """
    if not len(clock) or clock.tz is None or not clock.equals(pd.date_range(clock[0], periods=len(clock), freq="h")):
        raise ValueError("Expected contiguous timezone-aware hourly clock")
    rep = report.sort_values("published").copy()
    rep["hour"] = pd.to_datetime(rep["published"], utc=True).dt.floor("h")
    # Deduplicate same-hour updates by taking final report per hour
    rep = rep.drop_duplicates("hour", keep="last").reset_index(drop=True)
    # Identify all report intervals overlapping `clock`
    hours = rep["hour"].to_list()
    ret_col = "return_rate" if "return_rate" in rep.columns else "return"
    rets = rep[ret_col].astype(float).to_list()
    out = pd.Series(0.0, index=clock, dtype=float)
    clock_set_start, clock_set_end = clock[0], clock[-1]
    # Handle the first report if it falls inside `clock` and carries a finite return
    if len(hours) > 0 and clock_set_start <= hours[0] <= clock_set_end and np.isfinite(rets[0]):
        n_h0 = int(round((hours[0] - clock_set_start).total_seconds() / 3600.0)) + 1
        if n_h0 > 0:
            out.loc[clock_set_start : hours[0]] = float(np.expm1(np.log1p(rets[0]) / n_h0))
    for i in range(1, len(hours)):
        t_prev = hours[i - 1]
        t_curr = hours[i]
        r_tot = rets[i]
        if not np.isfinite(r_tot) or t_curr <= t_prev:
            continue
        # Only distribute reports whose publication falls inside `clock` (exact match to oracle-print accrual set).
        if t_curr < clock_set_start or t_curr > clock_set_end:
            continue
        seg_start = max(t_prev + pd.Timedelta(hours=1), clock_set_start)
        seg_end = min(t_curr, clock_set_end)
        if seg_start > seg_end:
            continue
        # Use exact in-clock elapsed hour count so full-window compounded return equals exact oracle cumulative return
        # even on the first report whose prior report timestamp predates `clock[0]`.
        n_h = int(round((seg_end - seg_start).total_seconds() / 3600.0)) + 1
        if n_h <= 0:
            continue
        r_h = float(np.expm1(np.log1p(r_tot) / n_h))
        out.loc[seg_start:seg_end] = r_h
    return out


def compute_fedwire_forward_closure_hours(
    clock: pd.DatetimeIndex,
    wire_open_full: pd.Series,
    min_horizon_hours: float = 2.0,
) -> pd.Series:
    """Return deterministic Fedwire closure duration starting at `t + 1` for each hour `t`.

    Pure calendar function (depends only on official Fedwire open/close schedule, zero market data).
    Requires `wire_open_full` to be a contiguous hourly UTC series covering `clock` (padded beyond
    `clock[-1]` so boundary weekends reflect true full closure durations).
    """
    full_idx = wire_open_full.index
    if (
        not len(full_idx)
        or not full_idx.is_unique
        or full_idx.tz is None
        or not full_idx.equals(pd.date_range(full_idx[0], periods=len(full_idx), freq="h"))
        or wire_open_full.isna().any()
    ):
        raise ValueError("wire_open_full must be a complete contiguous hourly timezone-aware Series")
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
      Evaluates the off-wire carry-forward on the full continuous history prior to slicing
      to `clock` so windows starting during a weekend preserve the prior Friday pre-close target.
    """
    if mark_close_frame.empty:
        raise ValueError("mark_close_frame cannot be empty")
    mc = mark_close_frame.sort_index().astype(float)
    if mc.index.tz is None or not mc.index.is_unique:
        raise ValueError("mark_close_frame must have a unique timezone-aware DatetimeIndex")
    if (mc <= 0).any().any():
        raise ValueError("mark_close_frame must contain strictly positive prices")

    # Build a common contiguous hourly index covering the overlap of mark history and clock
    full_start = min(mc.index[0], clock[0])
    full_end = max(mc.index[-1], clock[-1])
    full_clock = pd.date_range(full_start, full_end, freq="h", tz="UTC")
    # Ensure wire_open_full covers full_clock; if wire_open_full is narrower (e.g. unit test), restrict to its overlap
    eval_start = max(full_clock[0], wire_open_full.index[0])
    eval_end = min(full_clock[-1], wire_open_full.index[-1])
    eval_clock = pd.date_range(eval_start, eval_end, freq="h", tz="UTC")
    if not clock.isin(eval_clock).all():
        raise ValueError("wire_open_full does not cover all timestamps in clock")

    mc_grid = mc.reindex(eval_clock)
    log_rets = np.log(mc_grid / mc_grid.shift(1))
    # Cross-sectional RMS of trailing 1h log-return volatility, shifted by 1 bar for strict causality
    per_sym_vol = log_rets.rolling(spec.vol_window_hours, min_periods=spec.vol_min_periods).std(ddof=1)
    rms_vol = np.sqrt((per_sym_vol ** 2).mean(axis=1))
    lagged_vol = rms_vol.shift(1)
    if lagged_vol.isna().any():
        exp_vol = np.sqrt((log_rets.expanding(min_periods=2).std(ddof=1) ** 2).mean(axis=1)).shift(1)
        lagged_vol = lagged_vol.fillna(exp_vol).ffill().fillna(0.006)

    tau_h = compute_fedwire_forward_closure_hours(eval_clock, wire_open_full, spec.min_horizon_hours)
    raw = spec.exposure_factor * spec.z_quantile * lagged_vol * np.sqrt(tau_h)
    clipped = raw.clip(lower=spec.b_min, upper=spec.b_max)
    # Hold target steady during Fedwire-closed hours across full history before slicing to `clock`
    wire_c = wire_open_full.reindex(eval_clock).to_numpy(dtype=bool)
    vals = clipped.to_numpy(dtype=float).copy()
    for i in range(1, len(vals)):
        if not wire_c[i]:
            vals[i] = vals[i - 1]
    full_series = pd.Series(vals, index=eval_clock, dtype=float, name="dynamic_buffer_target")
    return full_series.reindex(clock)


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
    """Return daily Expected Shortfall at `alpha` (exact fixed tail mass `(1 - alpha)` in %).

    Includes day-1 return from initial `NAV = 1.0` (consistent with bootstrap daily log returns)
    and uses exact fractional tail weighting so ties at the quantile do not distort tail mass.
    """
    if not 0.5 < alpha < 1.0:
        raise ValueError("alpha must be in (0.5, 1.0)")
    daily_nav = nav.resample("1D").last().dropna()
    if len(daily_nav) == 0:
        return 0.0
    prev = daily_nav.shift(1).fillna(1.0)
    rets = ((daily_nav / prev) - 1.0).to_numpy(dtype=float)
    n = len(rets)
    tail_mass = (1.0 - alpha) * n
    s_rets = np.sort(rets)
    k_full = int(np.floor(tail_mass))
    rem = tail_mass - k_full
    if k_full == 0:
        return float(s_rets[0] * 100.0)
    tail_sum = float(s_rets[:k_full].sum())
    if rem > 1e-12 and k_full < n:
        tail_sum += rem * float(s_rets[k_full])
    return float((tail_sum / tail_mass) * 100.0)
