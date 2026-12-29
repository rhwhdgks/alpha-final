"""③ P0-Fixed Two-Account Perpetual-Spot Carry Simulator & 2×2 Collateral Decomposition.

Implements strict causal execution, mark-only liquidation, and exact collateral accounting:
  1. Strict causal execution: signal from bar t-1 close executes at bar t open (`fill_ts > decision_ts`).
  2. Mark-only liquidation: checked strictly against `M_high`, never `max(M_high, F_close)`; missing
     mark bars are counted rather than filled with trade close.
  3. Exact funding ordering: funding settled at bar open (`00/08/16 UTC`) BEFORE bar-open trades and
     intrabar liquidation checks, and never discarded on liquidation bars.
  4. Exact entry & piecewise rebalancing budget: `q = W / (S + F/(L*(1-h)) + cS*S + cF*F)` so
     effective initial leverage is strictly `L` (not `L * F/S`), and fees hit NAV immediately.
  5. Causal post-liquidation spot unwind: removes synthetic `S_liq = F_liq*(S_prev/F_prev)` ratio;
     spot leg unwinds causally at next bar open (`S_open[t+1]`) with taker + slippage cost.
  6. Exact elapsed-hour rebalancing + optional official Fedwire transfer delay (`fedwire_rebal_delay`).
  7. Excess-return Sharpe (`std(ret - rf, ddof=1)`), initial NAV included, explicit dollar attribution,
     and end-of-sample close-out fee adjustment.

Compact modeling assumptions (documented in configs & summary manifest):
  - Fixed MMR (`0.5%`, stress `1.0%`), isolated margin forfeiture (unpledged haircut reserve retained),
    and fixed fee-tier rates (`low/medium/high`).
  - Pre-2024 tokenized treasury yield uses counterfactual `DTB3 - fee_drag`; OES terms (`h=2%`,
    custody `25bp`) and BFUSD snapshot APR are parameterized scenarios.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from finda_perp.collateral.buffer import max_safe_leverage_short
from finda_perp.collateral.calendar import build_fedwire_open_dates
from finda_perp.evaluation import excess_sharpe
from finda_perp.strategies.arb_replication import FEE_TIERS, HOURS_PER_YEAR, KAPPA_ANN, compute_rho


@dataclass(frozen=True)
class CollateralSpec:
    name: str
    idle_yield_mode: str         # "zero", "tt", "aave_proxy", "bfusd", "rwusd", "fixed"
    margin_yield_mode: str       # "zero", "tt", "bfusd", "rwusd", "fixed"
    haircut: float = 0.0         # h in [0, 1); effective margin = M * (1 - h)
    fee_drag_ann: float = 0.0015 # e.g. 15bp USTB / 45bp OES BUIDL (20bp+25bp)
    fixed_idle_apr: float = 0.0
    fixed_margin_apr: float = 0.0
    margin_yield_to_spot: bool = False  # True for RWUSD (rewards credited to spot account)
    fedwire_rebal_delay: bool = False   # True for external redemption-path tokens (BUIDL/USYC non-OES)
    fedwire_block_entry: Optional[bool] = None  # None -> inherits fedwire_rebal_delay; False -> block rebal top-up only
    pool_covers_rebal: bool = False     # True if instant on-chain pool covers Fedwire-closed top-ups
    is_scenario_assumption: bool = False


def default_collateral_suite() -> Dict[str, CollateralSpec]:
    """Standard 2×2 decomposition cells + institutional benchmarks & Fedwire delay path."""
    return {
        "USDT_0_0": CollateralSpec(
            name="USDT (0% idle / 0% margin)",
            idle_yield_mode="zero",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0,
        ),
        "TT_MarginOnly_0_1": CollateralSpec(
            name="TT Margin-Only (0% idle / TT margin)",
            idle_yield_mode="zero",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0015,
            is_scenario_assumption=True,
        ),
        "TT_IdleOnly_1_0": CollateralSpec(
            name="TT Idle-Only (TT idle / 0% margin)",
            idle_yield_mode="tt",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0015,
        ),
        "TT_Full_1_1_Ideal": CollateralSpec(
            name="TT Full Ideal (TT idle / TT margin, h=2%, -15bp)",
            idle_yield_mode="tt",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0015,
            is_scenario_assumption=True,
        ),
        "OES_BUIDL_Scenario": CollateralSpec(
            name="OES BUIDL Scenario (TT idle+margin, h=2%, -45bp)",
            idle_yield_mode="tt",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0045,  # 20bp fund + 25bp custody assumption
            is_scenario_assumption=True,
        ),
        "TT_IdleOnly_FedwireDelay": CollateralSpec(
            name="TT Redemption Path (TT idle -15bp / 0% margin + Official Fedwire delay)",
            idle_yield_mode="tt",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0015,
            fedwire_rebal_delay=True,
            fedwire_block_entry=True,
            pool_covers_rebal=False,
        ),
        "TT_IdleOnly_FedwireRebalOnly": CollateralSpec(
            name="TT Redemption Path (TT idle -15bp / 0% margin + Fedwire rebal-topup delay only)",
            idle_yield_mode="tt",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0015,
            fedwire_rebal_delay=True,
            fedwire_block_entry=False,
            pool_covers_rebal=False,
        ),
        "BFUSD_Internal_Base": CollateralSpec(
            name="BFUSD Internal (2.93% snap / exchange credit exposed)",
            idle_yield_mode="bfusd",
            margin_yield_mode="bfusd",
            haircut=0.001,  # CVR 99.9%
            fee_drag_ann=0.0,
            fixed_idle_apr=0.0293,
            fixed_margin_apr=0.0293,
            is_scenario_assumption=True,
        ),
        "BFUSD_Internal_Bear0": CollateralSpec(
            name="BFUSD Bear Stress (0% yield / exchange credit exposed)",
            idle_yield_mode="zero",
            margin_yield_mode="zero",
            haircut=0.001,
            fee_drag_ann=0.0,
        ),
        "RWUSD_Internal": CollateralSpec(
            name="RWUSD Internal (T-bill - 25bp, CVR 99.9%, yield->spot)",
            idle_yield_mode="rwusd",
            margin_yield_mode="rwusd",
            haircut=0.001,
            fee_drag_ann=0.0025,
            margin_yield_to_spot=True,
            is_scenario_assumption=True,
        ),
        "Aave_Idle_USDT_Margin": CollateralSpec(
            name="Aave External Idle (empirical/proxy / 0% margin)",
            idle_yield_mode="aave_proxy",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0050,
            is_scenario_assumption=True,
        ),
    }


def _resolve_hourly_rates(
    dtb3_ann: np.ndarray,
    spec: CollateralSpec,
    aave_ann: Optional[np.ndarray] = None,
    custom_idle_ann: Optional[np.ndarray] = None,
    custom_margin_ann: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (idle_rate_ann, margin_rate_ann) arrays strictly non-negative."""
    n = len(dtb3_ann)

    def _one(mode: str, fixed_val: float, custom_arr: Optional[np.ndarray]) -> np.ndarray:
        if mode == "zero":
            return np.zeros(n, dtype=float)
        if mode in ("tt", "rwusd"):
            return np.maximum(0.0, dtb3_ann - spec.fee_drag_ann)
        if mode == "bfusd":
            return np.full(n, max(0.0, fixed_val), dtype=float)
        if mode == "empirical":
            if custom_arr is None:
                raise ValueError("custom_idle_ann / custom_margin_ann required for empirical yield mode")
            if not np.all(np.isfinite(custom_arr)):
                raise ValueError("Empirical yield series contains NaN (bfill forbidden)")
            return np.maximum(0.0, custom_arr - spec.fee_drag_ann)
        if mode == "aave_proxy":
            if aave_ann is not None:
                return np.where(
                    np.isfinite(aave_ann),
                    np.maximum(0.0, aave_ann),
                    np.maximum(0.0, dtb3_ann - spec.fee_drag_ann),
                )
            return np.maximum(0.0, dtb3_ann - spec.fee_drag_ann)
        if mode == "fixed":
            return np.full(n, max(0.0, fixed_val), dtype=float)
        raise ValueError(f"Unknown yield mode: {mode}")

    return (
        _one(spec.idle_yield_mode, spec.fixed_idle_apr, custom_idle_ann),
        _one(spec.margin_yield_mode, spec.fixed_margin_apr, custom_margin_ann),
    )


def build_fedwire_hourly_mask(times: pd.Series) -> np.ndarray:
    """Return boolean mask (len == len(times)) where official Fedwire Funds Service is open.

    Official Fedwire Funds operating hours:
      Opens 21:00 ET on the evening preceding a Fedwire business day, closes 19:00 ET on that day.
    Uses local calendar date arithmetic (naive date + 1 day) to avoid spring-DST 24h day-skip bugs.
    """
    ts = pd.to_datetime(times, utc=True)
    fed_open = build_fedwire_open_dates(
        (ts.iloc[0] - pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
        (ts.iloc[-1] + pd.Timedelta(days=4)).strftime("%Y-%m-%d"),
    )
    fed_open_set = set(fed_open.strftime("%Y-%m-%d"))
    et_times = ts.dt.tz_convert("America/New_York")
    et_dates = et_times.dt.strftime("%Y-%m-%d")
    et_next_dates = (pd.to_datetime(et_dates) + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    et_hours = et_times.dt.hour.to_numpy()
    return np.array(
        [
            ((d in fed_open_set) and (hr < 19)) or ((nd in fed_open_set) and (hr >= 21))
            for d, nd, hr in zip(et_dates, et_next_dates, et_hours)
        ],
        dtype=bool,
    )


def build_fedwire_preclose_mask(
    times: pd.Series,
    min_closure_hours: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Identify the last Fedwire-open hour immediately preceding a long closure (>= min_closure_hours).

    Distinguishes true weekend/holiday closures (~50h or ~74h) from routine weekday 2h maintenance
    (19:00–21:00 ET). Returns `(preclose_exec_mask, closure_hours_after)`.
    """
    ts = pd.to_datetime(times, utc=True)
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=float)

    # Evaluate on an exact continuous hourly calendar grid extending ±120h beyond series bounds
    t_start = ts.iloc[0].floor("h") - pd.Timedelta(hours=120)
    t_end = ts.iloc[-1].ceil("h") + pd.Timedelta(hours=120)
    full_grid = pd.date_range(t_start, t_end, freq="1h", tz="UTC")
    open_grid = build_fedwire_hourly_mask(pd.Series(full_grid))

    # Backward pass: hours until next open from each closed hour
    g_n = len(full_grid)
    closed_run = np.zeros(g_n, dtype=int)
    for i in range(g_n - 1, -1, -1):
        if not open_grid[i]:
            closed_run[i] = 1 + (closed_run[i + 1] if i + 1 < g_n else 0)
        else:
            closed_run[i] = 0

    grid_preclose = np.zeros(g_n, dtype=bool)
    grid_dur = np.zeros(g_n, dtype=float)
    for i in range(g_n - 1):
        if open_grid[i] and (not open_grid[i + 1]) and closed_run[i + 1] >= min_closure_hours:
            grid_preclose[i] = True
            grid_dur[i] = float(closed_run[i + 1])

    grid_idx = pd.Series(np.arange(g_n), index=full_grid)
    pos = grid_idx.reindex(ts.dt.floor("h")).to_numpy()
    valid = np.isfinite(pos)
    pre_mask = np.zeros(n, dtype=bool)
    dur_arr = np.zeros(n, dtype=float)
    iv = pos[valid].astype(int)
    pre_mask[valid] = grid_preclose[iv]
    dur_arr[valid] = grid_dur[iv]
    return pre_mask, dur_arr


def build_dynamic_buffer_schedule(
    times: pd.Series,
    base_buffer: float = 0.0,
    weekend_buffer: float = 0.05,
    min_closure_hours: int = 12,
) -> np.ndarray:
    """Build deterministic Fedwire-calendar exchange USDC buffer schedule (zero look-ahead).

    Holds `base_buffer` during normal Fedwire-open weekdays and steps up to `weekend_buffer` on the
    last Fedwire-open hour preceding any long closure (>= `min_closure_hours`, i.e., weekends and
    Fedwire holidays) through the end of that closure, then sweeps back to `base_buffer` on reopen.
    """
    if not (0.0 <= base_buffer < 1.0) or not (0.0 <= weekend_buffer < 1.0):
        raise ValueError("Buffer ratios must be in [0, 1)")
    ts = pd.to_datetime(times, utc=True)
    n = len(ts)
    if n == 0:
        return np.zeros(0, dtype=float)

    t_start = ts.iloc[0].floor("h") - pd.Timedelta(hours=120)
    t_end = ts.iloc[-1].ceil("h") + pd.Timedelta(hours=120)
    full_grid = pd.date_range(t_start, t_end, freq="1h", tz="UTC")
    open_grid = build_fedwire_hourly_mask(pd.Series(full_grid))

    g_n = len(full_grid)
    buf_grid = np.full(g_n, float(base_buffer), dtype=float)
    i = 0
    while i < g_n:
        if not open_grid[i]:
            j = i
            while j < g_n and (not open_grid[j]):
                j += 1
            if (j - i) >= min_closure_hours:
                if i > 0:
                    buf_grid[i - 1] = float(weekend_buffer)  # last open hour before closure
                buf_grid[i:j] = float(weekend_buffer)
            i = j
        else:
            i += 1

    grid_idx = pd.Series(np.arange(g_n), index=full_grid)
    pos = grid_idx.reindex(ts.dt.floor("h")).to_numpy()
    valid = np.isfinite(pos)
    out = np.full(n, float(base_buffer), dtype=float)
    out[valid] = buf_grid[pos[valid].astype(int)]
    return out


def compute_vol_only_leverage_schedule(
    df: pd.DataFrame,
    k_sigma: float = 6.0,
    mmr: float = 0.005,
    vol_window_hours: int = 480,
    min_periods: int = 72,
    l_min: float = 1.0,
    l_max: float = 10.0,
    weekend_horizon_mult: float = 1.0,
    min_closure_hours: int = 12,
) -> np.ndarray:
    """Compute strictly causal bar-close target short leverage schedule using exact isolated-margin bounds.

    At bar `s` close, uses ONLY `F_close[0..s]` to estimate trailing realized daily volatility:
      sigma_d[s] = sqrt(24) * std(log(F_close / F_close.shift(1)), window=vol_window_hours)
      L_target[s] = clip(max_safe_leverage_short(k_sigma * mult * sigma_d[s], mmr), l_min, l_max)
    The simulator reads `schedule[t - 1]` when executing at bar `t` OPEN (`available_at <= decision_ts < fill_ts`).

    If `weekend_horizon_mult > 1.0`, applies the multiplier ONLY on decision bar `s = t - 1` when
    bar `t` is the last Fedwire-open hour before a long (>= `min_closure_hours`) weekend/holiday closure
    (NEVER on routine Mon–Thu 19:00–21:00 ET maintenance).
    """
    if k_sigma <= 0.0:
        raise ValueError("k_sigma must be positive")
    if l_min < 1.0 or l_max < l_min:
        raise ValueError("Require 1.0 <= l_min <= l_max")

    f_close = pd.to_numeric(df["F_close"], errors="coerce")
    log_ret = np.log(f_close / f_close.shift(1))
    sigma_d = log_ret.rolling(vol_window_hours, min_periods=min_periods).std(ddof=1) * np.sqrt(24.0)
    sigma_arr = sigma_d.to_numpy(dtype=float)

    n = len(df)
    mult_arr = np.ones(n, dtype=float)
    if weekend_horizon_mult > 1.0 and "time" in df.columns and n >= 2:
        pre_close_exec, _ = build_fedwire_preclose_mask(df["time"], min_closure_hours=min_closure_hours)
        mult_arr[:-1] = np.where(pre_close_exec[1:], float(weekend_horizon_mult), 1.0)

    sched = np.full(n, float(l_min), dtype=float)
    for s in range(n):
        sig = sigma_arr[s]
        if np.isfinite(sig) and sig > 1e-8:
            adverse_move = float(k_sigma * mult_arr[s] * sig)
            l_raw = max_safe_leverage_short(adverse_move, mmr)
            sched[s] = float(np.clip(l_raw, l_min, l_max))
        else:
            sched[s] = float(l_min)
    return sched


def simulate_carry_p0_fixed(
    df: pd.DataFrame,
    leverage: float = 3.0,
    spec: CollateralSpec | None = None,
    tier: str = "low",
    rebal_hours: Optional[float] = 24.0,
    mmr: float = 0.005,
    taker_spot: float = 0.001,
    liq_slip: float = 0.001,
    cooldown_hours: float = 24.0,
    initial_wealth: float = 1.0,
    aave_ann: Optional[np.ndarray] = None,
    custom_idle_ann: Optional[np.ndarray] = None,
    custom_margin_ann: Optional[np.ndarray] = None,
    leverage_schedule: Optional[np.ndarray] = None,
    pre_fedwire_close_rebal: bool = False,
    exchange_buffer_target: float = 0.0,
    exchange_buffer_schedule: Optional[np.ndarray] = None,
    allow_spot_proceeds_for_topup: bool = False,
    force_two_bucket: bool = False,
    spot_unwind_mode: str = "next_bar_open",
    deployment_scale: Optional[np.ndarray] = None,
    reserve_per_notional: Optional[np.ndarray] = None,
) -> Tuple[dict, pd.DataFrame]:
    """Run P0-fixed long-spot / short-perp hourly carry simulation.

    Required columns in `df` (sorted ascending by UTC `time`):
      `time`, `S_open`, `S_close`, `F_open`, `F_close`, `M_open`, `M_high`, `fr`, `has_funding`, `dtb3`.
      Optional: `funding_mark`, `mark_missing`.
    `reserve_per_notional[t]` is a precomputed, already-lagged rate for the
    opening fill at t. The funded position targets rate × trade notional in
    separate zero-interest exchange cash on entry and scheduled rebalances.
    """
    if leverage <= 0.0:
        raise ValueError("leverage must be positive")
    if tier not in FEE_TIERS:
        raise ValueError(f"Unknown fee tier: {tier}")
    if spec is None:
        spec = default_collateral_suite()["USDT_0_0"]
    if not (0.0 <= spec.haircut < 1.0):
        raise ValueError("haircut must be in [0, 1)")
    if mmr < 0.0 or mmr >= 1.0:
        raise ValueError("mmr must be in [0, 1)")
    if not (0.0 <= exchange_buffer_target < 1.0):
        raise ValueError("exchange_buffer_target must be in [0, 1)")
    if spot_unwind_mode not in ("next_bar_open", "barrier_synced"):
        raise ValueError("spot_unwind_mode must be 'next_bar_open' or 'barrier_synced'")

    n = len(df)
    if n < 3:
        raise ValueError("Need at least 3 hourly bars")

    if exchange_buffer_schedule is not None:
        buf_sched = np.asarray(exchange_buffer_schedule, dtype=float)
        if len(buf_sched) != n:
            raise ValueError(f"exchange_buffer_schedule length ({len(buf_sched)}) must match df length ({n})")
        if np.any(~np.isfinite(buf_sched)) or np.any(buf_sched < 0.0) or np.any(buf_sched >= 1.0):
            raise ValueError("exchange_buffer_schedule must contain values in [0, 1)")
    else:
        buf_sched = np.full(n, float(exchange_buffer_target), dtype=float)
    if reserve_per_notional is not None:
        reserve_per_notional = np.asarray(reserve_per_notional, dtype=float)
        if (reserve_per_notional.shape != (n,) or np.any(np.isinf(reserve_per_notional))
                or np.any(reserve_per_notional < 0.0)):
            raise ValueError("reserve_per_notional must contain one nonnegative rate or NaN per bar")
        if exchange_buffer_target != 0 or exchange_buffer_schedule is not None or allow_spot_proceeds_for_topup:
            raise ValueError("Notional cash reserves require separate accounts and replace the NAV-based buffer")
    use_two_bucket = bool(
        force_two_bucket
        or exchange_buffer_target > 0.0
        or exchange_buffer_schedule is not None
        or allow_spot_proceeds_for_topup
        or reserve_per_notional is not None
    )
    scale_sched = None
    if deployment_scale is not None:
        scale_sched = np.asarray(deployment_scale, dtype=float)
        if scale_sched.shape != (n,) or not np.all((scale_sched > 0.0) & (scale_sched <= 1.0)):
            raise ValueError("deployment_scale must contain one scale in (0, 1] per decision bar")
        if not use_two_bucket or allow_spot_proceeds_for_topup:
            raise ValueError("deployment scaling requires separate external idle and exchange cash accounts")

    c_s, c_f = FEE_TIERS[tier]
    threshold = KAPPA_ANN * 2.0 * (c_s + c_f)
    h = spec.haircut

    times = pd.to_datetime(df["time"], utc=True)
    ts_ns = times.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    hour_ns = 3600 * 1_000_000_000

    S_open = df["S_open"].to_numpy(dtype=float)
    S_close = df["S_close"].to_numpy(dtype=float)
    S_high = df["S_high"].to_numpy(dtype=float) if "S_high" in df.columns else np.maximum(S_open, S_close)
    S_low = df["S_low"].to_numpy(dtype=float) if "S_low" in df.columns else np.minimum(S_open, S_close)
    F_open = df["F_open"].to_numpy(dtype=float)
    F_close = df["F_close"].to_numpy(dtype=float)
    M_open = df["M_open"].to_numpy(dtype=float) if "M_open" in df.columns else F_open.copy()
    M_high = df["M_high"].to_numpy(dtype=float)
    fr_arr = df["fr"].fillna(0.0).to_numpy(dtype=float)
    has_fund = df["has_funding"].fillna(False).to_numpy(dtype=bool)
    f_mark = (
        df["funding_mark"].to_numpy(dtype=float)
        if "funding_mark" in df.columns
        else np.full(n, np.nan)
    )
    dtb3 = df["dtb3"].to_numpy(dtype=float)
    mark_miss = (
        df["mark_missing"].to_numpy(dtype=bool)
        if "mark_missing" in df.columns
        else (~np.isfinite(M_high))
    )

    if leverage_schedule is not None:
        lev_sched = np.asarray(leverage_schedule, dtype=float)
        if len(lev_sched) != n:
            raise ValueError(f"leverage_schedule length ({len(lev_sched)}) must match df length ({n})")
        if np.any(~np.isfinite(lev_sched)) or np.any(lev_sched <= 0.0):
            raise ValueError("leverage_schedule must contain finite positive values")
    else:
        lev_sched = None

    block_rebal = bool(spec.fedwire_rebal_delay and not spec.pool_covers_rebal)
    block_entry = bool(
        (spec.fedwire_block_entry if spec.fedwire_block_entry is not None else spec.fedwire_rebal_delay)
        and not spec.pool_covers_rebal
    )
    need_fed_cal = pre_fedwire_close_rebal or block_rebal or block_entry or use_two_bucket
    fedwire_calendar_open = build_fedwire_hourly_mask(times) if need_fed_cal else np.ones(n, dtype=bool)
    fedwire_rebal_available = fedwire_calendar_open if block_rebal else np.ones(n, dtype=bool)
    fedwire_entry_available = fedwire_calendar_open if block_entry else np.ones(n, dtype=bool)
    fedwire_sweep_open = fedwire_calendar_open if (block_rebal or block_entry) else np.ones(n, dtype=bool)

    if pre_fedwire_close_rebal and n >= 2:
        pre_fedwire_close_bar, _ = build_fedwire_preclose_mask(times, min_closure_hours=12)
    else:
        pre_fedwire_close_bar = np.zeros(n, dtype=bool)

    rho = compute_rho(
        pd.Series(S_close),
        pd.Series(F_close),
        pd.Series(dtb3),
    ).to_numpy(dtype=float)

    r_idle_ann, r_margin_ann = _resolve_hourly_rates(
        dtb3,
        spec,
        aave_ann=aave_ann,
        custom_idle_ann=custom_idle_ann,
        custom_margin_ann=custom_margin_ann,
    )

    # Portfolio state
    if use_two_bucket:
        exchange_cash = float(buf_sched[0]) * float(initial_wealth)
        idle_cash = float(initial_wealth) - exchange_cash
    else:
        exchange_cash = 0.0
        idle_cash = float(initial_wealth)
    spot_qty = 0.0
    perp_qty = 0.0
    margin_principal = 0.0
    perp_cash = 0.0
    f_entry = 0.0
    active = False
    pending_spot_unwind = False
    last_rebal_ns = -1
    cooldown_until_ns = -1

    # Counters & Attribution
    n_entries = 0
    n_normal_exits = 0
    n_liquidations = 0
    n_rebalances = 0
    n_rebal_delayed_episodes = 0
    n_entry_delayed_episodes = 0
    n_buffer_rescues = 0
    tot_buffer_injected = 0.0
    in_rebal_delay_episode = False
    in_entry_delay_episode = False
    n_mark_missing_active = 0
    n_fund_liq_open = 0
    n_open_gap_liq = 0
    liq_events = []

    tot_fees = 0.0
    tot_funding = 0.0
    tot_idle_yield = 0.0
    tot_margin_yield = 0.0
    tot_liq_loss = 0.0

    nav_arr = np.empty(n, dtype=float)
    cum_funding_pnl = np.empty(n, dtype=float)
    cum_fees = np.empty(n, dtype=float)
    active_arr = np.zeros(n, dtype=bool)
    pending_unwind_arr = np.zeros(n, dtype=bool)
    liq_arr = np.zeros(n, dtype=bool)
    ret_arr = np.zeros(n, dtype=float)
    idle_bal_arr = np.zeros(n, dtype=float)
    ex_cash_bal_arr = np.zeros(n, dtype=float)
    margin_bal_arr = np.zeros(n, dtype=float)
    idle_yield_arr = np.zeros(n, dtype=float)
    unfilled_margin_arr = np.zeros(n, dtype=float)
    unfilled_amount_arr = np.zeros(n, dtype=float)
    buf_rescue_arr = np.zeros(n, dtype=bool)
    rebal_delay_start_arr = np.zeros(n, dtype=bool)
    target_lev_arr = np.full(n, float(leverage), dtype=float)
    short_to_nav_arr = np.zeros(n, dtype=float)
    short_qty_arr = np.zeros(n, dtype=float)
    active_lev_sum = 0.0
    active_lev_count = 0
    current_target_lev = float(leverage)
    applied_buf_target = float(buf_sched[0])
    pending_liq_event_idx: Optional[int] = None

    prev_nav = float(initial_wealth)
    last_s_price = float(S_close[0]) if np.isfinite(S_close[0]) else float(S_open[0])
    last_f_price = float(F_close[0]) if np.isfinite(F_close[0]) else float(F_open[0])

    def _record_and_liquidate(liq_type: str, t_idx: int, p_ref_open: float, barrier_p: float) -> None:
        nonlocal idle_cash, exchange_cash, spot_qty, perp_qty, margin_principal, perp_cash
        nonlocal active, pending_spot_unwind, in_rebal_delay_episode, n_liquidations
        nonlocal tot_liq_loss, tot_fees, cooldown_until_ns, pending_liq_event_idx

        perp_eq_pre_m = max(0.0, margin_principal * (1.0 - h) + perp_cash)
        eff_open = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - p_ref_open)
        eff_lev_open = (perp_qty * p_ref_open / eff_open) if (eff_open > 1e-12 and p_ref_open > 0.0) else float("inf")
        tot_liq_loss += perp_eq_pre_m
        idle_cash += h * margin_principal
        q_spot_liq = spot_qty
        margin_principal = 0.0
        perp_cash = 0.0
        perp_qty = 0.0
        active = False
        in_rebal_delay_episode = False
        n_liquidations += 1
        liq_arr[t_idx] = True
        cooldown_until_ns = int(ts_ns[t_idx]) + int((cooldown_hours + 1.0) * hour_ns)

        unwind_p = float("nan")
        unwind_fee = float("nan")
        unwind_time = ""
        if spot_unwind_mode == "barrier_synced" and q_spot_liq > 0.0:
            if liq_type == "intrabar" and np.isfinite(S_open[t_idx]) and np.isfinite(F_open[t_idx]) and F_open[t_idx] > 0.0 and np.isfinite(barrier_p):
                raw_s = S_open[t_idx] * (barrier_p / F_open[t_idx])
                s_lo = S_low[t_idx] if np.isfinite(S_low[t_idx]) else min(S_open[t_idx], S_close[t_idx])
                s_hi = S_high[t_idx] if np.isfinite(S_high[t_idx]) else max(S_open[t_idx], S_close[t_idx])
                unwind_p = float(np.clip(raw_s, s_lo, s_hi))
            elif np.isfinite(S_open[t_idx]) and S_open[t_idx] > 0.0:
                unwind_p = float(S_open[t_idx])
            if np.isfinite(unwind_p) and unwind_p > 0.0:
                gross = q_spot_liq * unwind_p
                cost = gross * (taker_spot + liq_slip)
                if use_two_bucket:
                    exchange_cash += gross - cost
                else:
                    idle_cash += gross - cost
                tot_fees += cost
                unwind_fee = cost
                unwind_time = str(times.iloc[t_idx])
                spot_qty = 0.0
                pending_spot_unwind = False
            else:
                pending_spot_unwind = True
        else:
            pending_spot_unwind = True

        liq_events.append({
            "bar_idx": int(t_idx),
            "time": str(times.iloc[t_idx]),
            "liq_type": liq_type,
            "target_lev": round(float(current_target_lev), 3),
            "eff_lev_open": round(float(eff_lev_open), 3) if np.isfinite(eff_lev_open) else float("inf"),
            "barrier_price": round(float(barrier_p), 6) if np.isfinite(barrier_p) else float("nan"),
            "mark_open": float(M_open[t_idx]),
            "mark_high": float(M_high[t_idx]),
            "spot_open": float(S_open[t_idx]),
            "spot_close": float(S_close[t_idx]),
            "spot_unwind_time": unwind_time,
            "spot_unwind_price": round(unwind_p, 6) if np.isfinite(unwind_p) else float("nan"),
            "spot_unwind_fee": round(unwind_fee, 6) if np.isfinite(unwind_fee) else float("nan"),
            "pre_nav": round(float(prev_nav), 6),
            "perp_eq_forfeited": round(float(perp_eq_pre_m), 6),
        })
        if pending_spot_unwind:
            pending_liq_event_idx = len(liq_events) - 1
        else:
            pending_liq_event_idx = None

    for t in range(n):
        cur_ns = int(ts_ns[t])
        b_t = float(buf_sched[t])
        s_o, s_c = S_open[t], S_close[t]
        f_o, f_c = F_open[t], F_close[t]
        m_o, m_h = M_open[t], M_high[t]
        if np.isfinite(s_o) and s_o > 0.0:
            last_s_price = s_o
        if np.isfinite(f_o) and f_o > 0.0:
            last_f_price = f_o
        prices_open_ok = np.isfinite(s_o) and np.isfinite(f_o) and s_o > 0.0 and f_o > 0.0
        reserve_rate = float(reserve_per_notional[t]) if reserve_per_notional is not None else 0.0

        # 1. Causal post-liquidation spot unwind at bar t OPEN
        if pending_spot_unwind and spot_qty > 0.0 and np.isfinite(s_o) and s_o > 0.0:
            gross_spot = spot_qty * s_o
            cost = gross_spot * (taker_spot + liq_slip)
            if use_two_bucket:
                exchange_cash += gross_spot - cost
            else:
                idle_cash += gross_spot - cost
            tot_fees += cost
            if pending_liq_event_idx is not None:
                liq_events[pending_liq_event_idx]["spot_unwind_time"] = str(times.iloc[t])
                liq_events[pending_liq_event_idx]["spot_unwind_price"] = round(float(s_o), 6)
                liq_events[pending_liq_event_idx]["spot_unwind_fee"] = round(float(cost), 6)
                pending_liq_event_idx = None
            spot_qty = 0.0
            pending_spot_unwind = False

        # 1B. Two-bucket Fedwire cash sweep when flat and Fedwire is open
        if use_two_bucket and (not active) and (not pending_spot_unwind) and fedwire_sweep_open[t]:
            tot_c = idle_cash + exchange_cash
            exchange_cash = b_t * tot_c
            idle_cash = tot_c - exchange_cash
            applied_buf_target = b_t

        # 2A. Open-gap mark liquidation check on ALL active bars BEFORE funding/orders
        if active and np.isfinite(m_o) and m_o > 0.0:
            eff_eq_pre = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - m_o)
            if eff_eq_pre <= mmr * perp_qty * m_o:
                barrier_p = (margin_principal * (1.0 - h) + perp_cash + perp_qty * f_entry) / (perp_qty * (1.0 + mmr))
                n_open_gap_liq += 1
                _record_and_liquidate("open_gap", t, m_o, barrier_p)

        # 2B. Funding settlement at bar t OPEN (00/08/16 UTC) BEFORE trades & intrabar checks
        if active and has_fund[t]:
            p_fund = (
                f_mark[t]
                if (np.isfinite(f_mark[t]) and f_mark[t] > 0.0)
                else (m_o if (np.isfinite(m_o) and m_o > 0.0) else (f_o if prices_open_ok else last_f_price))
            )
            f_cf = perp_qty * p_fund * fr_arr[t]  # short perp receives +q * P * fr
            perp_cash += f_cf
            tot_funding += f_cf

            p_chk = m_o if (np.isfinite(m_o) and m_o > 0.0) else p_fund
            eff_eq_open = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - p_chk)
            mm_open = mmr * perp_qty * p_chk
            if eff_eq_open <= mm_open:
                barrier_p = (margin_principal * (1.0 - h) + perp_cash + perp_qty * f_entry) / (perp_qty * (1.0 + mmr))
                n_fund_liq_open += 1
                _record_and_liquidate("funding_open", t, p_chk, barrier_p)

        # 3. Causal Signal Execution at bar t OPEN (signal formed at bar t-1 close)
        if t > 0 and prices_open_ok and not pending_spot_unwind:
            sig_rho = rho[t - 1]
            lev_t = float(lev_sched[t - 1]) if lev_sched is not None else float(leverage)
            size_scale = float(scale_sched[t - 1]) if scale_sched is not None else 1.0
            buf_step_due = use_two_bucket and fedwire_sweep_open[t] and (abs(b_t - applied_buf_target) > 1e-9)
            if active:
                if np.isfinite(sig_rho) and sig_rho <= 0.0:
                    fee_s = c_s * s_o * perp_qty
                    fee_f = c_f * f_o * perp_qty
                    realized_perp = perp_qty * (f_entry - f_o)
                    eff_perp = margin_principal * (1.0 - h) + perp_cash + realized_perp
                    perp_net = h * margin_principal + max(0.0, eff_perp - fee_f)
                    proceeds = spot_qty * s_o - fee_s + perp_net
                    if use_two_bucket:
                        exchange_cash += proceeds
                        if fedwire_sweep_open[t]:
                            tot_c = idle_cash + exchange_cash
                            exchange_cash = b_t * tot_c
                            idle_cash = tot_c - exchange_cash
                            applied_buf_target = b_t
                    else:
                        idle_cash += proceeds
                    tot_fees += fee_s + fee_f
                    spot_qty = 0.0
                    perp_qty = 0.0
                    margin_principal = 0.0
                    perp_cash = 0.0
                    active = False
                    in_rebal_delay_episode = False
                    n_normal_exits += 1
                elif (
                    (rebal_hours is not None and (cur_ns - last_rebal_ns) >= int(rebal_hours * hour_ns))
                    or pre_fedwire_close_bar[t]
                    or buf_step_due
                ):
                    eff_perp = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - f_o)
                    if eff_perp > 0.0:
                        v_curr = idle_cash + exchange_cash + spot_qty * s_o + h * margin_principal + eff_perp
                        a = s_o + f_o / (lev_t * (1.0 - h))
                        b = c_s * s_o + c_f * f_o
                        q_old = perp_qty
                        curr_perp_total = h * margin_principal + eff_perp

                        if fedwire_rebal_available[t]:
                            margin_unit = f_o / (lev_t * (1.0 - h))
                            reserve_unit = reserve_rate * f_o
                            retained_cash = 0.0
                            reserve_known = np.isfinite(reserve_rate)
                            if not reserve_known:
                                # A gap in mark history is not a zero-risk forecast.
                                # Preserve exchange cash and margin per surviving
                                # unit while allowing funded, reduce-only orders.
                                reserve_unit = 0.0
                                retained_cash = exchange_cash
                                margin_unit = max(margin_unit, curr_perp_total / q_old)
                            a = s_o + margin_unit + reserve_unit
                            w_deploy = (1.0 - b_t) * v_curr if use_two_bucket else v_curr
                            w_deploy = max(0.0, w_deploy - retained_cash) * size_scale
                            if w_deploy >= a * q_old:
                                q_new = (w_deploy + b * q_old) / (a + b)
                            else:
                                q_new = max(0.0, (w_deploy - b * q_old) / (a - b)) if (a > b) else 0.0
                            if not reserve_known:
                                q_new = min(q_new, q_old)
                            m_target = q_new * f_o / (lev_t * (1.0 - h)) if reserve_known else q_new * margin_unit
                            if v_curr > 0.0 and q_new > 0.0:
                                fee = b * abs(q_new - q_old)
                                tot_fees += fee
                                spot_qty = q_new
                                perp_qty = q_new
                                f_entry = f_o
                                margin_principal = m_target
                                perp_cash = 0.0
                                leftover = max(0.0, v_curr - fee - q_new * s_o - margin_principal)
                                if use_two_bucket:
                                    target_cash = b_t * v_curr + reserve_unit * q_new + retained_cash
                                    exchange_cash = min(leftover, target_cash)
                                    idle_cash = max(0.0, leftover - exchange_cash)
                                    applied_buf_target = b_t
                                else:
                                    idle_cash = leftover
                                    exchange_cash = 0.0
                                current_target_lev = lev_t
                                last_rebal_ns = cur_ns
                                in_rebal_delay_episode = False
                                n_rebalances += 1
                        else:
                            # Fedwire CLOSED: external `idle_cash` is strictly frozen
                            if allow_spot_proceeds_for_topup:
                                # Same-exchange spot+perp: rebalance purely from on-exchange wealth v_ex
                                v_ex = exchange_cash + spot_qty * s_o + curr_perp_total
                                if v_ex >= a * q_old:
                                    q_new = (v_ex + b * q_old) / (a + b)
                                else:
                                    q_new = max(0.0, (v_ex - b * q_old) / (a - b)) if (a > b) else 0.0
                                m_target = q_new * f_o / (lev_t * (1.0 - h))
                                if v_ex > 0.0 and q_new > 0.0:
                                    fee = b * abs(q_new - q_old)
                                    tot_fees += fee
                                    spot_qty = q_new
                                    perp_qty = q_new
                                    f_entry = f_o
                                    margin_principal = m_target
                                    perp_cash = 0.0
                                    exchange_cash = max(0.0, v_ex - fee - q_new * s_o - margin_principal)
                                    current_target_lev = lev_t
                                    last_rebal_ns = cur_ns
                                    in_rebal_delay_episode = False
                                    n_rebalances += 1
                            elif use_two_bucket:
                                # Fragmented-venue: external idle_cash is strictly frozen and spot proceeds cannot reach perp;
                                # ONLY on-exchange USDC buffer (`exchange_cash`) can top up perp margin during Fedwire closure.
                                m_eff_req = q_old * f_o / lev_t
                                shortfall = max(0.0, m_eff_req - eff_perp)
                                if shortfall > 1e-12:
                                    inject = min(exchange_cash, shortfall)
                                    if inject > 1e-12:
                                        exchange_cash -= inject
                                        perp_cash += inject
                                        n_buffer_rescues += 1
                                        buf_rescue_arr[t] = True
                                        tot_buffer_injected += inject
                                        last_rebal_ns = cur_ns
                                    if inject < shortfall - 1e-12:
                                        unfilled_amount_arr[t] = shortfall - inject
                                        unfilled_margin_arr[t] = unfilled_amount_arr[t] / max(v_curr, 1e-12)
                                        if not in_rebal_delay_episode:
                                            n_rebal_delayed_episodes += 1
                                            rebal_delay_start_arr[t] = True
                                            in_rebal_delay_episode = True
                                    else:
                                        in_rebal_delay_episode = False
                                else:
                                    in_rebal_delay_episode = False
                            else:
                                # Zero on-exchange buffer: standard legacy Fedwire block check
                                if v_curr >= a * q_old:
                                    q_new = (v_curr + b * q_old) / (a + b)
                                else:
                                    q_new = max(0.0, (v_curr - b * q_old) / (a - b)) if (a > b) else 0.0
                                m_target = q_new * f_o / (lev_t * (1.0 - h))
                                needs_margin_topup = m_target > (curr_perp_total + 1e-12)
                                if needs_margin_topup:
                                    if not in_rebal_delay_episode:
                                        n_rebal_delayed_episodes += 1
                                        rebal_delay_start_arr[t] = True
                                        in_rebal_delay_episode = True
                                elif v_curr > 0.0 and q_new > 0.0:
                                    fee = b * abs(q_new - q_old)
                                    tot_fees += fee
                                    spot_qty = q_new
                                    perp_qty = q_new
                                    f_entry = f_o
                                    margin_principal = m_target
                                    perp_cash = 0.0
                                    idle_cash = max(0.0, v_curr - fee - q_new * s_o - margin_principal)
                                    current_target_lev = lev_t
                                    last_rebal_ns = cur_ns
                                    in_rebal_delay_episode = False
                                    n_rebalances += 1
            else:
                tot_c_entry = idle_cash + exchange_cash
                if (
                    np.isfinite(sig_rho)
                    and sig_rho > threshold
                    and cur_ns >= cooldown_until_ns
                    and tot_c_entry > 1e-9
                    and np.isfinite(reserve_rate)
                ):
                    if not fedwire_entry_available[t]:
                        # External idle tokens cannot redeem for fresh entry while Fedwire is closed
                        if not in_entry_delay_episode:
                            n_entry_delayed_episodes += 1
                            in_entry_delay_episode = True
                    else:
                        denom = s_o + f_o / (lev_t * (1.0 - h)) + c_s * s_o + c_f * f_o
                        denom += reserve_rate * f_o
                        w_deploy = (1.0 - b_t) * tot_c_entry if use_two_bucket else tot_c_entry
                        w_deploy *= size_scale
                        q_new = w_deploy / denom
                        fee = (c_s * s_o + c_f * f_o) * q_new
                        m_new = q_new * f_o / (lev_t * (1.0 - h))
                        tot_fees += fee
                        spot_qty = q_new
                        perp_qty = q_new
                        f_entry = f_o
                        margin_principal = m_new
                        perp_cash = 0.0
                        leftover = max(0.0, tot_c_entry - fee - q_new * s_o - m_new)
                        if use_two_bucket:
                            exchange_cash = min(leftover, b_t * tot_c_entry + reserve_rate * f_o * q_new)
                            idle_cash = max(0.0, leftover - exchange_cash)
                            applied_buf_target = b_t
                        else:
                            idle_cash = leftover
                            exchange_cash = 0.0
                        current_target_lev = lev_t
                        active = True
                        last_rebal_ns = cur_ns
                        in_entry_delay_episode = False
                        in_rebal_delay_episode = False
                        n_entries += 1
                else:
                    in_entry_delay_episode = False

        # 4. Intrabar Mark-Only Liquidation Check (M_high ONLY)
        if active:
            if mark_miss[t] or not np.isfinite(m_h) or m_h <= 0.0:
                n_mark_missing_active += 1
            else:
                eff_eq_worst = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - m_h)
                mm_worst = mmr * perp_qty * m_h
                if eff_eq_worst <= mm_worst:
                    barrier_p = (margin_principal * (1.0 - h) + perp_cash + perp_qty * f_entry) / (perp_qty * (1.0 + mmr))
                    p_ref = m_o if (np.isfinite(m_o) and m_o > 0.0) else (f_o if prices_open_ok else last_f_price)
                    _record_and_liquidate("intrabar", t, p_ref, barrier_p)

        # Record pre-yield balances for fixed-order-path 2x2 attribution
        idle_bal_arr[t] = idle_cash
        ex_cash_bal_arr[t] = exchange_cash
        margin_bal_arr[t] = margin_principal if active else 0.0

        # 5. Hourly Yield Accrual (ONLY external idle_cash earns r_idle; exchange_cash earns strictly 0%)
        r_i_h = r_idle_ann[t] / HOURS_PER_YEAR
        r_m_h = r_margin_ann[t] / HOURS_PER_YEAR
        if idle_cash > 0.0 and r_i_h > 0.0:
            iy = idle_cash * r_i_h
            idle_yield_arr[t] = iy
            idle_cash += iy
            tot_idle_yield += iy
        if active and margin_principal > 0.0 and r_m_h > 0.0:
            my = margin_principal * r_m_h
            if spec.margin_yield_to_spot:
                if use_two_bucket:
                    exchange_cash += my
                else:
                    idle_cash += my
            else:
                margin_principal += my
            tot_margin_yield += my

        # 6. End-of-Bar Mark-to-Market NAV (separate per-leg fallback; never mixes S and F)
        if np.isfinite(s_c) and s_c > 0.0:
            last_s_price = s_c
        if np.isfinite(f_c) and f_c > 0.0:
            last_f_price = f_c
        s_mtm = s_c if (np.isfinite(s_c) and s_c > 0.0) else last_s_price
        f_mtm = f_c if (np.isfinite(f_c) and f_c > 0.0) else last_f_price
        if active:
            eff_end = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - f_mtm)
            perp_end = h * margin_principal + max(0.0, eff_end)
            nav_t = idle_cash + exchange_cash + spot_qty * s_mtm + perp_end
        elif pending_spot_unwind and spot_qty > 0.0:
            nav_t = idle_cash + exchange_cash + spot_qty * s_mtm
        else:
            nav_t = idle_cash + exchange_cash
        nav_t = max(nav_t, 0.0)
        nav_arr[t] = nav_t
        cum_funding_pnl[t] = tot_funding
        cum_fees[t] = tot_fees
        active_arr[t] = active
        pending_unwind_arr[t] = pending_spot_unwind
        target_lev_arr[t] = current_target_lev if active else np.nan
        short_to_nav_arr[t] = (perp_qty * f_mtm / nav_t) if (active and nav_t > 1e-12) else 0.0
        short_qty_arr[t] = perp_qty if active else 0.0
        if active:
            active_lev_sum += current_target_lev
            active_lev_count += 1
        ret_arr[t] = (nav_t / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0
        if liq_arr[t] and liq_events:
            liq_events[-1]["bar_ret_pct"] = round(float(ret_arr[t] * 100.0), 3)
            liq_events[-1]["post_nav"] = round(float(nav_t), 6)
        prev_nav = nav_t

    # Deduct end-of-sample close-out fee if still open
    open_at_end = bool(active or pending_spot_unwind)
    if active and np.isfinite(S_close[-1]) and np.isfinite(F_close[-1]):
        end_fee = (c_s * S_close[-1] + c_f * F_close[-1]) * perp_qty
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        prev_before_last = nav_arr[-2] if n >= 2 else initial_wealth
        ret_arr[-1] = (nav_arr[-1] / prev_before_last - 1.0) if prev_before_last > 1e-12 else 0.0
    elif pending_spot_unwind and spot_qty > 0.0 and np.isfinite(S_close[-1]):
        end_fee = spot_qty * S_close[-1] * (taker_spot + liq_slip)
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        if pending_liq_event_idx is not None:
            liq_events[pending_liq_event_idx]["spot_unwind_time"] = str(times.iloc[-1]) + " (end_close)"
            liq_events[pending_liq_event_idx]["spot_unwind_price"] = round(float(S_close[-1]), 6)
            liq_events[pending_liq_event_idx]["spot_unwind_fee"] = round(float(end_fee), 6)
            pending_liq_event_idx = None
        prev_before_last = nav_arr[-2] if n >= 2 else initial_wealth
        ret_arr[-1] = (nav_arr[-1] / prev_before_last - 1.0) if prev_before_last > 1e-12 else 0.0

    cum_fees[-1] = tot_fees  # Includes any fee charged on the terminal valuation.
    elapsed_hours = max((ts_ns[-1] - ts_ns[0]) / hour_ns + 1.0, 1.0)
    years = elapsed_hours / HOURS_PER_YEAR
    final_nav = float(nav_arr[-1])
    ann_ret_pct = float(((final_nav / initial_wealth) ** (1.0 / years) - 1.0) * 100.0) if final_nav > 0.0 else -100.0

    nav_with_init = np.concatenate([[initial_wealth], nav_arr])
    peak = np.maximum.accumulate(nav_with_init)
    mdd_pct = float(((nav_with_init / peak) - 1.0).min() * 100.0)

    rf_h = dtb3 / HOURS_PER_YEAR
    sr_excess = excess_sharpe(ret_arr, rf_h, periods_per_year=HOURS_PER_YEAR)

    out_df = pd.DataFrame({
        "time": times,
        "nav": nav_arr,
        "ret": ret_arr,
        "rf_h": rf_h,
        "active": active_arr,
        "pending_unwind": pending_unwind_arr,
        "liquidated": liq_arr,
        "idle_bal": idle_bal_arr,
        "ex_cash_bal": ex_cash_bal_arr,
        "margin_bal": margin_bal_arr,
        "idle_yield": idle_yield_arr,
        "cum_funding_pnl": cum_funding_pnl,
        "cum_fees": cum_fees,
        "shortfall": unfilled_margin_arr,
        "shortfall_amount": unfilled_amount_arr,
        "idle_accrual_base": idle_bal_arr,
        "margin_accrual_base": margin_bal_arr,
        "buf_rescue": buf_rescue_arr,
        "rebal_delay_start": rebal_delay_start_arr,
        "target_lev": target_lev_arr,
        "short_to_nav": short_to_nav_arr,
        "short_qty": short_qty_arr,
    })
    out_df.attrs["liq_events"] = liq_events

    avg_active_lev = (active_lev_sum / active_lev_count) if active_lev_count > 0 else float(leverage)
    avg_short_to_nav = float(short_to_nav_arr[active_arr].mean()) if active_arr.any() else 0.0
    avg_ex_cash_share = float((ex_cash_bal_arr / np.maximum(nav_arr, 1e-12)).mean()) * 100.0

    summary = {
        "collateral": spec.name,
        "leverage": float(leverage),
        "AvgActiveLeverage": round(avg_active_lev, 3),
        "AvgShortNotionalToNAV": round(avg_short_to_nav, 3),
        "AvgExCashBuffer_pct": round(avg_ex_cash_share, 2),
        "BufferRescues": int(n_buffer_rescues),
        "BufferInjected_pctInit": round(tot_buffer_injected / initial_wealth * 100.0, 2),
        "SpotUnwindMode": spot_unwind_mode,
        "tier": tier,
        "rebal_hours": rebal_hours if rebal_hours is not None else -1,
        "mmr": float(mmr),
        "haircut": float(h),
        "AnnRet_pct": round(ann_ret_pct, 2),
        "ExcessSharpe": round(sr_excess, 2) if np.isfinite(sr_excess) else float("nan"),
        "MaxDD_pct": round(mdd_pct, 2),
        "FinalNAV": round(final_nav, 4),
        "Active_pct": round(float(active_arr.mean()) * 100.0, 2),
        "Entries": int(n_entries),
        "NormalExits": int(n_normal_exits),
        "Liquidations": int(n_liquidations),
        "OpenAtEnd": open_at_end,
        "Rebalances": int(n_rebalances),
        "RebalDelayedEpisodes": int(n_rebal_delayed_episodes),
        "EntryDelayedEpisodes": int(n_entry_delayed_episodes),
        "MarkMissingActiveBars": int(n_mark_missing_active),
        "FundOpenLiqs": int(n_fund_liq_open),
        "OpenGapLiqs": int(n_open_gap_liq),
        "PnL_IdleYield_pct": round(tot_idle_yield / initial_wealth * 100.0, 2),
        "PnL_MarginYield_pct": round(tot_margin_yield / initial_wealth * 100.0, 2),
        "PnL_Funding_pct": round(tot_funding / initial_wealth * 100.0, 2),
        "PnL_Fees_pct": round(tot_fees / initial_wealth * 100.0, 2),
        "PnL_LiqForfeit_pct": round(tot_liq_loss / initial_wealth * 100.0, 2),
    }
    return summary, out_df


def compute_fixed_path_2x2_attribution(
    df: pd.DataFrame,
    leverage: float = 4.0,
    tier: str = "low",
    rebal_hours: Optional[float] = 24.0,
    haircut: float = 0.02,
    fee_drag_ann: float = 0.0015,
    initial_wealth: float = 1.0,
) -> dict:
    """Exact zero-reinvestment 2x2 dollar attribution holding the order/quantity/balance path strictly fixed.

    Runs the zero-yield matched-haircut baseline (`h`) once to lock the exact hourly `(idle_bal_t, margin_bal_t)`
    path, then applies `r_tt_h = max(0, dtb3 - fee_drag_ann) / 8760` additively with ZERO feedback into future
    order quantities (eliminating reinvestment-interaction feedback between channels).
    """
    base_h0 = CollateralSpec("USDT_0_0", "zero", "zero", haircut=0.0, fee_drag_ann=0.0)
    base_h = CollateralSpec("ZeroYield_MatchedH", "zero", "zero", haircut=haircut, fee_drag_ann=0.0)
    s_h0, curve_h0 = simulate_carry_p0_fixed(df, leverage=leverage, spec=base_h0, tier=tier, rebal_hours=rebal_hours, initial_wealth=initial_wealth)
    s_h, curve_h = simulate_carry_p0_fixed(df, leverage=leverage, spec=base_h, tier=tier, rebal_hours=rebal_hours, initial_wealth=initial_wealth)

    dtb3 = df["dtb3"].to_numpy(dtype=float)
    r_tt_h = np.maximum(0.0, dtb3 - fee_drag_ann) / HOURS_PER_YEAR
    idle_add = float(np.sum(curve_h["idle_bal"].to_numpy() * r_tt_h))
    margin_add = float(np.sum(curve_h["margin_bal"].to_numpy() * r_tt_h))
    years = max(len(df) / HOURS_PER_YEAR, 1e-6)
    # Use full-precision terminal NAVs (not 4-decimal rounded summary FinalNAV) so small haircut drags never round to 0bp
    haircut_drag_nav = float(curve_h["nav"].iloc[-1] - curve_h0["nav"].iloc[-1])

    tot_yield = idle_add + margin_add
    idle_share = (idle_add / tot_yield * 100.0) if tot_yield > 1e-12 else 0.0
    margin_share = (margin_add / tot_yield * 100.0) if tot_yield > 1e-12 else 0.0
    return {
        "leverage": float(leverage),
        "haircut": float(haircut),
        "fee_drag_bps": round(fee_drag_ann * 10000.0, 1),
        "Base_USDT_FinalNAV": s_h0["FinalNAV"],
        "Base_MatchedH_FinalNAV": s_h["FinalNAV"],
        "Haircut_NotionalDilution_pctInit": round(haircut_drag_nav / initial_wealth * 100.0, 3),
        "FixedPath_IdleYield_pctInit": round(idle_add / initial_wealth * 100.0, 3),
        "FixedPath_MarginYield_pctInit": round(margin_add / initial_wealth * 100.0, 3),
        "FixedPath_TotalYield_pctInit": round(tot_yield / initial_wealth * 100.0, 3),
        "FixedPath_Interaction_pctInit": 0.0,
        "Idle_Share_of_Yield_pct": round(idle_share, 1),
        "Margin_Share_of_Yield_pct": round(margin_share, 1),
        "Ann_IdleYield_pctp": round((idle_add / initial_wealth) / years * 100.0, 3),
        "Ann_MarginYield_pctp": round((margin_add / initial_wealth) / years * 100.0, 3),
        "Avg_Idle_Frac_pct": round(float((curve_h["idle_bal"] / np.maximum(curve_h["nav"], 1e-9)).mean()) * 100.0, 1),
        "Avg_Margin_Frac_pct": round(float((curve_h["margin_bal"] / np.maximum(curve_h["nav"], 1e-9)).mean()) * 100.0, 1),
    }
