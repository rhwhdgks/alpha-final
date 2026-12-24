"""Unified single-ledger daily cash & tokenized-treasury simulation (v5 verified backbone).

Supports:
  - Official Fedwire closure + causal Lag-1 shock delay masking
  - Pool-First Fill (`pool_cap_usd_series`): exhausts on-chain instant pool before delaying excess
  - Circle USYC daily combined volume fee waiver (`daily_free_usd`)
  - No-trade deadband (`deadband_aum`) and scheduled event pre-funding (`Calendar_PreFund_Event`)
  - Exact capital conservation (`w_risky + w_usdc + w_ustb == 1.0`)
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def simulate_unified_cash_ledger(
    w_target: pd.DataFrame,
    reb_mask: pd.Series,
    ret_df: pd.DataFrame,
    rf_tbill: pd.Series,
    r_yield_asset: pd.Series,
    us_trading_dates: pd.DatetimeIndex,
    weekday_shock_mask: pd.Series,
    lagged_vol_alert_mask: pd.Series,
    policy: str,
    tc_bps: float,
    fixed_daily_fee: pd.Series | None = None,
    enforce_fill_constraint: bool = True,
    mint_fee_bps: float = 0.0,
    redeem_fee_bps: float = 0.0,
    gas_usd_per_tx: float = 0.0,
    aum_usd: float = 10_000_000.0,
    deadband_aum: float = 0.0,
    event_prefund_mask: pd.Series | None = None,
    daily_free_usd: float = 0.0,
    pool_cap_usd_series: pd.Series | None = None,
) -> Dict[str, pd.Series]:
    """Single-ledger daily simulation tracking actual (w_risky, w_usdc, w_ustb) balances."""
    dates = w_target.index
    if not dates.is_unique or not dates.is_monotonic_increasing:
        raise ValueError("w_target index must be strictly increasing and unique")
    cols = list(w_target.columns)
    n_days = len(dates)
    n_assets = len(cols)

    us_set = set(us_trading_dates.strftime("%Y-%m-%d"))
    fedwire_closed = np.array([d.strftime("%Y-%m-%d") not in us_set for d in dates], dtype=bool)
    wk_shock = weekday_shock_mask.reindex(dates).fillna(False).to_numpy(dtype=bool)
    vol_alert_t = lagged_vol_alert_mask.reindex(dates).fillna(False).to_numpy(dtype=bool)
    ev_prefund_t = (
        event_prefund_mask.reindex(dates).fillna(False).to_numpy(dtype=bool)
        if event_prefund_mask is not None
        else np.zeros(n_days, dtype=bool)
    )
    pool_cap_arr = (
        pool_cap_usd_series.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
        if pool_cap_usd_series is not None
        else None
    )

    w_t_arr = w_target.to_numpy(dtype=np.float64)
    reb_arr = reb_mask.reindex(dates).fillna(False).to_numpy(dtype=bool)
    r_arr = ret_df.reindex(dates)[cols].fillna(0.0).to_numpy(dtype=np.float64)
    tb_arr = rf_tbill.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    y_arr = r_yield_asset.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    fee_arr = (
        fixed_daily_fee.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
        if fixed_daily_fee is not None
        else np.zeros(n_days)
    )
    tc_rate = tc_bps / 10000.0
    nav_mult = 1.0

    tot_ret = np.zeros(n_days, dtype=np.float64)
    ex_ret = np.zeros(n_days, dtype=np.float64)
    w_usdc_hist = np.zeros(n_days, dtype=np.float64)
    w_ustb_hist = np.zeros(n_days, dtype=np.float64)
    w_idle_hist = np.zeros(n_days, dtype=np.float64)
    yield_earned_hist = np.zeros(n_days, dtype=np.float64)

    deploy_events = np.zeros(n_days, dtype=bool)
    fedwire_delay_events = np.zeros(n_days, dtype=bool)
    shock_delay_events = np.zeros(n_days, dtype=bool)
    shortfall_arr = np.zeros(n_days, dtype=np.float64)
    ustb_mint_hist = np.zeros(n_days, dtype=np.float64)
    ustb_redeem_hist = np.zeros(n_days, dtype=np.float64)
    ustb_tx_hist = np.zeros(n_days, dtype=bool)
    conv_cost_hist = np.zeros(n_days, dtype=np.float64)

    w_risky_prev = np.zeros(n_assets, dtype=np.float64)
    w_usdc_prev = 1.0
    w_ustb_prev = 0.0
    target_desired_w = np.zeros(n_assets, dtype=np.float64)
    has_unfilled_pending = False

    def split_idle_for_tomorrow(idle_amt: float, day_idx: int) -> Tuple[float, float]:
        if policy == "USDC_0pct":
            return idle_amt, 0.0
        if policy in ("ETF_NonToken", "IdleFrac_0pct_USTB100"):
            return 0.0, idle_amt
        if policy == "IdleFrac_5pct_95_5":
            u = 0.05 * idle_amt
            return u, idle_amt - u
        if policy == "IdleFrac_10pct_90_10":
            u = 0.10 * idle_amt
            return u, idle_amt - u
        if policy == "IdleFrac_20pct_80_20":
            u = 0.20 * idle_amt
            return u, idle_amt - u
        if policy == "AUMFloor_10pct":
            u = min(0.10, idle_amt)
            return u, idle_amt - u
        if policy == "AUMFloor_20pct":
            u = min(0.20, idle_amt)
            return u, idle_amt - u
        if policy == "Causal_PreFund_5_to_20":
            tomorrow_closed = fedwire_closed[day_idx + 1] if (day_idx + 1 < n_days) else False
            prefund_floor = 0.20 if (tomorrow_closed or vol_alert_t[day_idx]) else 0.05
            u = min(prefund_floor, idle_amt)
            return u, idle_amt - u
        if policy == "Calendar_PreFund_Event":
            return (idle_amt, 0.0) if ev_prefund_t[day_idx] else (0.0, idle_amt)
        raise ValueError(f"Unknown policy: {policy}")

    for t in range(n_days):
        is_delayed = False if policy == "USDC_0pct" else bool(fedwire_closed[t] or wk_shock[t])
        if t == 0 or reb_arr[t]:
            target_desired_w = w_t_arr[t].copy()
            need_execute = True
        elif has_unfilled_pending:
            need_execute = True
        else:
            need_execute = False

        if need_execute:
            w_goal = target_desired_w.copy()
            prev_sum = float(w_risky_prev.sum())
            goal_sum = float(w_goal.sum())
            need_t = max(0.0, goal_sum - prev_sum)
            is_fresh_order = bool(reb_arr[t] and t > 0)

            if is_fresh_order and need_t > 0.01:
                deploy_events[t] = True
                if fedwire_closed[t]:
                    fedwire_delay_events[t] = True
                elif wk_shock[t]:
                    shock_delay_events[t] = True

            if t > 0 and is_delayed and need_t > 1e-6:
                cur_aum = max(aum_usd * nav_mult, 1e-12)
                pool_headroom = (
                    min(w_ustb_prev, max(0.0, float(pool_cap_arr[t])) / cur_aum)
                    if (pool_cap_arr is not None and aum_usd > 0.0)
                    else 0.0
                )
                avail_instant = w_usdc_prev + pool_headroom
                sf = max(0.0, need_t - avail_instant)
                if is_fresh_order:
                    shortfall_arr[t] = sf
                if enforce_fill_constraint and sf > 1e-6:
                    scale = avail_instant / need_t
                    w_held = w_risky_prev + scale * (w_goal - w_risky_prev)
                    has_unfilled_pending = True
                else:
                    w_held = w_goal
                    has_unfilled_pending = False
            else:
                w_held = w_goal
                has_unfilled_pending = False
        else:
            w_held = w_risky_prev.copy()

        # Enforce exact self-financing budget via fixed-point scaling:
        # w_held.sum() + tc_rate * |w_held - w_risky_prev|.sum() <= 1.0 (zero unrecorded >100% leverage).
        for _ in range(8):
            to_t = float(np.abs(w_held - w_risky_prev).sum())
            tc_drag = tc_rate * to_t
            gross_held = float(w_held.sum())
            avail_after_tc = max(0.0, 1.0 - tc_drag)
            if gross_held <= avail_after_tc + 1e-12 or gross_held <= 1e-12:
                break
            w_held = w_held * (avail_after_tc / gross_held)
        to_t = float(np.abs(w_held - w_risky_prev).sum())
        tc_drag = tc_rate * to_t
        idle_t = max(0.0, 1.0 - float(w_held.sum()) - tc_drag)

        if t == 0 or not is_delayed:
            w_usdc_target, w_ustb_target = split_idle_for_tomorrow(idle_t, t)
            if t > 0 and deadband_aum > 0.0:
                w_ustb_hold = min(w_ustb_prev, idle_t)
                if abs(w_ustb_target - w_ustb_hold) < deadband_aum:
                    w_ustb_t = w_ustb_hold
                    w_usdc_t = max(0.0, idle_t - w_ustb_t)
                else:
                    w_usdc_t, w_ustb_t = w_usdc_target, w_ustb_target
            else:
                w_usdc_t, w_ustb_t = w_usdc_target, w_ustb_target
        else:
            w_ustb_t = w_ustb_prev
            w_usdc_t = max(0.0, idle_t - w_ustb_t)
            if w_ustb_t > idle_t:
                w_ustb_t = idle_t
                w_usdc_t = 0.0

        cur_aum = max(aum_usd * nav_mult, 1e-12)
        free_frac = (daily_free_usd / cur_aum) if (daily_free_usd > 0.0 and aum_usd > 0.0) else 0.0
        mint_amt = max(0.0, w_ustb_t - w_ustb_prev) if t > 0 else 0.0
        redeem_amt = max(0.0, w_ustb_prev - w_ustb_t) if t > 0 else 0.0
        did_tx = (mint_amt > 5e-4) or (redeem_amt > 5e-4)
        gas_drag = (gas_usd_per_tx / cur_aum) if (did_tx and gas_usd_per_tx > 0.0 and aum_usd > 0.0) else 0.0
        tot_conv_vol = mint_amt + redeem_amt
        charge_ratio = (
            max(0.0, tot_conv_vol - free_frac) / tot_conv_vol
            if (tot_conv_vol > 1e-12 and free_frac > 0.0)
            else 1.0
        )
        conv_cost_t = charge_ratio * (
            (mint_fee_bps / 10000.0) * mint_amt + (redeem_fee_bps / 10000.0) * redeem_amt
        ) + gas_drag

        y_earn = w_ustb_t * y_arr[t]
        r_tot = float(np.dot(w_held, r_arr[t])) + y_earn - tc_drag - fee_arr[t] - conv_cost_t
        tot_ret[t] = r_tot
        ex_ret[t] = r_tot - tb_arr[t]

        w_usdc_hist[t] = w_usdc_t
        w_ustb_hist[t] = w_ustb_t
        w_idle_hist[t] = idle_t
        yield_earned_hist[t] = y_earn
        ustb_mint_hist[t] = mint_amt
        ustb_redeem_hist[t] = redeem_amt
        ustb_tx_hist[t] = did_tx
        conv_cost_hist[t] = conv_cost_t

        denom = max(1.0 + r_tot, 1e-12)
        nav_mult = max(nav_mult * denom, 1e-12)
        raw_risky = np.where(w_held != 0.0, w_held * (1.0 + r_arr[t]) / denom, 0.0)
        risky_sum = float(raw_risky.sum())
        if risky_sum > 1.0 and risky_sum > 1e-12:
            raw_risky = raw_risky / risky_sum
        w_risky_prev = raw_risky
        rem_cap = max(0.0, 1.0 - float(w_risky_prev.sum()))
        w_ustb_prev = min(rem_cap, w_ustb_t * (1.0 + y_arr[t]) / denom)
        w_usdc_prev = max(0.0, rem_cap - w_ustb_prev)

    return {
        "total_ret": pd.Series(tot_ret, index=dates),
        "excess_ret": pd.Series(ex_ret, index=dates),
        "w_usdc": pd.Series(w_usdc_hist, index=dates),
        "w_ustb": pd.Series(w_ustb_hist, index=dates),
        "w_idle": pd.Series(w_idle_hist, index=dates),
        "yield_earned": pd.Series(yield_earned_hist, index=dates),
        "deploy_events": pd.Series(deploy_events, index=dates),
        "fedwire_delay_events": pd.Series(fedwire_delay_events, index=dates),
        "shock_delay_events": pd.Series(shock_delay_events, index=dates),
        "shortfall": pd.Series(shortfall_arr, index=dates),
        "ustb_mint": pd.Series(ustb_mint_hist, index=dates),
        "ustb_redeem": pd.Series(ustb_redeem_hist, index=dates),
        "ustb_tx_flag": pd.Series(ustb_tx_hist, index=dates),
        "conv_cost": pd.Series(conv_cost_hist, index=dates),
    }
