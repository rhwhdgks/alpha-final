"""Window 3 (2026) US Equity/ETF Spot-Perp Carry & Multi-Asset Dynamic Shared Pool Study.

Runs on the 100% empirical 2026 overlap where all 11 cached US equity/ETF perps (`4 ETF` + `7 Single-Stock`),
all 5 crypto perps (`BTC, ETH, XRP, DOGE, SOL`), and real on-chain RWA APYs (`BUIDL_eth`, `USYC_bsc`)
coexist with zero anachronistic backfilling:
  - Regime 3A (`2026-04-07 ~ 2026-05-15`): Pre-EWMA Fixed Off-Hours Index (10 common symbols, ex-SOXL)
  - Regime 3B (`2026-05-16 ~ 2026-07-26`): Post-EWMA / Pre-CME Single-Stock Futures (all 11 equity symbols)
  - Regime 3C (`2026-07-27 ~ 2026-10-30`): Post-CME Single-Stock Futures (all 11 equity symbols; note
    2026-07-16 USDT/USD conversion change falls inside 3B and CME initial listing covers 5 of 7 stocks)
  - Window 3 Integrated Overlap (`2026-05-18 close ~ 2026-10-30 close`, 115 US trading-day returns):
    normalized-NAV comparison of:
      - `Crypto_Only` (5 crypto sleeves, buy-and-hold equal initial weight)
      - `Equity_Only` (11 equity sleeves, buy-and-hold equal initial weight)
      - `Separate_Silos_50_50` (50% Crypto + 50% Equity buy-and-hold capital wall)
      - `Dynamic_Shared_Pool` (cross-asset dynamic allocation to lagged active/pending-unwind sleeves,
        drift-aware turnover fees, explicit T+1 equity transit, actual sleeve-weighted buffer tracking)
      - `Dynamic_Shared_Pool_Weekly` (weekly-Monday entry/rebalance + immediate exit turnover sensitivity)

Collateral isolation controls:
  - `Real_BUIDL_All11Eq` (with Fedwire delay) vs `USDT_SameFedwire_All11Eq` (identical Fedwire
    constraints, isolating pure idle-cash yield) vs `USDT_NoFedwire_All11Eq` (realistic USDT
    without Fedwire delay).

Outputs written to `results/runs/window3_equity_and_shared_pool/`.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import subprocess
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from finda_perp.evaluation import excess_sharpe
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels, load_empirical_rwa_hourly
from finda_perp.strategies.arb_replication import FEE_TIERS
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_vol_only_leverage_schedule,
    simulate_carry_p0_fixed,
)
from finda_perp.strategies.equity_carry_sim import (
    ALL_EQUITY_SYMBOLS,
    ETF_SYMBOLS,
    NYSE_EARLY_CLOSE_DATES_2026,
    SINGLE_STOCK_SYMBOLS,
    EquityCarryConfig,
    load_equity_carry_panel,
    next_equity_settlement_time,
    simulate_equity_carry,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "results" / "runs" / "window3_equity_and_shared_pool"

W3_PRE_EWMA_START = pd.Timestamp("2026-04-07 00:00:00+00:00")
W3_EWMA_SWITCH = pd.Timestamp("2026-05-16 00:00:00+00:00")
W3_CME_LAUNCH = pd.Timestamp("2026-07-27 00:00:00+00:00")
# Synchronize end timestamp to exact last US regular close bar (Fri 2026-10-30 15:00 EDT = 19:00 UTC)
# so end-of-sample close-out fee lands on us_dates_w3[-1] identically in per-asset & portfolio tables!
W3_END = pd.Timestamp("2026-10-30 19:00:00+00:00")

CRYPTO_ONE_WAY_FEE = float(FEE_TIERS["low"][0] + FEE_TIERS["low"][1])  # 2.25bp + 0.18bp = 2.43bp
EQUITY_ONE_WAY_FEE = 0.0002 + 0.00018                                  # 2.00bp + 1.80bp = 3.80bp


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _consistent_es95(ret_arr: np.ndarray) -> float:
    r = np.asarray(ret_arr, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 15:
        return float("nan")
    k = max(1, int(np.floor(0.05 * len(r))))
    return float(-np.partition(r, k - 1)[:k].mean() * 100.0)


def _cagr_from_ret(ret_arr: np.ndarray, total_cal_days: float) -> float:
    r = np.asarray(ret_arr, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0 or total_cal_days <= 0.0:
        return float("nan")
    nav = float(np.prod(1.0 + r))
    return float((nav ** (365.0 / total_cal_days) - 1.0) * 100.0) if nav > 0.0 else -100.0


def _mdd_from_ret(ret_arr: np.ndarray) -> float:
    r = np.asarray(ret_arr, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    nav = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(((nav / np.maximum.accumulate(nav)) - 1.0).min() * 100.0)


def _paired_bootstrap_portfolio(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    rf_arr: np.ndarray,
    total_cal_days: float,
    ann_periods: float = 252.0,
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired uncentered circular block bootstrap reporting one-sided sign proportions."""
    a = np.asarray(ret_a, dtype=float)
    b = np.asarray(ret_b, dtype=float)
    rf = np.asarray(rf_arr, dtype=float)
    m = np.isfinite(a) & np.isfinite(b) & np.isfinite(rf)
    a, b, rf = a[m], b[m], rf[m]
    n = len(a)
    if n < 20:
        return {k: float("nan") for k in ("CAGR_Diff_pp", "Boot_CAGR_p_le0", "SR_Diff", "Boot_SR_p_le0", "ES95_Diff_pp", "Boot_ES95_p_ge0")}

    obs_cagr = _cagr_from_ret(a, total_cal_days) - _cagr_from_ret(b, total_cal_days)
    ex_a, ex_b = a - rf, b - rf
    sr_a = float(excess_sharpe(a, rf, ann_periods)) if np.std(ex_a, ddof=1) > 1e-10 else float("nan")
    sr_b = float(excess_sharpe(b, rf, ann_periods)) if np.std(ex_b, ddof=1) > 1e-10 else float("nan")
    obs_sr = sr_a - sr_b
    obs_es = _consistent_es95(a) - _consistent_es95(b)

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n] % n

    ba, bb, brf = a[idx], b[idx], rf[idx]
    cagr_a = (np.exp(np.log1p(ba).sum(axis=1) * (365.0 / total_cal_days)) - 1.0) * 100.0
    cagr_b = (np.exp(np.log1p(bb).sum(axis=1) * (365.0 / total_cal_days)) - 1.0) * 100.0
    cagr_d = cagr_a - cagr_b

    exa, exb = ba - brf, bb - brf
    sa = exa.std(axis=1, ddof=1)
    sb = exb.std(axis=1, ddof=1)
    bsr_a = np.where(sa > 1e-10, exa.mean(axis=1) / sa * np.sqrt(ann_periods), np.nan)
    bsr_b = np.where(sb > 1e-10, exb.mean(axis=1) / sb * np.sqrt(ann_periods), np.nan)
    sr_d = bsr_a - bsr_b
    sr_v = sr_d[np.isfinite(sr_d)]

    k_tail = max(1, int(np.floor(0.05 * n)))
    es_a = -np.partition(ba, k_tail - 1, axis=1)[:, :k_tail].mean(axis=1) * 100.0
    es_b = -np.partition(bb, k_tail - 1, axis=1)[:, :k_tail].mean(axis=1) * 100.0
    es_d = es_a - es_b

    return {
        "CAGR_Diff_pp": round(float(obs_cagr), 2),
        "Boot_CAGR_p_le0": round(float(np.mean(cagr_d <= 0.0)), 4),
        "SR_Diff": round(float(obs_sr), 2) if np.isfinite(obs_sr) else float("nan"),
        "Boot_SR_p_le0": round(float(np.mean(sr_v <= 0.0)), 4) if len(sr_v) else float("nan"),
        "ES95_Diff_pp": round(float(obs_es), 3),
        "Boot_ES95_p_ge0": round(float(np.mean(es_d >= 0.0)), 4),
    }


def _us_close_daily_snapshot(
    out_df: pd.DataFrame,
    us_dates: pd.DatetimeIndex,
    us_close_ts_by_date: Dict[pd.Timestamp, pd.Timestamp],
) -> Dict[str, pd.Series]:
    """Sample hourly ledger strictly at exact US regular-close timestamps (aligned across crypto & equity)."""
    tmp = out_df.copy()
    tmp["time"] = pd.to_datetime(tmp["time"], utc=True).astype("datetime64[ns, UTC]")
    tmp = tmp.set_index("time")

    target_ts = pd.DatetimeIndex([us_close_ts_by_date[d] for d in us_dates])
    snap = tmp.reindex(target_ts, method="ffill")
    snap.index = us_dates

    nav_s = snap["nav"].astype(float)
    if pd.isna(nav_s.iloc[0]) or float(nav_s.iloc[0]) <= 0.0:
        raise ValueError("Missing or non-positive initial NAV on first US close timestamp")
    nav_norm = nav_s / float(nav_s.iloc[0])
    ret_s = nav_norm.pct_change().fillna(0.0)

    act_s = snap["active"].fillna(False).astype(float)
    pend_s = snap["pending_unwind"].fillna(False).astype(float) if "pending_unwind" in snap.columns else pd.Series(0.0, index=us_dates)
    held_s = np.maximum(act_s, pend_s)

    if "ex_cash" in snap.columns:
        ex_frac_s = (snap["ex_cash"].astype(float) / np.maximum(nav_s, 1e-12)).clip(0.0, 1.0)
    elif "ex_cash_bal" in snap.columns:
        ex_frac_s = (snap["ex_cash_bal"].astype(float) / np.maximum(nav_s, 1e-12)).clip(0.0, 1.0)
    else:
        ex_frac_s = pd.Series(0.02, index=us_dates)

    if "deployed" in snap.columns:
        dep_frac_s = (snap["deployed"].astype(float) / np.maximum(nav_s, 1e-12)).clip(0.0, 1.0)
    elif "idle_bal" in snap.columns:
        idle_b = snap["idle_bal"].astype(float)
        ex_b = snap["ex_cash_bal"].astype(float) if "ex_cash_bal" in snap.columns else 0.0
        dep_frac_s = ((nav_s - idle_b - ex_b) / np.maximum(nav_s, 1e-12)).clip(0.0, 1.0)
    else:
        dep_frac_s = held_s * 0.98

    if "weekend_buf_need" in tmp.columns:
        wk_s = pd.Series(0.0, index=us_dates)
        prev_t = target_ts[0] - datetime.timedelta(days=3)
        for d, t_end in zip(us_dates, target_ts):
            sub = tmp.loc[(tmp.index > prev_t) & (tmp.index <= t_end), "weekend_buf_need"]
            wk_s.loc[d] = float(sub.max()) if len(sub) else 0.0
            prev_t = t_end
    else:
        wk_s = pd.Series(0.0, index=us_dates)

    snapshot = {
        "nav": nav_norm,
        "ret": ret_s,
        "active": act_s,
        "pending_unwind": pend_s,
        "held": held_s,
        "ex_frac": ex_frac_s,
        "dep_frac": dep_frac_s,
        "weekend_need": wk_s,
    }
    if {"spot_value", "unsettled_cash"}.issubset(snap.columns):
        # A proportional withdrawal liquidates spot and takes its share of
        # proceeds already in settlement. Both can mature on a later settlement day.
        snapshot["spot_transit_frac"] = (snap["spot_value"] + snap["unsettled_cash"]) / nav_s
    return snapshot


def paired_pool_collateral_interaction(
    yield_shared: np.ndarray,
    yield_separate: np.ndarray,
    zero_shared: np.ndarray,
    zero_separate: np.ndarray,
    total_cal_days: float,
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Change in the shared-minus-separate CAGR when idle collateral earns yield."""
    returns = np.stack([yield_shared, yield_separate, zero_shared, zero_separate])
    n = returns.shape[1]
    if n < block_len or block_len < 1 or n_boot < 1 or total_cal_days <= 0.0:
        raise ValueError("Insufficient common dates or invalid bootstrap parameters")
    if not np.isfinite(returns).all() or np.any(returns <= -1.0):
        raise ValueError("Need four finite, aligned return paths above -100%")
    logs = np.log1p(returns)
    annualize = 365.0 / total_cal_days
    cagr = np.expm1(logs.sum(axis=1) * annualize) * 100.0
    observed = (cagr[0] - cagr[1]) - (cagr[2] - cagr[3])
    starts = np.random.default_rng(seed).integers(0, n, size=(n_boot, int(np.ceil(n / block_len))))
    indices = ((starts[:, :, None] + np.arange(block_len)) % n).reshape(n_boot, -1)[:, :n]
    cagr_boot = np.expm1(logs[:, indices].sum(axis=2) * annualize) * 100.0
    draws = (cagr_boot[0] - cagr_boot[1]) - (cagr_boot[2] - cagr_boot[3])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {
        "return_intervals": n,
        "interaction_cagr_pp": float(observed),
        "paired_percentile_ci95_pp": [float(lo), float(hi)],
        "uncentered_fraction_ge_zero": float(np.mean(draws >= 0.0)),
        "block_len": block_len,
        "draws": n_boot,
        "seed": seed,
    }


def _cash_feasible_pool_weights(
    drifted: np.ndarray,
    locked: np.ndarray,
    flexible_target: np.ndarray,
    transit_fraction: np.ndarray,
    trading_fee: np.ndarray,
    trade_required: np.ndarray,
    prior_transit: float = 0.0,
) -> tuple[np.ndarray, float, float, float, float]:
    """Fund a proportional share of the requested allocation, including settlement and fees."""
    def budget(scale: float) -> tuple[np.ndarray, float, float, float]:
        weights = locked + scale * flexible_target
        reduction = np.maximum(drifted - weights, 0.0)
        trades = np.abs(weights - drifted) * trade_required
        return weights, float(reduction @ transit_fraction), float(trades @ trading_fee), float(trades.sum())

    def used_minus_nav(scale: float) -> float:
        weights, transit, fee, _ = budget(scale)
        return float(weights.sum()) + prior_transit + transit + fee - 1.0

    tolerance = 1e-12
    scale = 1.0
    if used_minus_nav(scale) > 0.0:
        minimum = used_minus_nav(0.0)
        if minimum > tolerance:
            raise ValueError("Locked positions, settlement and trading costs exceed available pool NAV")
        scale = 0.0 if minimum >= 0.0 else brentq(used_minus_nav, 0.0, 1.0, xtol=1e-14)
    weights, transit, fee, turnover = budget(scale)
    remaining = 1.0 - float(weights.sum()) - prior_transit - transit - fee
    if not np.isfinite(remaining) or remaining < -tolerance:
        raise ValueError("Unfunded shared-pool allocation")
    return weights, transit, fee, turnover, max(0.0, remaining)


def build_shared_pool_comparison(
    us_dates: pd.DatetimeIndex,
    c_snaps: Dict[str, Dict[str, pd.Series]],
    e_snaps: Dict[str, Dict[str, pd.Series]],
    idle_r_s: pd.Series,
    shared_buf: float = 0.02,
    max_single_w: float = 0.15,
    crypto_one_way_fee: float = CRYPTO_ONE_WAY_FEE,
    equity_one_way_fee: float = EQUITY_ONE_WAY_FEE,
    t_plus_1_transit: bool = True,
    require_equity_transit_data: bool = False,
    signal_lag_sessions: int = 0,
) -> Tuple[Dict[str, Tuple[np.ndarray, float]], Dict[str, float]]:
    """Compute strictly capital-conserving daily returns on `(t_0, t_1], ..., (t_{N-2}, t_{N-1}]`.

    Key accounting properties:
      - Silo portfolios (`Crypto_Only`, `Equity_Only`, `Separate_Silos_50_50`) use exact buy-and-hold
        NAV averaging across standalone sleeves (zero daily cash transfers across silo walls).
      - `Dynamic_Shared_Pool` (and `Dynamic_Shared_Pool_Weekly` sensitivity):
          * Selects allocation candidates using the close state from `signal_lag_sessions`
            US sessions before the allocation close. Flat or frozen sleeves cannot receive
            new capital. Allocation at closing sleeve NAV is a portfolio simulation.
          * Tracks post-return drifted weights `w_drift` before computing turnover `|w_curr - w_drift|`.
          * Scales one-way fee by actual sleeve deployed notional fraction (`dep_frac`) using exact
            `FEE_TIERS["low"]` (2.43bp crypto) and 3.80bp equity.
          * Applies one US settlement interval to a proportional withdrawal's spot value
            and unsettled sale proceeds. Legacy snapshots default to an 80% fraction.
            Dividend payment and broker-to-exchange transfer delays are not modeled at pool level.
          * Reports ACTUAL sleeve-weighted `ex_cash` (not a constant 2% target identity!).
    """
    c_syms = list(c_snaps.keys())
    e_syms = list(e_snaps.keys())
    n_c, n_e = len(c_syms), len(e_syms)
    n_all = n_c + n_e
    if not (0.0 <= shared_buf <= 1.0 and 0.0 < max_single_w <= 1.0):
        raise ValueError("Pool buffer and sleeve cap must be valid capital fractions")
    if not isinstance(signal_lag_sessions, (int, np.integer)) or signal_lag_sessions < 0:
        raise ValueError("signal_lag_sessions must be a non-negative integer")
    if not (us_dates.is_unique and us_dates.is_monotonic_increasing and len(us_dates) >= 2):
        raise ValueError("Need at least two strictly increasing US close dates")
    missing_transit = [s for s in e_syms if "spot_transit_frac" not in e_snaps[s]]
    if t_plus_1_transit and require_equity_transit_data and missing_transit:
        raise ValueError(f"Missing equity settlement fractions for {missing_transit}")
    settlement = pd.DataFrame({
        s: e_snaps[s].get("spot_transit_frac", pd.Series(0.8, index=us_dates))
        for s in e_syms
    }).reindex(us_dates)
    if t_plus_1_transit and not (
        np.isfinite(settlement.to_numpy()).all()
        and (settlement.to_numpy() >= 0).all()
    ):
        raise ValueError("Equity settlement fractions must be finite and non-negative")
    # The terminal unwind fee can lower normalized sleeve NAV below its spot
    # value. A withdrawal locks at most its full capital allocation.
    settle_equity = settlement.clip(upper=1.0).shift(1).fillna(0.0).to_numpy(dtype=float)

    df_cn = pd.DataFrame({s: c_snaps[s]["nav"] for s in c_syms}).reindex(us_dates).ffill()
    df_en = pd.DataFrame({s: e_snaps[s]["nav"] for s in e_syms}).reindex(us_dates).ffill()
    df_cr = pd.DataFrame({s: c_snaps[s]["ret"] for s in c_syms}).reindex(us_dates).fillna(0.0)
    df_er = pd.DataFrame({s: e_snaps[s]["ret"] for s in e_syms}).reindex(us_dates).fillna(0.0)

    # Strictly LAGGED state known at t_{i-1} US close -> governs (t_{i-1}, t_i]
    df_ch = pd.DataFrame({s: c_snaps[s]["held"] for s in c_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_eh = pd.DataFrame({s: e_snaps[s]["held"] for s in e_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_cp = pd.DataFrame({s: c_snaps[s].get("pending_unwind", pd.Series(0.0, index=us_dates)) for s in c_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_ep = pd.DataFrame({s: e_snaps[s].get("pending_unwind", pd.Series(0.0, index=us_dates)) for s in e_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_cd = pd.DataFrame({s: c_snaps[s]["dep_frac"] for s in c_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_ed = pd.DataFrame({s: e_snaps[s]["dep_frac"] for s in e_syms}).reindex(us_dates).shift(1).fillna(0.0)
    df_cx = pd.DataFrame({s: c_snaps[s]["ex_frac"] for s in c_syms}).reindex(us_dates).shift(1).fillna(shared_buf)
    df_ex = pd.DataFrame({s: e_snaps[s]["ex_frac"] for s in e_syms}).reindex(us_dates).shift(1).fillna(shared_buf)

    r_idle = idle_r_s.reindex(us_dates).fillna(0.0).to_numpy(dtype=float)

    # 1-3. Buy-and-Hold Silos
    nav_crypto_only = df_cn.mean(axis=1)
    ret_crypto_only = nav_crypto_only.pct_change().to_numpy(dtype=float)[1:]
    dep_crypto_only = float(df_cd.iloc[1:].mean(axis=1).mean()) * 100.0

    nav_equity_only = df_en.mean(axis=1)
    ret_equity_only = nav_equity_only.pct_change().to_numpy(dtype=float)[1:]
    dep_equity_only = float(df_ed.iloc[1:].mean(axis=1).mean()) * 100.0

    nav_separate = 0.5 * nav_crypto_only + 0.5 * nav_equity_only
    ret_separate = nav_separate.pct_change().to_numpy(dtype=float)[1:]
    dep_separate = 0.5 * dep_crypto_only + 0.5 * dep_equity_only

    all_r = pd.concat([df_cr, df_er], axis=1).to_numpy(dtype=float)
    all_h = pd.concat([df_ch, df_eh], axis=1).to_numpy(dtype=float)
    all_p = pd.concat([df_cp, df_ep], axis=1).to_numpy(dtype=float)
    candidates = np.zeros_like(all_h, dtype=bool)
    if signal_lag_sessions < len(all_h):
        source = slice(0, len(all_h) - signal_lag_sessions)
        candidates[signal_lag_sessions:] = (all_h[source] > 0.5) & (all_p[source] < 0.5)
    all_d = pd.concat([df_cd, df_ed], axis=1).to_numpy(dtype=float)
    all_x = pd.concat([df_cx, df_ex], axis=1).to_numpy(dtype=float)
    all_transit = np.zeros((len(us_dates), n_all))
    if t_plus_1_transit:
        all_transit[:, n_c:] = settle_equity
        # Dates are either UTC session labels or UTC closing-bar times. The
        # observation used for allocation is the actual close of that session.
        market_closes = [
            pd.Timestamp(
                year=d.year, month=d.month, day=d.day,
                hour=13 if d.date().isoformat() in NYSE_EARLY_CLOSE_DATES_2026 else 16,
                tz="America/New_York",
            ) for d in us_dates
        ]
        maturities = [next_equity_settlement_time(t) for t in market_closes[:-1]]
    one_way_fees = np.concatenate([
        np.full(n_c, float(crypto_one_way_fee), dtype=float),
        np.full(n_e, float(equity_one_way_fee), dtype=float),
    ])

    def _run_dynamic_pool(weekly_entry_only: bool) -> Tuple[np.ndarray, Dict[str, float]]:
        n_d = len(us_dates)
        ret_p = np.zeros(n_d - 1, dtype=float)
        dep_arr = np.zeros(n_d - 1, dtype=float)
        idle_tt_arr = np.zeros(n_d - 1, dtype=float)
        ex_cash_arr = np.zeros(n_d - 1, dtype=float)
        transit_arr = np.zeros(n_d - 1, dtype=float)

        w_drift = np.zeros(n_all, dtype=float)
        pending_transit: dict[pd.Timestamp, float] = {}
        max_budget_error = 0.0
        tot_turnover = 0.0
        tot_fees = 0.0

        for idx_out, i in enumerate(range(1, n_d)):
            if t_plus_1_transit:
                pending_transit = {t: w for t, w in pending_transit.items() if t > market_closes[i - 1]}
            prior_transit = sum(pending_transit.values())
            held_mask = all_h[i] > 0.5
            pend_mask = all_p[i] > 0.5
            is_rebal_day = True
            if weekly_entry_only and idx_out > 0:
                is_rebal_day = us_dates[i - 1].isocalendar().week != us_dates[i - 2].isocalendar().week

            w_locked = np.where(pend_mask, w_drift, 0.0)
            tradable = held_mask & (~pend_mask)
            flex_mask = tradable & candidates[i]
            if is_rebal_day and flex_mask.any():
                free = max(0.0, 1.0 - float(w_locked.sum()) - prior_transit)
                flexible_target = flex_mask * min(max_single_w, free / int(flex_mask.sum()))
            else:
                flexible_target = np.where(flex_mask, w_drift, 0.0)
            # Flat sleeves paid both exit fees in their own returns. Only a
            # resize of a still-held sleeve adds incremental market turnover.
            trading_fee = np.maximum(all_d[i], 0.5) * one_way_fees
            w_curr, new_transit, fee_i, turn_i, w_unalloc_settled = _cash_feasible_pool_weights(
                w_drift, w_locked, flexible_target, all_transit[i], trading_fee, tradable, prior_transit,
            )
            if new_transit > 0.0:
                maturity = maturities[i - 1]
                pending_transit[maturity] = pending_transit.get(maturity, 0.0) + new_transit
            transit_i = prior_transit + new_transit
            w_idle_tt = (1.0 - shared_buf) * w_unalloc_settled
            w_extra_buf = shared_buf * w_unalloc_settled
            budget_error = abs(float(w_curr.sum()) + w_idle_tt + w_extra_buf + transit_i + fee_i - 1.0)
            if budget_error > 1e-12:
                raise ArithmeticError(f"Shared-pool capital discrepancy on {us_dates[i-1]}: {budget_error}")
            max_budget_error = max(max_budget_error, budget_error)

            tot_turnover += turn_i
            tot_fees += fee_i

            # Exact capital conservation: w_tot + w_idle_tt + w_extra_buf + transit_i + fee_i == 1.0!
            # Ending portfolio NAV = sum(w_curr * (1 + all_r[i])) + w_idle_tt * (1 + r_idle[i]) + w_extra_buf + transit_i
            #                      = 1.0 - fee_i + dot(w_curr, all_r[i]) + w_idle_tt * r_idle[i]
            gross_ret = float(np.dot(w_curr, all_r[i]) + w_idle_tt * r_idle[i])
            net_ret = gross_ret - fee_i
            ret_p[idx_out] = net_ret

            dep_arr[idx_out] = float(np.dot(w_curr, all_d[i])) * 100.0
            idle_tt_arr[idx_out] = w_idle_tt * 100.0
            ex_cash_arr[idx_out] = (float(np.dot(w_curr, all_x[i])) + w_extra_buf) * 100.0
            transit_arr[idx_out] = transit_i * 100.0

            denom_nav = 1.0 + net_ret
            if not np.isfinite(denom_nav) or denom_nav <= 0.0:
                raise ValueError(f"Shared-pool NAV exhausted on {us_dates[i]}")
            w_drift = (w_curr * (1.0 + all_r[i])) / denom_nav
            pending_transit = {t: w / denom_nav for t, w in pending_transit.items()}

        return ret_p, {
            "Actual_AvgDeployed_pct": round(float(dep_arr.mean()), 2),
            "Actual_AvgIdleTT_pct": round(float(idle_tt_arr.mean()), 2),
            "Actual_AvgExCash_pct": round(float(ex_cash_arr.mean()), 2),
            "AvgUnsettledTransit_pct": round(float(transit_arr.mean()), 2),
            "CumPoolRebalTurnover_pct": round(tot_turnover * 100.0, 1),
            "CumPoolRebalFees_bp": round(tot_fees * 10_000.0, 1),
            "MaxBudgetResidual_NAV": max_budget_error,
        }

    ret_shared, diag_daily = _run_dynamic_pool(weekly_entry_only=False)
    ret_weekly, diag_weekly = _run_dynamic_pool(weekly_entry_only=True)

    diagnostics = {
        **diag_daily,
        "WeeklyRebal_CumTurnover_pct": diag_weekly["CumPoolRebalTurnover_pct"],
        "WeeklyRebal_CumFees_bp": diag_weekly["CumPoolRebalFees_bp"],
        "WeeklyRebal_ActualDeployed_pct": diag_weekly["Actual_AvgDeployed_pct"],
        "WeeklyRebal_MaxBudgetResidual_NAV": diag_weekly["MaxBudgetResidual_NAV"],
        "EquityTransitProxySleeves": len(missing_transit) if t_plus_1_transit else 0,
        "SignalLag_USSessionsBeforeAllocationClose": int(signal_lag_sessions),
        "Crypto_AvgHeld_pct": round(float(df_ch.iloc[1:].mean(axis=1).mean()) * 100.0, 2),
        "Equity_AvgHeld_pct": round(float(df_eh.iloc[1:].mean(axis=1).mean()) * 100.0, 2),
    }
    return {
        "Crypto_Only": (ret_crypto_only, dep_crypto_only),
        "Equity_Only": (ret_equity_only, dep_equity_only),
        "Separate_Silos_50_50": (ret_separate, dep_separate),
        "Dynamic_Shared_Pool": (ret_shared, diag_daily["Actual_AvgDeployed_pct"]),
        "Dynamic_Shared_Pool_Weekly": (ret_weekly, diag_weekly["Actual_AvgDeployed_pct"]),
    }, diagnostics


def run_window3_study() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("[window3] Loading 11 equity/ETF panels + 5 crypto panels + real RWA APYs...", flush=True)
    buidl_fn = lambda t: load_empirical_rwa_hourly("BUIDL_eth", t)
    usyc_fn = lambda t: load_empirical_rwa_hourly("USYC_bsc", t)

    eq_panels: Dict[str, pd.DataFrame] = {}
    eq_buidl: Dict[str, np.ndarray] = {}
    eq_usyc: Dict[str, np.ndarray] = {}
    eq_zero: Dict[str, np.ndarray] = {}
    for sym in ALL_EQUITY_SYMBOLS:
        df_e = load_equity_carry_panel(sym, rwa_hourly_fn=buidl_fn)
        eq_panels[sym] = df_e
        eq_buidl[sym] = df_e["rwa_ann"].to_numpy(dtype=float)
        eq_usyc[sym] = usyc_fn(df_e["time"])
        eq_zero[sym] = np.zeros(len(df_e), dtype=float)

    crypto_panels = load_asset_panels()
    expected_crypto = {"BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "SOLUSDT"}
    if set(crypto_panels.keys()) != expected_crypto:
        raise RuntimeError(f"Missing crypto panels: {sorted(expected_crypto - set(crypto_panels.keys()))}")

    # Common US close timestamps for Window 3 Post-EWMA (`2026-05-16 ~ 2026-10-30 19:00 UTC`)
    spy_w3 = eq_panels["SPY"]
    spy_w3 = spy_w3[(spy_w3["time"] >= W3_EWMA_SWITCH) & (spy_w3["time"] <= W3_END)]
    spy_w3_us = spy_w3.loc[spy_w3["is_us_close"], ["time"]].copy()
    spy_w3_us["date"] = spy_w3_us["time"].dt.floor("D")
    us_close_ts_w3 = dict(zip(spy_w3_us["date"], spy_w3_us["time"]))
    us_dates_w3 = pd.DatetimeIndex(sorted(us_close_ts_w3.keys()))
    total_cal_days_w3 = float((us_dates_w3[-1] - us_dates_w3[0]).days)

    rf_h_spy = pd.Series(spy_w3["dtb3"].to_numpy(dtype=float) / 8760.0, index=spy_w3["time"])
    buidl_h_spy = pd.Series(np.nan_to_num(spy_w3["rwa_ann"].to_numpy(dtype=float), nan=0.0) / 8760.0, index=spy_w3["time"])
    usyc_h_spy = pd.Series(np.nan_to_num(usyc_fn(spy_w3["time"]), nan=0.0) / 8760.0, index=spy_w3["time"])

    def _compound_between_us(rate_h: pd.Series, target_dates: pd.DatetimeIndex, ts_map: Dict[pd.Timestamp, pd.Timestamp]) -> pd.Series:
        cum = (1.0 + rate_h).cumprod()
        target_ts = pd.DatetimeIndex([ts_map[d] for d in target_dates])
        at_close = cum.reindex(target_ts, method="ffill")
        at_close.index = target_dates
        return (at_close / at_close.shift(1) - 1.0).fillna(0.0)

    rf_us_w3 = _compound_between_us(rf_h_spy, us_dates_w3, us_close_ts_w3)
    buidl_us_w3 = _compound_between_us(buidl_h_spy, us_dates_w3, us_close_ts_w3)
    usyc_us_w3 = _compound_between_us(usyc_h_spy, us_dates_w3, us_close_ts_w3)

    # =========================================================================
    # PART 1: Equity/ETF Carry Across Regimes 3A / 3B / 3C & Collateral / Leverage / Buffer Grid
    # =========================================================================
    print("[window3] Part 1: Running Equity/ETF Carry across Regimes 3A/3B/3C...", flush=True)
    eq_configs = [
        ("USDT_Fixed4x", EquityCarryConfig(leverage=4.0, use_vol_cap=False, exchange_buffer_target=0.02), eq_zero),
        ("USDT_VolCap4_k5_Buf2", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02), eq_zero),
        ("USDT_VolCap4_k5_Buf2_NoFedwire", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02, fedwire_delay=False), eq_zero),
        ("BUIDL_Fixed3x_Buf2", EquityCarryConfig(leverage=3.0, use_vol_cap=False, exchange_buffer_target=0.02), eq_buidl),
        ("BUIDL_Fixed4x_Buf2", EquityCarryConfig(leverage=4.0, use_vol_cap=False, exchange_buffer_target=0.02), eq_buidl),
        ("BUIDL_Fixed5x_Buf2", EquityCarryConfig(leverage=5.0, use_vol_cap=False, exchange_buffer_target=0.02), eq_buidl),
        ("BUIDL_VolCap4_k5_Buf0", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.0), eq_buidl),
        ("BUIDL_VolCap4_k5_Buf2", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02), eq_buidl),
        ("BUIDL_VolCap4_k5_Buf5", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.05), eq_buidl),
        ("BUIDL_VolCap4_k5_DynBuf5", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, dyn_weekend_buffer=0.05), eq_buidl),
        ("BUIDL_VolCap4_k6_Buf2", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=6.0, vol_l_max=4.0, exchange_buffer_target=0.02), eq_buidl),
        ("BUIDL_VolCap4_k5_Buf2_Tax30", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02, dividend_withholding=0.30), eq_buidl),
        ("USYC_VolCap4_k5_Buf2", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02), eq_usyc),
        ("BUIDL_AlwaysOn_VolCap4_k5", EquityCarryConfig(use_vol_cap=True, vol_k_sigma=5.0, vol_l_max=4.0, exchange_buffer_target=0.02, always_on=True), eq_buidl),
    ]

    eq_regime_rows: List[dict] = []
    eq_asset_rows: List[dict] = []

    eq_snaps_buidl: Dict[str, Dict[str, pd.Series]] = {}
    eq_snaps_usdt: Dict[str, Dict[str, pd.Series]] = {}
    eq_snaps_usdt_nofed: Dict[str, Dict[str, pd.Series]] = {}
    eq_snaps_usyc: Dict[str, Dict[str, pd.Series]] = {}
    eq_snaps_tax30: Dict[str, Dict[str, pd.Series]] = {}
    eq_hourly_act_buidl: Dict[str, np.ndarray] = {}
    eq_hourly_act_usdt: Dict[str, np.ndarray] = {}

    # Regime 3A (2026-04-07..05-15, 10 common symbols ex-SOXL)
    spy_3a = eq_panels["SPY"]
    spy_3a = spy_3a[(spy_3a["time"] >= W3_PRE_EWMA_START) & (spy_3a["time"] < W3_EWMA_SWITCH)]
    spy_3a_us = spy_3a.loc[spy_3a["is_us_close"], ["time"]].copy()
    spy_3a_us["date"] = spy_3a_us["time"].dt.floor("D")
    us_close_ts_3a = dict(zip(spy_3a_us["date"], spy_3a_us["time"]))
    us_dates_3a = pd.DatetimeIndex(sorted(us_close_ts_3a.keys()))
    rf_us_3a = _compound_between_us(pd.Series(spy_3a["dtb3"].to_numpy(dtype=float) / 8760.0, index=spy_3a["time"]), us_dates_3a, us_close_ts_3a)
    buidl_us_3a = _compound_between_us(pd.Series(np.nan_to_num(spy_3a["rwa_ann"].to_numpy(dtype=float), nan=0.0) / 8760.0, index=spy_3a["time"]), us_dates_3a, us_close_ts_3a)
    cal_days_3a = float((us_dates_3a[-1] - us_dates_3a[0]).days)

    syms_3a = [s for s in ALL_EQUITY_SYMBOLS if s != "SOXL"]
    for label, cfg, ymap in eq_configs:
        if label in ("USDT_Fixed4x", "USDT_VolCap4_k5_Buf2", "BUIDL_VolCap4_k5_Buf2", "BUIDL_AlwaysOn_VolCap4_k5"):
            n3a_map = {}
            a3a_map = {}
            l3a = 0
            for sym in syms_3a:
                s_a, out_a = simulate_equity_carry(
                    eq_panels[sym], cfg, idle_yield_ann=ymap[sym],
                    start_ts=W3_PRE_EWMA_START, end_ts=W3_EWMA_SWITCH - datetime.timedelta(hours=1),
                )
                sn = _us_close_daily_snapshot(out_a, us_dates_3a, us_close_ts_3a)
                n3a_map[sym] = sn["nav"]
                a3a_map[sym] = sn["active"]
                l3a += s_a["Liquidations"]
            ew_3a = pd.DataFrame(n3a_map).mean(axis=1).pct_change().to_numpy(dtype=float)[1:]
            act_3a = float(pd.DataFrame(a3a_map).iloc[1:].mean(axis=1).mean()) * 100.0
            cagr_3a = _cagr_from_ret(ew_3a, cal_days_3a)
            pt_3a = _cagr_from_ret(buidl_us_3a.to_numpy(dtype=float)[1:], cal_days_3a)
            rf_3a_arr = rf_us_3a.to_numpy(dtype=float)[1:]
            eq_regime_rows.append({
                "regime": "Regime3A_PreEWMA_10Syms",
                "universe": "All_10_exSOXL",
                "policy": label,
                "us_return_days": len(ew_3a),
                "Active_US_pct": round(act_3a, 1),
                "Liquidations": l3a,
                "AnnRet_pct": round(cagr_3a, 2),
                "Excess_vs_BUIDL_pp": round(cagr_3a - pt_3a, 2),
                "ExcessSharpe_US": round(float(excess_sharpe(ew_3a, rf_3a_arr, 252.0)), 2),
                "MaxDD_US_pct": round(_mdd_from_ret(ew_3a), 2),
                "DailyES95_pct": round(_consistent_es95(ew_3a), 3),
            })

    # Exact telescoping partition of return intervals on Window 3 Post-EWMA (`us_dates_w3[1:]`)
    ret_dates_w3 = us_dates_w3[1:]
    idx_3b_end = int(np.where(us_dates_w3 < W3_CME_LAUNCH)[0][-1])
    cal_days_3b = float((us_dates_w3[idx_3b_end] - us_dates_w3[0]).days)
    cal_days_3c = float((us_dates_w3[-1] - us_dates_w3[idx_3b_end]).days)
    w3_masks = [
        ("W3_PostEWMA_05.18_10.30", np.ones(len(ret_dates_w3), dtype=bool), total_cal_days_w3),
        ("Regime3B_PreCME_05.18_07.24", (ret_dates_w3 < W3_CME_LAUNCH), cal_days_3b),
        ("Regime3C_PostCME_07.24_10.30", (ret_dates_w3 >= W3_CME_LAUNCH), cal_days_3c),
    ]

    for label, cfg, ymap in eq_configs:
        snaps_map: Dict[str, Dict[str, pd.Series]] = {}
        liq_map: Dict[str, pd.Series] = {}
        for sym in ALL_EQUITY_SYMBOLS:
            s_w, out_w = simulate_equity_carry(eq_panels[sym], cfg, idle_yield_ann=ymap[sym], start_ts=W3_EWMA_SWITCH, end_ts=W3_END)
            if label == "BUIDL_VolCap4_k5_Buf2":
                eq_hourly_act_buidl[sym] = out_w["active"].to_numpy(dtype=bool)
            elif label == "USDT_VolCap4_k5_Buf2":
                eq_hourly_act_usdt[sym] = out_w["active"].to_numpy(dtype=bool)
            sn = _us_close_daily_snapshot(out_w, us_dates_w3, us_close_ts_w3)
            snaps_map[sym] = sn
            tmp_l = out_w.set_index("time")["liquidated"].astype(int)
            liq_s = pd.Series(0, index=ret_dates_w3)
            prev_t = us_close_ts_w3[us_dates_w3[0]]
            for d in ret_dates_w3:
                t_end = us_close_ts_w3[d]
                liq_s.loc[d] = int(tmp_l.loc[(tmp_l.index > prev_t) & (tmp_l.index <= t_end)].sum())
                prev_t = t_end
            liq_map[sym] = liq_s

            if label in ("BUIDL_VolCap4_k5_Buf2", "USDT_Fixed4x", "BUIDL_Fixed5x_Buf2", "BUIDL_AlwaysOn_VolCap4_k5"):
                eq_asset_rows.append({
                    "policy": label,
                    "symbol": sym,
                    "group": "ETF" if sym in ETF_SYMBOLS else "SingleStock",
                    **s_w,
                })

        if label == "BUIDL_VolCap4_k5_Buf2":
            eq_snaps_buidl = snaps_map
        elif label == "USDT_VolCap4_k5_Buf2":
            eq_snaps_usdt = snaps_map
        elif label == "USDT_VolCap4_k5_Buf2_NoFedwire":
            eq_snaps_usdt_nofed = snaps_map
        elif label == "USYC_VolCap4_k5_Buf2":
            eq_snaps_usyc = snaps_map
        elif label == "BUIDL_VolCap4_k5_Buf2_Tax30":
            eq_snaps_tax30 = snaps_map

        for reg_name, m, cal_d in w3_masks:
            rf_sub = rf_us_w3.to_numpy(dtype=float)[1:][m]
            pt_cagr = _cagr_from_ret(buidl_us_w3.to_numpy(dtype=float)[1:][m], cal_d)
            for univ_name, syms_u in [
                ("All_11_Equities", ALL_EQUITY_SYMBOLS),
                ("ETF_4_Only", ETF_SYMBOLS),
                ("SingleStock_7_Only", SINGLE_STOCK_SYMBOLS),
            ]:
                if univ_name != "All_11_Equities" and label not in (
                    "USDT_Fixed4x", "USDT_VolCap4_k5_Buf2", "BUIDL_Fixed4x_Buf2",
                    "BUIDL_VolCap4_k5_Buf2", "BUIDL_VolCap4_k5_Buf2_Tax30", "BUIDL_AlwaysOn_VolCap4_k5",
                ):
                    continue
                ew_full = pd.DataFrame({s: snaps_map[s]["nav"] for s in syms_u}).mean(axis=1).pct_change().to_numpy(dtype=float)[1:]
                ew = ew_full[m]
                act_mean = float(pd.DataFrame({s: snaps_map[s]["active"] for s in syms_u}).iloc[1:].mean(axis=1).to_numpy()[m].mean()) * 100.0
                liqs = int(pd.DataFrame({s: liq_map[s] for s in syms_u}).sum(axis=1).to_numpy()[m].sum())
                cagr = _cagr_from_ret(ew, cal_d)
                ex_s = ew - rf_sub
                sr = float(excess_sharpe(ew, rf_sub, 252.0)) if np.std(ex_s, ddof=1) > 1e-10 else float("nan")
                eq_regime_rows.append({
                    "regime": reg_name,
                    "universe": univ_name,
                    "policy": label,
                    "us_return_days": int(m.sum()),
                    "Active_US_pct": round(act_mean, 1),
                    "Liquidations": liqs,
                    "AnnRet_pct": round(cagr, 2),
                    "Excess_vs_BUIDL_pp": round(cagr - pt_cagr, 2),
                    "ExcessSharpe_US": round(sr, 2) if np.isfinite(sr) else float("nan"),
                    "MaxDD_US_pct": round(_mdd_from_ret(ew), 2),
                    "DailyES95_pct": round(_consistent_es95(ew), 3),
                })

    # =========================================================================
    # PART 2: Crypto + Equity Dynamic Shared Pool & Pure Yield Isolation
    # =========================================================================
    print("[window3] Part 2: Running Crypto + Equity Dynamic Shared Pool comparison...", flush=True)
    sp_buidl_c = CollateralSpec("Real_BUIDL_Fedwire", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0, fedwire_rebal_delay=True, fedwire_block_entry=True)
    sp_usyc_c = CollateralSpec("Real_USYC_Fedwire", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0, fedwire_rebal_delay=True, fedwire_block_entry=True)
    # Identical Fedwire constraints with 0% idle yield (unconfounded pure idle-yield control!)
    sp_usdt_same_fed = CollateralSpec("USDT_SameFedwire", "zero", "zero", haircut=0.0, fee_drag_ann=0.0, fedwire_rebal_delay=True, fedwire_block_entry=True)
    # Realistic USDT without Fedwire delay
    sp_usdt_nofed = CollateralSpec("USDT_NoFedwire", "zero", "zero", haircut=0.0, fee_drag_ann=0.0, fedwire_rebal_delay=False, fedwire_block_entry=False)

    c_snaps_buidl: Dict[str, Dict[str, pd.Series]] = {}
    c_snaps_usyc: Dict[str, Dict[str, pd.Series]] = {}
    c_snaps_usdt_same: Dict[str, Dict[str, pd.Series]] = {}
    c_snaps_usdt_nofed: Dict[str, Dict[str, pd.Series]] = {}
    c_hourly_act_buidl: Dict[str, np.ndarray] = {}
    c_hourly_act_usdt_same: Dict[str, np.ndarray] = {}

    for sym, df_c in crypto_panels.items():
        sched_full = compute_vol_only_leverage_schedule(df_c, k_sigma=5.0, mmr=0.005, l_min=1.0, l_max=4.0)
        m_emp = (df_c["time"] >= pd.Timestamp("2026-04-10 00:00:00+00:00")) & (df_c["time"] <= W3_END)
        df_sub = df_c.loc[m_emp].reset_index(drop=True)
        sched_sub = sched_full[m_emp.to_numpy()]
        r_buidl = load_empirical_rwa_hourly("BUIDL_eth", df_sub["time"])
        r_usyc = load_empirical_rwa_hourly("USYC_bsc", df_sub["time"])

        _, out_cb = simulate_carry_p0_fixed(
            df_sub, leverage=1.0, spec=sp_buidl_c, tier="low", rebal_hours=24.0,
            leverage_schedule=sched_sub, exchange_buffer_target=0.02, force_two_bucket=True,
            custom_idle_ann=r_buidl,
        )
        _, out_cu = simulate_carry_p0_fixed(
            df_sub, leverage=1.0, spec=sp_usyc_c, tier="low", rebal_hours=24.0,
            leverage_schedule=sched_sub, exchange_buffer_target=0.02, force_two_bucket=True,
            custom_idle_ann=r_usyc,
        )
        _, out_c_same = simulate_carry_p0_fixed(
            df_sub, leverage=1.0, spec=sp_usdt_same_fed, tier="low", rebal_hours=24.0,
            leverage_schedule=sched_sub, exchange_buffer_target=0.02, force_two_bucket=True,
        )
        _, out_c_nofed = simulate_carry_p0_fixed(
            df_sub, leverage=1.0, spec=sp_usdt_nofed, tier="low", rebal_hours=24.0,
            leverage_schedule=sched_sub, exchange_buffer_target=0.02, force_two_bucket=True,
        )

        c_snaps_buidl[sym] = _us_close_daily_snapshot(out_cb, us_dates_w3, us_close_ts_w3)
        c_snaps_usyc[sym] = _us_close_daily_snapshot(out_cu, us_dates_w3, us_close_ts_w3)
        c_snaps_usdt_same[sym] = _us_close_daily_snapshot(out_c_same, us_dates_w3, us_close_ts_w3)
        c_snaps_usdt_nofed[sym] = _us_close_daily_snapshot(out_c_nofed, us_dates_w3, us_close_ts_w3)
        common_window = out_cb["time"] >= W3_EWMA_SWITCH
        c_hourly_act_buidl[sym] = out_cb.loc[common_window, "active"].to_numpy(dtype=bool)
        c_hourly_act_usdt_same[sym] = out_c_same.loc[common_window, "active"].to_numpy(dtype=bool)

    # Verify HOURLY active-path identity between Real_BUIDL and USDT_SameFedwire across all 16 sleeves!
    buidl_active = {**c_hourly_act_buidl, **eq_hourly_act_buidl}
    zero_active = {**c_hourly_act_usdt_same, **eq_hourly_act_usdt}
    mismatch_hours = {sym: int(np.count_nonzero(path != zero_active[sym])) for sym, path in buidl_active.items()}
    same_path_mismatches = sum(n > 0 for n in mismatch_hours.values())

    # Strictly Fedwire-closed weekend/holiday single-sleeve pre-topup shortfall peak
    eq_max_weekend_shortfall_pct = float(
        pd.DataFrame({s: eq_snaps_buidl[s]["weekend_need"] for s in ALL_EQUITY_SYMBOLS}).max().max()
    ) * 100.0

    pool_rows: List[dict] = []
    pool_boot_rows: List[dict] = []

    # Notice: each variant uses its OWN sleeve snapshots (active/held/ex_frac/dep_frac), NEVER mixing BUIDL active into USDT!
    pool_variants = [
        ("Real_BUIDL_All11Eq", c_snaps_buidl, eq_snaps_buidl, buidl_us_w3),
        ("Real_BUIDL_Tax30_All11Eq", c_snaps_buidl, eq_snaps_tax30, buidl_us_w3),
        ("Real_BUIDL_ETF4Only", c_snaps_buidl, {s: eq_snaps_buidl[s] for s in ETF_SYMBOLS}, buidl_us_w3),
        ("Real_USYC_All11Eq", c_snaps_usyc, eq_snaps_usyc, usyc_us_w3),
        ("USDT_SameFedwire_All11Eq", c_snaps_usdt_same, eq_snaps_usdt, pd.Series(0.0, index=us_dates_w3)),
        ("USDT_NoFedwire_All11Eq", c_snaps_usdt_nofed, eq_snaps_usdt_nofed, pd.Series(0.0, index=us_dates_w3)),
    ]

    rf_arr_w3 = rf_us_w3.to_numpy(dtype=float)[1:]
    buidl_arr_w3 = buidl_us_w3.to_numpy(dtype=float)[1:]
    buidl_cagr_w3 = _cagr_from_ret(buidl_arr_w3, total_cal_days_w3)

    pool_rows.append({
        "variant": "Benchmark",
        "architecture": "Passive_BUIDL_NoTrade",
        "us_return_days": len(rf_arr_w3),
        "Actual_AvgDeployed_pct": 0.0,
        "AnnRet_pct": round(buidl_cagr_w3, 2),
        "Excess_vs_BUIDL_pp": 0.0,
        "ExcessSharpe_US": float("nan"),
        "MaxDD_US_pct": 0.0,
        "DailyES95_pct": round(_consistent_es95(buidl_arr_w3), 3),
    })

    stored_shared: Dict[str, np.ndarray] = {}
    stored_separate: Dict[str, np.ndarray] = {}
    variant_diags: Dict[str, Dict[str, float]] = {}
    for vname, csn, esn, ir in pool_variants:
        res_map, diag = build_shared_pool_comparison(
            us_dates_w3, csn, esn, ir, shared_buf=0.02, max_single_w=0.15,
            t_plus_1_transit=True, require_equity_transit_data=True, signal_lag_sessions=1,
        )
        variant_diags[vname] = diag
        for arch, (rarr, util) in res_map.items():
            cagr = _cagr_from_ret(rarr, total_cal_days_w3)
            ex = rarr - rf_arr_w3
            sr = float(excess_sharpe(rarr, rf_arr_w3, 252.0)) if np.std(ex, ddof=1) > 1e-10 else float("nan")
            pool_rows.append({
                "variant": vname,
                "architecture": arch,
                "us_return_days": len(rarr),
                "Actual_AvgDeployed_pct": round(util, 1),
                "AnnRet_pct": round(cagr, 2),
                "Excess_vs_BUIDL_pp": round(cagr - buidl_cagr_w3, 2),
                "ExcessSharpe_US": round(sr, 2) if np.isfinite(sr) else float("nan"),
                "MaxDD_US_pct": round(_mdd_from_ret(rarr), 2),
                "DailyES95_pct": round(_consistent_es95(rarr), 3),
            })
        stored_shared[vname] = res_map["Dynamic_Shared_Pool"][0]
        stored_separate[vname] = res_map["Separate_Silos_50_50"][0]

        for ctrl_arch in ("Separate_Silos_50_50", "Crypto_Only", "Equity_Only"):
            bt = _paired_bootstrap_portfolio(
                res_map["Dynamic_Shared_Pool"][0],
                res_map[ctrl_arch][0],
                rf_arr_w3,
                total_cal_days_w3,
                ann_periods=252.0,
                block_len=5,
                n_boot=2000,
                seed=42,
            )
            pool_boot_rows.append({
                "variant": vname,
                "treatment": "Dynamic_Shared_Pool",
                "control": ctrl_arch,
                **bt,
            })

    # Active flags describe holding decisions. Reinvested balances and order
    # quantities can still differ between matched-constraint collateral paths.
    for ctrl_var, label_var in [
        ("USDT_SameFedwire_All11Eq", "MatchedFedwire_BUIDL_vs_USDT"),
        ("USDT_NoFedwire_All11Eq", "Realistic_BUIDL_vs_USDT_NoFedwire"),
    ]:
        bt_rwa = _paired_bootstrap_portfolio(
            stored_shared["Real_BUIDL_All11Eq"],
            stored_shared[ctrl_var],
            rf_arr_w3,
            total_cal_days_w3,
            ann_periods=252.0,
            block_len=5,
            n_boot=2000,
            seed=43,
        )
        pool_boot_rows.append({
            "variant": label_var,
            "treatment": "Dynamic_Shared_Pool (BUIDL)",
            "control": f"Dynamic_Shared_Pool ({ctrl_var})",
            **bt_rwa,
        })

    buidl, zero = "Real_BUIDL_All11Eq", "USDT_SameFedwire_All11Eq"
    interaction = paired_pool_collateral_interaction(
        stored_shared[buidl], stored_separate[buidl], stored_shared[zero], stored_separate[zero],
        total_cal_days_w3,
    )
    df_eq_reg = pd.DataFrame(eq_regime_rows)
    df_eq_as = pd.DataFrame(eq_asset_rows)
    df_pool = pd.DataFrame(pool_rows)
    df_pboot = pd.DataFrame(pool_boot_rows)

    df_eq_reg.to_csv(OUT_DIR / "table_equity_carry_regimes.csv", index=False)
    df_eq_as.to_csv(OUT_DIR / "table_equity_carry_per_asset.csv", index=False)
    df_pool.to_csv(OUT_DIR / "table_shared_pool_comparison.csv", index=False)
    df_pboot.to_csv(OUT_DIR / "table_shared_pool_bootstrap.csv", index=False)

    manifest = {
        "script": "finda_perp.experiments.equity_carry_and_shared_pool",
        "git_head": _git_head(),
        "pandas_version": pd.__version__,
        "window3_slice_start": str(W3_EWMA_SWITCH),
        "window3_slice_end": str(W3_END),
        "first_us_close_ts": str(us_close_ts_w3[us_dates_w3[0]]),
        "last_us_close_ts": str(us_close_ts_w3[us_dates_w3[-1]]),
        "us_return_days": len(rf_arr_w3),
        "calendar_days": total_cal_days_w3,
        "regime_3b_cal_days": cal_days_3b,
        "regime_3c_cal_days": cal_days_3c,
        "equity_symbols": list(ALL_EQUITY_SYMBOLS),
        "crypto_symbols": sorted(expected_crypto),
        "crypto_one_way_fee_bp": round(CRYPTO_ONE_WAY_FEE * 10_000.0, 2),
        "equity_one_way_fee_bp": round(EQUITY_ONE_WAY_FEE * 10_000.0, 2),
        "same_fedwire_active_path_mismatches": int(same_path_mismatches),
        "active_path_mismatched_symbol_hours": sum(mismatch_hours.values()),
        "active_path_mismatched_hours_by_symbol": mismatch_hours,
        "active_path_definition": "Hourly active flags only; quantities and cash balances may differ.",
        "equity_pool_transit_rule": "Withdrawn spot value and unsettled proceeds mature at the modeled T+1 settlement timestamp. Unavailable balances carry across trading days closed to settlement.",
        "collateral_pool_interaction": interaction,
        "bootstrap_spec": "paired uncentered circular block bootstrap, B=2000, block_len=5 US days, one-sided sign proportions",
        "equity_single_sleeve_max_weekend_shortfall_pct": round(eq_max_weekend_shortfall_pct, 3),
        "shared_pool_diagnostics": variant_diags,
        "outputs": [
            "table_equity_carry_regimes.csv",
            "table_equity_carry_per_asset.csv",
            "table_shared_pool_comparison.csv",
            "table_shared_pool_bootstrap.csv",
        ],
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== PART 1: WINDOW 3 EQUITY/ETF CARRY REGIMES (All 11 Equities) ===")
    print(df_eq_reg[df_eq_reg["universe"] == "All_11_Equities"].to_string(index=False))
    print("\n--- Regime 3A (Pre-EWMA 10 Syms) & ETF vs Single-Stock Split (W3 Post-EWMA) ---")
    print(df_eq_reg[(df_eq_reg["regime"] == "Regime3A_PreEWMA_10Syms") | ((df_eq_reg["regime"] == "W3_PostEWMA_05.18_10.30") & (df_eq_reg["universe"] != "All_11_Equities"))].to_string(index=False))

    print("\n=== PART 2: DYNAMIC SHARED POOL & PURE COLLATERAL ISOLATION (2026-05-18 ~ 2026-10-30) ===")
    print(df_pool.to_string(index=False))
    print("\n=== PAIRED 5-DAY BLOCK BOOTSTRAP (ONE-SIDED SIGN PROPORTIONS) ===")
    print(df_pboot.to_string(index=False))
    print(f"\nMain Shared Pool Diagnostics: {json.dumps(variant_diags['Real_BUIDL_All11Eq'])}")
    print(f"Same-Fedwire active-path mismatches: {same_path_mismatches} | Single-sleeve max weekend shortfall: {eq_max_weekend_shortfall_pct:.3f}%")


if __name__ == "__main__":
    run_window3_study()
