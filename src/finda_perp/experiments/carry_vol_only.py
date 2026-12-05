"""VolOnly / VolCap4 Dynamic Leverage Study for ③ Crypto Carry (Aligned & OOS-Controlled Edition).

Single reproducible entrypoint producing date-aligned, unconfounded comparisons across 5 crypto assets
(`BTC, ETH, XRP, DOGE, SOL`, common overlap `2020-10-01 ~ 2026-10-31`) with:
  1. Unconfounded `h=0%` rail trio (`TT_Idle_Ideal`, `TT_Idle_Fedwire_RebalOnly`, `TT_Idle_Fedwire_Both`)
     plus `TT_Full_Ideal` (`h=2%`, idle+margin companion).
  2. Fixed Fedwire calendar (spring-DST safe) & true long-closure pre-close rebalance (`>= 12h` only;
     excludes routine Mon–Thu 19:00–21:00 ET maintenance).
  3. Unified policy grid applied identically across all rails (`Fixed_3x/4x/5x`, `VolOnly_k6`,
     `VolCap4_k5`, `VolCap4_k6`, `VolCap4_k6_LongPre`) evaluated against:
       - `MatchFix_PreCalib`: strictly causal out-of-sample fixed control (calibrated on Pre `< 2024-03-12`
         realized active leverage only, then locked for Post `>= 2024-03-12`)
       - `MatchFix_InSample`: ex-post sub-period matched average target leverage diagnostic
  4. Exact common-date EW5 alignment for returns, liquidations, and Passive TT benchmark (`DTB3-15bp`),
     consistent `ES95` tail definition in point estimates & vectorized 5-day circular block bootstrap
     directly on EW5 portfolio metrics, plus `Post_ExNov24` event-exclusion sensitivity.

Outputs written to `results/runs/carry_vol_only/`.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from finda_perp.evaluation import excess_sharpe
from finda_perp.experiments.carry_p0_2x2 import to_daily_returns
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_vol_only_leverage_schedule,
    default_collateral_suite,
    simulate_carry_p0_fixed,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "results" / "runs" / "carry_vol_only"
SPLIT_TS = pd.Timestamp("2024-03-12 00:00:00+00:00")
NOV24_START = pd.Timestamp("2024-11-01 00:00:00+00:00")
NOV24_END = pd.Timestamp("2024-12-03 23:59:59+00:00")


def _consistent_es95_loss(ret_d: np.ndarray) -> float:
    """Exact daily 95% Expected Shortfall loss (%) using `k = max(1, floor(0.05 * n))` smallest returns."""
    r = np.asarray(ret_d, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 20:
        return float("nan")
    k_tail = max(1, int(np.floor(0.05 * n)))
    return float(-np.partition(r, k_tail - 1)[:k_tail].mean() * 100.0)


def _cagr_pct(ret_d: np.ndarray) -> float:
    r = np.asarray(ret_d, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    nav = float(np.prod(1.0 + r))
    return float((nav ** (365.0 / len(r)) - 1.0) * 100.0) if nav > 0.0 else -100.0


def _mdd_pct(ret_d: np.ndarray) -> float:
    r = np.asarray(ret_d, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return float("nan")
    nav = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    return float(((nav / np.maximum.accumulate(nav)) - 1.0).min() * 100.0)


def _safe_excess_sharpe(ret_d: np.ndarray, rf_d: np.ndarray) -> float:
    r = np.asarray(ret_d, dtype=float)
    rf = np.asarray(rf_d, dtype=float)
    m = np.isfinite(r) & np.isfinite(rf)
    ex = r[m] - rf[m]
    if len(ex) < 20 or float(np.std(ex, ddof=1)) < 1e-8:
        return float("nan")
    return float(excess_sharpe(r[m], rf[m], periods_per_year=365.0))


def _paired_ew5_bootstrap(
    ret_v: np.ndarray,
    ret_c: np.ndarray,
    rf_d: np.ndarray,
    liq_v: np.ndarray,
    liq_c: np.ndarray,
    block_len: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Vectorized paired circular block bootstrap on EW5 portfolio CAGR, ExcessSharpe, ES95, and daily Liqs."""
    rv = np.asarray(ret_v, dtype=float)
    rc = np.asarray(ret_c, dtype=float)
    rf = np.asarray(rf_d, dtype=float)
    lv = np.asarray(liq_v, dtype=float)
    lc = np.asarray(liq_c, dtype=float)
    m = np.isfinite(rv) & np.isfinite(rc) & np.isfinite(rf)
    rv, rc, rf, lv, lc = rv[m], rc[m], rf[m], lv[m], lc[m]
    n = len(rv)
    if n < 30:
        return {k: float("nan") for k in (
            "CAGR_Diff_pp", "CAGR_CI_lo", "CAGR_CI_hi", "CAGR_p_gt0",
            "SR_Diff", "SR_CI_lo", "SR_CI_hi", "SR_p_gt0",
            "ES95_Diff_pp", "ES95_CI_lo", "ES95_CI_hi", "ES95_p_lt0",
            "Liq_Diff", "Liq_p_lt0",
        )}

    obs_cagr_d = _cagr_pct(rv) - _cagr_pct(rc)
    obs_sr_d = _safe_excess_sharpe(rv, rf) - _safe_excess_sharpe(rc, rf)
    obs_es_d = _consistent_es95_loss(rv) - _consistent_es95_loss(rc)
    obs_liq_d = float(lv.sum() - lc.sum())

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_len))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_len)[None, None, :]).reshape(n_boot, -1)[:, :n] % n

    bv = rv[idx]
    bc = rc[idx]
    brf = rf[idx]
    blv = lv[idx]
    blc = lc[idx]

    # CAGR diff (exact log-sum compounding)
    cagr_v = (np.exp(np.log1p(bv).sum(axis=1) * (365.0 / n)) - 1.0) * 100.0
    cagr_c = (np.exp(np.log1p(bc).sum(axis=1) * (365.0 / n)) - 1.0) * 100.0
    cagr_diff = cagr_v - cagr_c

    # Excess Sharpe diff
    ex_v = bv - brf
    ex_c = bc - brf
    std_v = ex_v.std(axis=1, ddof=1)
    std_c = ex_c.std(axis=1, ddof=1)
    sr_v = np.where(std_v > 1e-10, ex_v.mean(axis=1) / std_v * np.sqrt(365.0), np.nan)
    sr_c = np.where(std_c > 1e-10, ex_c.mean(axis=1) / std_c * np.sqrt(365.0), np.nan)
    sr_diff = sr_v - sr_c
    sr_valid = sr_diff[np.isfinite(sr_diff)]

    # Exact consistent ES95 diff (negative = Vol has lower tail loss)
    k_tail = max(1, int(np.floor(0.05 * n)))
    es_v = -np.partition(bv, k_tail - 1, axis=1)[:, :k_tail].mean(axis=1) * 100.0
    es_c = -np.partition(bc, k_tail - 1, axis=1)[:, :k_tail].mean(axis=1) * 100.0
    es_diff = es_v - es_c

    # Daily total liquidation diff (negative = Vol has fewer liquidations)
    liq_diff = blv.sum(axis=1) - blc.sum(axis=1)

    return {
        "CAGR_Diff_pp": round(float(obs_cagr_d), 3),
        "CAGR_CI_lo": round(float(np.quantile(cagr_diff, 0.025)), 3),
        "CAGR_CI_hi": round(float(np.quantile(cagr_diff, 0.975)), 3),
        "CAGR_p_gt0": round(float(np.mean(cagr_diff <= 0.0)), 4),
        "SR_Diff": round(float(obs_sr_d), 3) if np.isfinite(obs_sr_d) else float("nan"),
        "SR_CI_lo": round(float(np.quantile(sr_valid, 0.025)), 3) if len(sr_valid) else float("nan"),
        "SR_CI_hi": round(float(np.quantile(sr_valid, 0.975)), 3) if len(sr_valid) else float("nan"),
        "SR_p_gt0": round(float(np.mean(sr_valid <= 0.0)), 4) if len(sr_valid) else float("nan"),
        "ES95_Diff_pp": round(float(obs_es_d), 4),
        "ES95_CI_lo": round(float(np.quantile(es_diff, 0.025)), 4),
        "ES95_CI_hi": round(float(np.quantile(es_diff, 0.975)), 4),
        "ES95_p_lt0": round(float(np.mean(es_diff >= 0.0)), 4),
        "Liq_Diff": int(round(obs_liq_d)),
        "Liq_p_lt0": round(float(np.mean(liq_diff >= 0.0)), 4),
    }


def _daily_liq_series(out_df: pd.DataFrame) -> pd.Series:
    tmp = out_df[["time", "liquidated"]].copy()
    tmp["date"] = pd.to_datetime(tmp["time"], utc=True).dt.floor("D")
    return tmp.groupby("date")["liquidated"].sum().astype(int)


def _daily_short_to_nav_series(out_df: pd.DataFrame) -> pd.Series:
    tmp = out_df[["time", "short_to_nav"]].copy()
    tmp["date"] = pd.to_datetime(tmp["time"], utc=True).dt.floor("D")
    return tmp.groupby("date")["short_to_nav"].mean()


def run_vol_only_study() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_asset_panels()
    expected_syms = {"BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "SOLUSDT"}
    if set(panels.keys()) != expected_syms:
        raise RuntimeError(f"Expected all 5 crypto panels {sorted(expected_syms)}, got {sorted(panels.keys())}")

    suite = default_collateral_suite()
    rails: List[Tuple[str, CollateralSpec]] = [
        ("TT_Idle_Ideal", suite["TT_IdleOnly_1_0"]),
        ("TT_Idle_Fedwire_RebalOnly", suite["TT_IdleOnly_FedwireRebalOnly"]),
        ("TT_Idle_Fedwire_Both", suite["TT_IdleOnly_FedwireDelay"]),
        ("TT_Full_Ideal", suite["TT_Full_1_1_Ideal"]),
    ]

    fixed_grid = [3.0, 4.0, 5.0]
    # (name, k_sigma, l_max, weekend_horizon_mult, pre_fedwire_close_rebal)
    vol_configs = [
        ("VolOnly_k6", 6.0, 10.0, 1.0, False),
        ("VolCap4_k5", 5.0, 4.0, 1.0, False),
        ("VolCap4_k6", 6.0, 4.0, 1.0, False),
        ("VolCap4_k6_LongPre", 6.0, 4.0, math.sqrt(2.1), True),
    ]

    # Pre-compute common 5-asset daily index & aligned RF / Passive TT series
    daily_rf_map: Dict[str, pd.Series] = {}
    daily_pt_map: Dict[str, pd.Series] = {}
    for sym, df in panels.items():
        t_utc = pd.to_datetime(df["time"], utc=True)
        d_col = t_utc.dt.floor("D")
        rf_h = df["dtb3"].to_numpy(dtype=float) / 8760.0
        pt_h = np.maximum(0.0, df["dtb3"].to_numpy(dtype=float) - 0.0015) / 8760.0
        daily_rf_map[sym] = pd.DataFrame({"d": d_col, "v": rf_h}).groupby("d")["v"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))
        daily_pt_map[sym] = pd.DataFrame({"d": d_col, "v": pt_h}).groupby("d")["v"].apply(lambda x: float(np.prod(1.0 + x) - 1.0))

    common_dates = pd.DataFrame(daily_rf_map).dropna(how="any").index.sort_values()
    rf_common = pd.DataFrame(daily_rf_map).loc[common_dates].mean(axis=1)
    pt_common = pd.DataFrame(daily_pt_map).loc[common_dates].mean(axis=1)

    regimes: List[Tuple[str, np.ndarray]] = [
        ("Full_20.10_26.10", np.ones(len(common_dates), dtype=bool)),
        ("Pre_20.10_24.03", (common_dates < SPLIT_TS)),
        ("Post_24.03_26.10", (common_dates >= SPLIT_TS)),
        ("Post_ExNov24", (common_dates >= SPLIT_TS) & (~((common_dates >= NOV24_START) & (common_dates <= NOV24_END)))),
    ]

    per_asset_rows: List[dict] = []
    ew5_rows: List[dict] = []
    ew5_boot_rows: List[dict] = []

    for rail_name, spec in rails:
        print(f"[carry_vol_only] Running rail: {rail_name}...", flush=True)
        # Store common-date daily returns, daily liquidations, daily short_to_nav per policy
        pol_ret: Dict[str, Dict[str, pd.Series]] = {}
        pol_liq: Dict[str, Dict[str, pd.Series]] = {}
        pol_stn: Dict[str, Dict[str, pd.Series]] = {}

        for sym, df in panels.items():
            # 1. Fixed leverage benchmarks
            for L in fixed_grid:
                pol = f"Fixed_{int(L)}x"
                s, out = simulate_carry_p0_fixed(df, leverage=L, spec=spec, tier="low", rebal_hours=24.0)
                rd = to_daily_returns(out)
                ld = _daily_liq_series(out)
                sd = _daily_short_to_nav_series(out)
                pol_ret.setdefault(pol, {})[sym] = rd
                pol_liq.setdefault(pol, {})[sym] = ld
                pol_stn.setdefault(pol, {})[sym] = sd
                per_asset_rows.append(_asset_row(rail_name, sym, pol, s, out, common_dates, rf_common))

            # 2. Vol policies + PreCalib (strictly OOS) + InSample matched fixed controls
            for pol, k_sig, l_max, wmult, pre_fed in vol_configs:
                sched = compute_vol_only_leverage_schedule(
                    df,
                    k_sigma=k_sig,
                    mmr=0.005,
                    vol_window_hours=480,
                    min_periods=72,
                    l_min=1.0,
                    l_max=l_max,
                    weekend_horizon_mult=wmult,
                    min_closure_hours=12,
                )
                s_v, out_v = simulate_carry_p0_fixed(
                    df,
                    leverage=1.0,
                    spec=spec,
                    tier="low",
                    rebal_hours=24.0,
                    leverage_schedule=sched,
                    pre_fedwire_close_rebal=pre_fed,
                )
                pol_ret.setdefault(pol, {})[sym] = to_daily_returns(out_v)
                pol_liq.setdefault(pol, {})[sym] = _daily_liq_series(out_v)
                pol_stn.setdefault(pol, {})[sym] = _daily_short_to_nav_series(out_v)
                per_asset_rows.append(_asset_row(rail_name, sym, pol, s_v, out_v, common_dates, rf_common))

                # Realized average active target leverage in Pre (< SPLIT_TS) and Full
                out_t = pd.to_datetime(out_v["time"], utc=True)
                pre_act = out_v.loc[(out_t < SPLIT_TS) & out_v["active"], "target_lev"]
                post_act = out_v.loc[(out_t >= SPLIT_TS) & out_v["active"], "target_lev"]
                l_pre = float(pre_act.mean()) if len(pre_act) > 0 else 1.0
                l_post = float(post_act.mean()) if len(post_act) > 0 else l_pre

                # Strictly OOS fixed control: calibrate L ONLY on Pre, lock constant L for entire run (valid OOS in Post)
                oos_pol = f"MatchFixPreCalib_{pol}"
                s_oos, out_oos = simulate_carry_p0_fixed(
                    df,
                    leverage=max(1.0, l_pre),
                    spec=spec,
                    tier="low",
                    rebal_hours=24.0,
                    pre_fedwire_close_rebal=pre_fed,
                )
                pol_ret.setdefault(oos_pol, {})[sym] = to_daily_returns(out_oos)
                pol_liq.setdefault(oos_pol, {})[sym] = _daily_liq_series(out_oos)
                pol_stn.setdefault(oos_pol, {})[sym] = _daily_short_to_nav_series(out_oos)
                per_asset_rows.append(_asset_row(rail_name, sym, oos_pol, s_oos, out_oos, common_dates, rf_common))

                # Ex-post sub-period matched control: uses l_pre on Pre bars, l_post on Post bars (diagnostic)
                ins_pol = f"MatchFixInSample_{pol}"
                ins_sched = np.where((out_t < SPLIT_TS).to_numpy(), max(1.0, l_pre), max(1.0, l_post))
                s_ins, out_ins = simulate_carry_p0_fixed(
                    df,
                    leverage=1.0,
                    spec=spec,
                    tier="low",
                    rebal_hours=24.0,
                    leverage_schedule=ins_sched,
                    pre_fedwire_close_rebal=pre_fed,
                )
                pol_ret.setdefault(ins_pol, {})[sym] = to_daily_returns(out_ins)
                pol_liq.setdefault(ins_pol, {})[sym] = _daily_liq_series(out_ins)
                pol_stn.setdefault(ins_pol, {})[sym] = _daily_short_to_nav_series(out_ins)
                per_asset_rows.append(_asset_row(rail_name, sym, ins_pol, s_ins, out_ins, common_dates, rf_common))

        # Build exact common-date EW5 daily series per policy
        ew5_ret_series: Dict[str, np.ndarray] = {}
        ew5_liq_series: Dict[str, np.ndarray] = {}
        ew5_stn_series: Dict[str, np.ndarray] = {}
        for pol in pol_ret:
            ew5_ret_series[pol] = pd.DataFrame(pol_ret[pol]).loc[common_dates].mean(axis=1).to_numpy(dtype=float)
            ew5_liq_series[pol] = pd.DataFrame(pol_liq[pol]).reindex(common_dates, fill_value=0).sum(axis=1).to_numpy(dtype=float)
            ew5_stn_series[pol] = pd.DataFrame(pol_stn[pol]).reindex(common_dates, fill_value=0.0).mean(axis=1).to_numpy(dtype=float)

        rf_arr = rf_common.to_numpy(dtype=float)
        pt_arr = pt_common.to_numpy(dtype=float)

        for reg_name, mask in regimes:
            n_days = int(mask.sum())
            pt_cagr = _cagr_pct(pt_arr[mask])
            ew5_rows.append({
                "rail": rail_name,
                "regime": reg_name,
                "policy": "Passive_TT_NoTrade",
                "n_days": n_days,
                "Liq_5Assets_Common": 0,
                "AvgShortToNAV": 0.0,
                "EW_AnnRet_pct": round(pt_cagr, 2),
                "Excess_vs_TT_pp": 0.0,
                "EW_ExcessSharpe": float("nan"),
                "EW_MaxDD_pct": 0.0,
                "EW_DailyES95_pct": round(_consistent_es95_loss(pt_arr[mask]), 3),
            })

            pol_order = (
                [f"Fixed_{int(L)}x" for L in fixed_grid]
                + [c[0] for c in vol_configs]
                + [f"MatchFixPreCalib_{c[0]}" for c in vol_configs]
                + [f"MatchFixInSample_{c[0]}" for c in vol_configs]
            )
            for pol in pol_order:
                r_sub = ew5_ret_series[pol][mask]
                l_sub = ew5_liq_series[pol][mask]
                s_sub = ew5_stn_series[pol][mask]
                cagr = _cagr_pct(r_sub)
                sr = _safe_excess_sharpe(r_sub, rf_arr[mask])
                ew5_rows.append({
                    "rail": rail_name,
                    "regime": reg_name,
                    "policy": pol,
                    "n_days": n_days,
                    "Liq_5Assets_Common": int(round(l_sub.sum())),
                    "AvgShortToNAV": round(float(s_sub.mean()), 3),
                    "EW_AnnRet_pct": round(cagr, 2),
                    "Excess_vs_TT_pp": round(cagr - pt_cagr, 2),
                    "EW_ExcessSharpe": round(sr, 2) if np.isfinite(sr) else float("nan"),
                    "EW_MaxDD_pct": round(_mdd_pct(r_sub), 2),
                    "EW_DailyES95_pct": round(_consistent_es95_loss(r_sub), 3),
                })

            # Paired EW5 portfolio bootstrap for each Vol policy vs (MatchFixPreCalib, MatchFixInSample, Fixed_4x)
            for pol, *_ in vol_configs:
                for ctrl_tag, ctrl_pol in [
                    ("MatchFixPreCalib", f"MatchFixPreCalib_{pol}"),
                    ("MatchFixInSample", f"MatchFixInSample_{pol}"),
                    ("Fixed_4x", "Fixed_4x"),
                ]:
                    res = _paired_ew5_bootstrap(
                        ew5_ret_series[pol][mask],
                        ew5_ret_series[ctrl_pol][mask],
                        rf_arr[mask],
                        ew5_liq_series[pol][mask],
                        ew5_liq_series[ctrl_pol][mask],
                        block_len=5,
                        n_boot=2000,
                        seed=42,
                    )
                    ew5_boot_rows.append({
                        "rail": rail_name,
                        "regime": reg_name,
                        "vol_policy": pol,
                        "control": ctrl_tag,
                        "n_days": n_days,
                        **res,
                    })

    df_asset = pd.DataFrame(per_asset_rows)
    df_ew5 = pd.DataFrame(ew5_rows)
    df_boot = pd.DataFrame(ew5_boot_rows)

    df_asset.to_csv(OUT_DIR / "table_vol_only_per_asset_v2.csv", index=False)
    df_ew5.to_csv(OUT_DIR / "table_vol_only_ew5_aligned_v2.csv", index=False)
    df_boot.to_csv(OUT_DIR / "table_vol_only_ew5_bootstrap_v2.csv", index=False)

    manifest = {
        "script": "finda_perp.experiments.carry_vol_only",
        "version": "v2_aligned_oos",
        "pandas_version": pd.__version__,
        "assets": list(panels.keys()),
        "common_start": str(common_dates[0]),
        "common_end": str(common_dates[-1]),
        "common_days": len(common_dates),
        "split_ts": str(SPLIT_TS),
        "rails": [r[0] for r in rails],
        "min_closure_hours_longpre": 12,
        "outputs": [
            "table_vol_only_per_asset_v2.csv",
            "table_vol_only_ew5_aligned_v2.csv",
            "table_vol_only_ew5_bootstrap_v2.csv",
        ],
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== PRIMARY UNCONFOUNDED h=0% RAILS: EW5 ALIGNED (Pre / Post / Post_ExNov24) ===")
    show_pols = [
        "Passive_TT_NoTrade", "Fixed_4x", "VolOnly_k6", "VolCap4_k5", "VolCap4_k6", "VolCap4_k6_LongPre",
        "MatchFixPreCalib_VolCap4_k5", "MatchFixPreCalib_VolCap4_k6", "MatchFixPreCalib_VolCap4_k6_LongPre",
    ]
    sub = df_ew5[
        df_ew5["rail"].isin(["TT_Idle_Ideal", "TT_Idle_Fedwire_RebalOnly", "TT_Idle_Fedwire_Both"])
        & df_ew5["regime"].isin(["Pre_20.10_24.03", "Post_24.03_26.10", "Post_ExNov24"])
        & df_ew5["policy"].isin(show_pols)
    ]
    print(sub.to_string(index=False))

    print("\n=== EW5 PAIRED BLOCK BOOTSTRAP (Vol vs MatchFixPreCalib — Strictly OOS in Post) ===")
    bsub = df_boot[
        (df_boot["control"] == "MatchFixPreCalib")
        & df_boot["rail"].isin(["TT_Idle_Ideal", "TT_Idle_Fedwire_RebalOnly", "TT_Idle_Fedwire_Both"])
        & df_boot["regime"].isin(["Pre_20.10_24.03", "Post_24.03_26.10", "Post_ExNov24"])
    ]
    print(bsub[[
        "rail", "regime", "vol_policy", "Liq_Diff", "Liq_p_lt0",
        "CAGR_Diff_pp", "CAGR_p_gt0", "SR_Diff", "SR_CI_lo", "SR_CI_hi", "SR_p_gt0",
        "ES95_Diff_pp", "ES95_p_lt0",
    ]].to_string(index=False))


def _asset_row(
    rail_name: str,
    sym: str,
    pol: str,
    s: dict,
    out: pd.DataFrame,
    common_dates: pd.DatetimeIndex,
    rf_common: pd.Series,
) -> dict:
    rd = to_daily_returns(out).reindex(common_dates).dropna()
    rf_a = rf_common.reindex(rd.index).to_numpy(dtype=float)
    ld = _daily_liq_series(out).reindex(rd.index, fill_value=0)
    pre_m = rd.index < SPLIT_TS
    post_m = rd.index >= SPLIT_TS
    return {
        "rail": rail_name,
        "symbol": sym,
        "policy": pol,
        "AvgActiveLev_Full": s["AvgActiveLeverage"],
        "AvgShortToNAV_Active": s["AvgShortNotionalToNAV"],
        "Full_Liq_Common": int(ld.sum()),
        "Pre_Liq_Common": int(ld[pre_m].sum()),
        "Post_Liq_Common": int(ld[post_m].sum()),
        "Pre_AnnRet": round(_cagr_pct(rd[pre_m].to_numpy()), 2),
        "Pre_SR": round(_safe_excess_sharpe(rd[pre_m].to_numpy(), rf_a[pre_m]), 2),
        "Pre_MDD": round(_mdd_pct(rd[pre_m].to_numpy()), 2),
        "Post_AnnRet": round(_cagr_pct(rd[post_m].to_numpy()), 2),
        "Post_SR": round(_safe_excess_sharpe(rd[post_m].to_numpy(), rf_a[post_m]), 2),
        "Post_MDD": round(_mdd_pct(rd[post_m].to_numpy()), 2),
        "Rebalances": s["Rebalances"],
        "RebalDelayedEp": s["RebalDelayedEpisodes"],
        "EntryDelayedEp": s["EntryDelayedEpisodes"],
    }


if __name__ == "__main__":
    run_vol_only_study()
