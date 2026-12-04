"""③ BTC/ETH Carry Experiment Runner: Stage 1 Replication + P0-Fixed Leverage Grid + 2x2 Collateral Decomposition.

Generates reproducible outputs in `results/runs/carry_p0_2x2/`:
  1. `table1_stage1_he_replication.csv`: 2020-01-08..2024-03-11 He et al. (2026) Stage 1 replication
  2. `table2_p0_leverage_grid.csv`: P0-fixed Stage 2 leverage sweep (full, paper, post-paper) + rebalancing sensitivity
  3. `table3_2x2_and_benchmarks.csv`: 2x2 (idle x margin) decomposition + Aave/BFUSD/RWUSD/OES/Fedwire delay + paired tests
  4. `table4_live_2024_2026_aave_overlap.csv`: 2024-12..2026-10 real empirical Aave USDC vs BUIDL/USYC/BFUSD/RWUSD window
  5. `summary_carry_p0_2x2.json`: structured run manifest & key metrics
"""
from __future__ import annotations

import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR
from finda_perp.evaluation import newey_west_tstat, paired_block_bootstrap_diff
from finda_perp.strategies.arb_replication import compute_rho, replicate_he_et_al
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_fixed_path_2x2_attribution,
    default_collateral_suite,
    simulate_carry_p0_fixed,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "results" / "runs" / "carry_p0_2x2"
AAVE_CSV = REPO_ROOT / "data" / "raw" / "rwa" / "aave_core_usdc_daily_2y.csv"

PAPER_START = "2020-01-08 00:00:00+00:00"
PAPER_END = "2024-03-11 23:00:00+00:00"
POST_START = "2024-03-12 00:00:00+00:00"
FULL_END = "2026-10-31 23:00:00+00:00"

LEVERAGE_GRID = [1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0]


def load_crypto_panel(symbol: str) -> pd.DataFrame:
    path = RAW_CRYPTO_DIR / f"{symbol}_hourly_panel_2020-01_2026-10.csv"
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.sort_values("time").reset_index(drop=True)


def load_aave_hourly_series(times: pd.Series) -> np.ndarray:
    """Strictly causal (1-day lagged, ffill-only) realized Aave V3 Core USDC yield from on-chain `liq_index`.

    Uses exact realized daily liquidity-index growth `(liq_index_t / liq_index_{t-1} - 1) * 365`
    rather than instantaneous snapshot `supply_apr` (fixing the 41% snapshot spike caveat from Sol & Astra).
    """
    if not AAVE_CSV.exists():
        return np.full(len(times), np.nan)
    aave = pd.read_csv(AAVE_CSV)
    aave["date"] = pd.to_datetime(aave["date_utc"], utc=True)
    aave = aave.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    liq = pd.to_numeric(aave["liq_index"], errors="coerce")
    dt_days = aave["date"].diff().dt.total_seconds() / 86400.0
    realized_ann = (liq / liq.shift(1) - 1.0) * (365.0 / dt_days.replace(0.0, np.nan))
    # Fallback to realized_24h_supply_apy or supply_apr only for row 0
    fallback = pd.to_numeric(aave.get("realized_24h_supply_apy", aave["supply_apr"]), errors="coerce")
    aave["rate"] = realized_ann.fillna(fallback).clip(lower=0.0, upper=0.50)
    aave = aave.dropna(subset=["date", "rate"]).sort_values("date")
    # Lag by 1 day for strict causality (available_at <= decision_ts)
    aave["available_at"] = aave["date"] + pd.Timedelta(days=1)
    tmp = pd.DataFrame({"time": pd.to_datetime(times, utc=True)})
    merged = pd.merge_asof(
        tmp,
        aave[["available_at", "rate"]].rename(columns={"available_at": "time"}),
        on="time",
        direction="backward",
    )
    return merged["rate"].to_numpy(dtype=float)


def to_daily_returns(curve_df: pd.DataFrame) -> pd.Series:
    s = curve_df.set_index("time")["ret"]
    daily = (1.0 + s).resample("1D").prod() - 1.0
    return daily


def run_stage1_replication(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for sym, df in panels.items():
        sub = df[(df["time"] >= PAPER_START) & (df["time"] <= PAPER_END)].copy()
        sub = sub.dropna(subset=["S_close", "F_close", "dtb3"])
        rep_df = pd.DataFrame(
            {
                "S": sub["S_close"].to_numpy(),
                "F": sub["F_close"].to_numpy(),
                "fr": sub["fr"].to_numpy(),
                "rf": sub["dtb3"].to_numpy(),
                "r": sub["dtb3"].to_numpy(),
            },
            index=sub["time"],
        )
        rep_df["rho"] = compute_rho(rep_df["S"], rep_df["F"], rep_df["r"])
        for tier in ("zero", "low", "medium", "high"):
            summ, _ = replicate_he_et_al(rep_df, tier=tier, long_only=False)
            summ["symbol"] = sym
            rows.append(summ)
    return pd.DataFrame(rows)


def run_p0_leverage_grid(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    suite = default_collateral_suite()
    rows = []
    windows = [
        ("full_2020_2026", PAPER_START, FULL_END),
        ("paper_2020_2024", PAPER_START, PAPER_END),
        ("post_2024_2026", POST_START, FULL_END),
    ]
    for sym, df in panels.items():
        for w_name, t0, t1 in windows:
            sub = df[(df["time"] >= t0) & (df["time"] <= t1)].reset_index(drop=True)
            levs = LEVERAGE_GRID if w_name == "full_2020_2026" else [1.0, 2.0, 3.0, 4.0, 5.0, 10.0]
            for coll_key in ("USDT_0_0", "TT_Full_1_1_Ideal", "TT_IdleOnly_FedwireDelay"):
                spec = suite[coll_key]
                for lev in levs:
                    summ, _ = simulate_carry_p0_fixed(sub, leverage=lev, spec=spec, tier="low", rebal_hours=24.0)
                    summ["symbol"] = sym
                    summ["window"] = w_name
                    summ["coll_key"] = coll_key
                    rows.append(summ)

        # Rebalancing frequency sensitivity on full sample (USDT baseline vs Fedwire delay)
        sub_full = df[(df["time"] >= PAPER_START) & (df["time"] <= FULL_END)].reset_index(drop=True)
        for reb in (8.0, 24.0, 168.0, None):
            for lev in (2.0, 4.0, 5.0, 7.0, 10.0):
                summ, _ = simulate_carry_p0_fixed(
                    sub_full, leverage=lev, spec=suite["USDT_0_0"], tier="low", rebal_hours=reb
                )
                summ["symbol"] = sym
                summ["window"] = "rebal_sens_full"
                summ["coll_key"] = f"USDT_rebal_{reb if reb is not None else 'none'}"
                rows.append(summ)
    return pd.DataFrame(rows)


def run_2x2_and_benchmarks(panels: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    suite = default_collateral_suite()
    # Add pure haircut control (0% idle / 0% margin / h=2%) so 2x2 isolates yield from haircut
    suite_ext = dict(suite)
    suite_ext["ZeroYield_h2_Control"] = CollateralSpec(
        name="Zero-Yield h=2% Control (0% idle / 0% margin / h=2%)",
        idle_yield_mode="zero",
        margin_yield_mode="zero",
        haircut=0.02,
        fee_drag_ann=0.0,
    )
    suite_ext["TT_IdleOnly_h2_Control"] = CollateralSpec(
        name="TT Idle-Only h=2% Control (TT idle / 0% margin / h=2%)",
        idle_yield_mode="tt",
        margin_yield_mode="zero",
        haircut=0.02,
        fee_drag_ann=0.0015,
    )

    main_rows = []
    pair_rows = []
    for sym, df in panels.items():
        sub = df[(df["time"] >= PAPER_START) & (df["time"] <= FULL_END)].reset_index(drop=True)
        aave_arr = load_aave_hourly_series(sub["time"])

        for lev in (1.0, 2.0, 4.0, 7.0, 10.0):
            daily_curves: Dict[str, pd.Series] = {}
            for key, spec in suite_ext.items():
                summ, curve = simulate_carry_p0_fixed(
                    sub, leverage=lev, spec=spec, tier="low", rebal_hours=24.0, aave_ann=aave_arr
                )
                summ["symbol"] = sym
                summ["coll_key"] = key
                main_rows.append(summ)
                daily_curves[key] = to_daily_returns(curve)

            # Paired daily comparisons (Newey-West HAC + Circular Block Bootstrap)
            pairs = [
                ("TT_Full_1_1_Ideal", "USDT_0_0", "Total TT effect vs USDT"),
                ("TT_IdleOnly_1_0", "USDT_0_0", "Idle-only channel vs USDT"),
                ("TT_MarginOnly_0_1", "ZeroYield_h2_Control", "Pure Margin-only channel (matched h=2%)"),
                ("TT_Full_1_1_Ideal", "TT_IdleOnly_h2_Control", "Incremental Margin yield on top of Idle (matched h=2%)"),
                ("TT_Full_1_1_Ideal", "TT_IdleOnly_1_0", "Full TT (h=2%) vs Idle-Only (h=0%) net of haircut"),
                ("OES_BUIDL_Scenario", "RWUSD_Internal", "OES BUIDL (-45bp) vs RWUSD Internal (-25bp)"),
                ("OES_BUIDL_Scenario", "BFUSD_Internal_Base", "OES BUIDL (-45bp) vs BFUSD (2.93% snap)"),
                ("TT_IdleOnly_1_0", "TT_IdleOnly_FedwireDelay", "Instant Rebal vs Fedwire Delay (same TT idle)"),
            ]
            for a_k, b_k, label in pairs:
                da = daily_curves[a_k].to_numpy()
                db = daily_curves[b_k].to_numpy()
                diff_bps = (da - db) * 10000.0
                t_nw, p_nw = newey_west_tstat(diff_bps, lags=5)
                boot = paired_block_bootstrap_diff(da * 365.0 * 100.0, db * 365.0 * 100.0, block_size=5, n_boot=2000, seed=42)
                pair_rows.append({
                    "symbol": sym,
                    "leverage": lev,
                    "comparison": label,
                    "a_key": a_k,
                    "b_key": b_k,
                    "ann_diff_pct": round(boot["mean_diff"], 3),
                    "ci95_low_pct": round(boot["ci_low"], 3),
                    "ci95_high_pct": round(boot["ci_high"], 3),
                    "boot_p_le_zero": round(boot["p_le_zero"], 4),
                    "nw_tstat": round(t_nw, 2) if np.isfinite(t_nw) else float("nan"),
                    "nw_pval": round(p_nw, 6) if np.isfinite(p_nw) else float("nan"),
                })

    return pd.DataFrame(main_rows), pd.DataFrame(pair_rows)


def run_live_2024_2026_aave_window(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Empirical 2024-12-02..2026-10-31 overlap (real Aave liq_index + counterfactual/proxy scenarios + no-trade baseline)."""
    suite = default_collateral_suite()
    rows = []
    t0 = "2024-12-02 00:00:00+00:00"
    for sym, df in panels.items():
        sub = df[(df["time"] >= t0) & (df["time"] <= FULL_END)].reset_index(drop=True)
        aave_arr = load_aave_hourly_series(sub["time"])
        # No-trade passive benchmarks (100% idle cash in TT or Aave)
        years = max(len(sub) / 8760.0, 1e-6)
        r_tt_h = np.maximum(0.0, sub["dtb3"].to_numpy(dtype=float) - 0.0015) / 8760.0
        r_aave_h = np.where(np.isfinite(aave_arr), np.maximum(0.0, aave_arr), 0.0) / 8760.0
        for p_name, r_h in [("Passive_NoTrade_TT_15bp", r_tt_h), ("Passive_NoTrade_Aave_LiqIndex", r_aave_h)]:
            nav_p = float(np.prod(1.0 + r_h))
            ann_p = float((nav_p ** (1.0 / years) - 1.0) * 100.0)
            rows.append({
                "symbol": sym,
                "coll_key": p_name,
                "collateral": p_name,
                "leverage": 0.0,
                "AnnRet_pct": round(ann_p, 2),
                "ExcessSharpe": float("nan"),
                "MaxDD_pct": 0.0,
                "FinalNAV": round(nav_p, 4),
                "Active_pct": 0.0,
                "Liquidations": 0,
                "PnL_IdleYield_pct": round((nav_p - 1.0) * 100.0, 2),
                "PnL_MarginYield_pct": 0.0,
            })
        for lev in (1.0, 3.0, 5.0):
            for key in ("USDT_0_0", "Aave_Idle_USDT_Margin", "TT_IdleOnly_1_0", "TT_Full_1_1_Ideal", "OES_BUIDL_Scenario", "RWUSD_Internal", "BFUSD_Internal_Base", "BFUSD_Internal_Bear0"):
                summ, _ = simulate_carry_p0_fixed(
                    sub, leverage=lev, spec=suite[key], tier="low", rebal_hours=24.0, aave_ann=aave_arr
                )
                summ["symbol"] = sym
                summ["coll_key"] = key
                rows.append(summ)
    return pd.DataFrame(rows)


def run_fixed_path_2x2(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for sym, df in panels.items():
        sub = df[(df["time"] >= PAPER_START) & (df["time"] <= FULL_END)].reset_index(drop=True)
        for lev in (1.0, 2.0, 4.0, 7.0, 10.0):
            r = compute_fixed_path_2x2_attribution(sub, leverage=lev, tier="low", rebal_hours=24.0, haircut=0.02, fee_drag_ann=0.0015)
            r["symbol"] = sym
            rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = {sym: load_crypto_panel(sym) for sym in ("BTCUSDT", "ETHUSDT")}

    t1 = run_stage1_replication(panels)
    t1.to_csv(OUT_DIR / "table1_stage1_he_replication.csv", index=False)
    print("\n=== TABLE 1: Stage 1 He et al. (2026) Replication (2020-01-08..2024-03-11) ===")
    print(t1[["symbol", "tier", "AnnRet_pct", "Sharpe_FullCapital", "Sharpe_ActiveHours", "MaxDD_pct", "Active_pct", "Entries"]].to_string(index=False))

    t2 = run_p0_leverage_grid(panels)
    t2.to_csv(OUT_DIR / "table2_p0_leverage_grid.csv", index=False)
    print("\n=== TABLE 2: P0-Fixed Full Sample (2020-01..2026-10, 24h Rebal) ===")
    sub2 = t2[(t2["window"] == "full_2020_2026") & (t2["coll_key"].isin(["USDT_0_0", "TT_Full_1_1_Ideal", "TT_IdleOnly_FedwireDelay"]))]
    print(sub2[["symbol", "coll_key", "leverage", "AnnRet_pct", "ExcessSharpe", "MaxDD_pct", "Liquidations", "OpenGapLiqs", "RebalDelayedEpisodes", "EntryDelayedEpisodes", "Active_pct"]].to_string(index=False))

    t3, t3_pairs = run_2x2_and_benchmarks(panels)
    t3.to_csv(OUT_DIR / "table3_2x2_and_benchmarks.csv", index=False)
    t3_pairs.to_csv(OUT_DIR / "table3b_paired_tests.csv", index=False)
    t3c = run_fixed_path_2x2(panels)
    t3c.to_csv(OUT_DIR / "table3c_fixed_path_2x2.csv", index=False)
    print("\n=== TABLE 3C: Fixed-Order-Path Exact 2x2 Channel Attribution (Zero Reinvestment Feedback) ===")
    print(t3c[["symbol", "leverage", "FixedPath_IdleYield_pctInit", "FixedPath_MarginYield_pctInit", "Haircut_NotionalDilution_pctInit", "Idle_Share_of_Yield_pct", "Margin_Share_of_Yield_pct", "Ann_IdleYield_pctp", "Ann_MarginYield_pctp"]].to_string(index=False))

    print("\n=== TABLE 3B: Paired Daily Differences (Reinvesting Policy, BTCUSDT, L=1x & 4x) ===")
    sub3b = t3_pairs[(t3_pairs["symbol"] == "BTCUSDT") & (t3_pairs["leverage"].isin([1.0, 4.0]))]
    print(sub3b[["leverage", "comparison", "ann_diff_pct", "ci95_low_pct", "ci95_high_pct", "nw_tstat", "boot_p_le_zero"]].to_string(index=False))

    t4 = run_live_2024_2026_aave_window(panels)
    t4.to_csv(OUT_DIR / "table4_live_2024_2026_aave_overlap.csv", index=False)
    print("\n=== TABLE 4: 2024-12..2026-10 Real Aave liq_index Overlap + No-Trade & Proxy Benchmarks (L=0 & L=3x) ===")
    sub4 = t4[t4["leverage"].isin([0.0, 3.0])]
    print(sub4[["symbol", "coll_key", "leverage", "AnnRet_pct", "ExcessSharpe", "MaxDD_pct", "Liquidations", "PnL_IdleYield_pct", "PnL_MarginYield_pct"]].to_string(index=False))

    manifest = {
        "experiment": "carry_p0_2x2",
        "assumptions": (
            "Fixed MMR=0.5%, isolated margin forfeiture (unpledged haircut reserve retained), "
            "fee tiers (low/medium/high), causal next-bar-open fills & post-liquidation spot unwind, "
            "open-gap liquidation checked before funding & orders on all bars, "
            "pre-2024 tokenized treasury uses counterfactual DTB3 - fee_drag, "
            "OES terms (h=2%, custody 25bp) & pre-launch RWUSD/BFUSD rates are scenario proxies."
        ),
        "outputs": [
            "table1_stage1_he_replication.csv",
            "table2_p0_leverage_grid.csv",
            "table3_2x2_and_benchmarks.csv",
            "table3b_paired_tests.csv",
            "table3c_fixed_path_2x2.csv",
            "table4_live_2024_2026_aave_overlap.csv",
        ],
    }
    (OUT_DIR / "summary_carry_p0_2x2.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved all #1 Carry P0 & 2x2 results to {OUT_DIR}")


if __name__ == "__main__":
    main()
