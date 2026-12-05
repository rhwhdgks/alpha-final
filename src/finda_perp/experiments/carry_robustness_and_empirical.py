"""Paper-Grade Statistical & Multi-Asset Robustness Companion for ③ Carry.

Addresses the 3 actionable journal-referee checks without diluting research focus:
  1. Paired significance tests (`McNemar` + 5-day circular block bootstrap) for Official Fedwire
     delay liquidation amplification across high leverage (`L = 4x..15x`) on BTC, ETH, XRP, DOGE, SOL
     and 5-asset pooled panel.
  2. Real empirical 2026 on-chain RWA APY comparison (`BUIDL_eth`, `USYC_bsc`, `USTB_eth` from
     `defillama_rwa_yields_daily.csv` + on-chain `Aave liq_index`, strictly D+1 lagged) with paired
     bootstrap & Newey-West HAC p-values under both `low` and `zero` (active market-maker) fee tiers.
  3. 5-asset cross-crypto robustness (`BTC, ETH, XRP, DOGE, SOL`) for exact fixed-path 2×2 idle share
     and Fedwire liquidation asymmetry.

Outputs written to `results/runs/carry_p0_2x2/`.
"""
from __future__ import annotations

import datetime
import json
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR
from finda_perp.evaluation import newey_west_tstat, paired_block_bootstrap_diff, shortfall_mcnemar_fisher
from finda_perp.experiments.carry_p0_2x2 import FULL_END, PAPER_START, load_aave_hourly_series, to_daily_returns
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_fixed_path_2x2_attribution,
    default_collateral_suite,
    simulate_carry_p0_fixed,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "results" / "runs" / "carry_p0_2x2"
RWA_YIELD_CSV = REPO_ROOT / "data" / "raw" / "rwa" / "defillama_rwa_yields_daily.csv"

ASSET_SPECS = [
    ("BTCUSDT", "BTCUSDT_hourly_panel_2020-01_2026-10.csv", PAPER_START),
    ("ETHUSDT", "ETHUSDT_hourly_panel_2020-01_2026-10.csv", PAPER_START),
    ("XRPUSDT", "XRPUSDT_hourly_panel_2020-02_2026-10.csv", "2020-02-01 00:00:00+00:00"),
    ("DOGEUSDT", "DOGEUSDT_hourly_panel_2020-08_2026-10.csv", "2020-08-01 00:00:00+00:00"),
    ("SOLUSDT", "SOLUSDT_hourly_panel_2020-10_2026-10.csv", "2020-10-01 00:00:00+00:00"),
]


def load_asset_panels() -> Dict[str, pd.DataFrame]:
    panels: Dict[str, pd.DataFrame] = {}
    for sym, fname, t0 in ASSET_SPECS:
        p = RAW_CRYPTO_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df[(df["time"] >= t0) & (df["time"] <= FULL_END)].sort_values("time").reset_index(drop=True)
        panels[sym] = df
    return panels


def load_empirical_rwa_hourly(pool_label: str, times: pd.Series) -> np.ndarray:
    """Strictly causal (D+1 lagged, ffill-only) empirical DefiLlama RWA APY (decimal) aligned to UTC hourly timestamps."""
    rwa = pd.read_csv(RWA_YIELD_CSV)
    sub = rwa[rwa["pool_label"] == pool_label].copy()
    sub["date"] = pd.to_datetime(sub["date_utc"], utc=True).astype("datetime64[ns, UTC]")
    sub["rate"] = pd.to_numeric(sub["apy_pct"], errors="coerce") / 100.0
    sub = sub.dropna(subset=["date", "rate"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
    sub["available_at"] = (sub["date"] + datetime.timedelta(days=1)).astype("datetime64[ns, UTC]")
    tmp = pd.DataFrame({"time": pd.to_datetime(times, utc=True).astype("datetime64[ns, UTC]")})
    merged = pd.merge_asof(
        tmp,
        sub[["available_at", "rate"]].rename(columns={"available_at": "time"}),
        on="time",
        direction="backward",
    )
    return merged["rate"].to_numpy(dtype=float)


def run_fedwire_liquidation_tests(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Table 2B: Paired McNemar + 5-day block bootstrap on Fedwire delay liquidation amplification."""
    suite = default_collateral_suite()
    sp_inst = suite["TT_IdleOnly_1_0"]
    sp_fed = suite["TT_IdleOnly_FedwireDelay"]

    rows: List[dict] = []
    # Keep per-leverage pooled arrays across all 5 assets (stacked by asset-date)
    pooled_store: Dict[float, Dict[str, List[np.ndarray]]] = {
        L: {"bin_inst": [], "bin_fed": [], "cnt_inst": [], "cnt_fed": [], "ret_inst": [], "ret_fed": []}
        for L in (4.0, 5.0, 7.0, 10.0, 15.0)
    }

    for sym, df in panels.items():
        for L in (4.0, 5.0, 7.0, 10.0, 15.0):
            s_i, c_i = simulate_carry_p0_fixed(df, leverage=L, spec=sp_inst, tier="low", rebal_hours=24.0)
            s_f, c_f = simulate_carry_p0_fixed(df, leverage=L, spec=sp_fed, tier="low", rebal_hours=24.0)

            d_cnt_i = c_i.set_index("time")["liquidated"].astype(int).resample("1D").sum().to_numpy()
            d_cnt_f = c_f.set_index("time")["liquidated"].astype(int).resample("1D").sum().to_numpy()
            d_bin_i = d_cnt_i > 0
            d_bin_f = d_cnt_f > 0
            d_ret_i = to_daily_returns(c_i).to_numpy()
            d_ret_f = to_daily_returns(c_f).to_numpy()

            pooled_store[L]["bin_inst"].append(d_bin_i)
            pooled_store[L]["bin_fed"].append(d_bin_f)
            pooled_store[L]["cnt_inst"].append(d_cnt_i)
            pooled_store[L]["cnt_fed"].append(d_cnt_f)
            pooled_store[L]["ret_inst"].append(d_ret_i)
            pooled_store[L]["ret_fed"].append(d_ret_f)

            # McNemar on daily binary liquidation (baseline = Fedwire, policy = Instant, so discordant_improved = Fedwire liq & Instant safe)
            mc = shortfall_mcnemar_fisher(d_bin_f, d_bin_i)
            # Block bootstrap on total liquidation count increase: sum(cnt_fed - cnt_inst) scaled to per-year
            boot_cnt = paired_block_bootstrap_diff(d_cnt_f * 365.0, d_cnt_i * 365.0, block_size=5, n_boot=2000, seed=42)
            # Block bootstrap on daily return drag (Instant - Fedwire, annualized %)
            boot_ret = paired_block_bootstrap_diff(d_ret_i * 365.0 * 100.0, d_ret_f * 365.0 * 100.0, block_size=5, n_boot=2000, seed=42)
            nw_t_r, nw_p_r = newey_west_tstat((d_ret_i - d_ret_f) * 10000.0, lags=5)

            rows.append({
                "symbol": sym,
                "leverage": L,
                "n_days": len(d_cnt_i),
                "Liq_Instant": int(s_i["Liquidations"]),
                "Liq_Fedwire": int(s_f["Liquidations"]),
                "Liq_Diff_Fed_minus_Inst": int(s_f["Liquidations"] - s_i["Liquidations"]),
                "LiqDays_Fed_Only": int(mc["discordant_improved"]),
                "LiqDays_Inst_Only": int(mc["discordant_worsened"]),
                "McNemar_p": round(mc["p_mcnemar"], 5),
                "Boot_LiqPerYr_Diff": round(boot_cnt["mean_diff"], 2),
                "Boot_Liq_p_le0": round(boot_cnt["p_le_zero"], 4),
                "RetDrag_Inst_minus_Fed_ann_pct": round(boot_ret["mean_diff"], 3),
                "RetDrag_NW_t": round(nw_t_r, 2) if np.isfinite(nw_t_r) else float("nan"),
                "RetDrag_Boot_p_le0": round(boot_ret["p_le_zero"], 4),
            })

    # 5-Asset Pooled rows (testing system-wide liquidation amplification across crypto market)
    for L in (4.0, 5.0, 7.0, 10.0, 15.0):
        bi = np.concatenate(pooled_store[L]["bin_inst"])
        bf = np.concatenate(pooled_store[L]["bin_fed"])
        ci = np.concatenate(pooled_store[L]["cnt_inst"])
        cf = np.concatenate(pooled_store[L]["cnt_fed"])
        ri = np.concatenate(pooled_store[L]["ret_inst"])
        rf = np.concatenate(pooled_store[L]["ret_fed"])
        mc = shortfall_mcnemar_fisher(bf, bi)
        boot_cnt = paired_block_bootstrap_diff(cf * 365.0, ci * 365.0, block_size=5, n_boot=2000, seed=42)
        boot_ret = paired_block_bootstrap_diff(ri * 365.0 * 100.0, rf * 365.0 * 100.0, block_size=5, n_boot=2000, seed=42)
        nw_t_r, _ = newey_west_tstat((ri - rf) * 10000.0, lags=5)
        rows.append({
            "symbol": "POOLED_5ASSETS",
            "leverage": L,
            "n_days": len(ci),
            "Liq_Instant": int(ci.sum()),
            "Liq_Fedwire": int(cf.sum()),
            "Liq_Diff_Fed_minus_Inst": int(cf.sum() - ci.sum()),
            "LiqDays_Fed_Only": int(mc["discordant_improved"]),
            "LiqDays_Inst_Only": int(mc["discordant_worsened"]),
            "McNemar_p": round(mc["p_mcnemar"], 5),
            "Boot_LiqPerYr_Diff": round(boot_cnt["mean_diff"], 2),
            "Boot_Liq_p_le0": round(boot_cnt["p_le_zero"], 4),
            "RetDrag_Inst_minus_Fed_ann_pct": round(boot_ret["mean_diff"], 3),
            "RetDrag_NW_t": round(nw_t_r, 2) if np.isfinite(nw_t_r) else float("nan"),
            "RetDrag_Boot_p_le0": round(boot_ret["p_le_zero"], 4),
        })

    return pd.DataFrame(rows)


def run_empirical_rwa_and_aave_paired(panels: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Table 4B & 4C: Real empirical 2026 on-chain RWA APYs (BUIDL/USYC/USTB) + Aave liq_index with paired tests."""
    suite = default_collateral_suite()
    perf_rows: List[dict] = []
    pair_rows: List[dict] = []

    # 1. Window A: 2024-12-02 .. 2026-10-31 (699 days, real Aave liq_index overlap) at low & zero tiers
    t0_a = "2024-12-02 00:00:00+00:00"
    for sym in ("BTCUSDT", "ETHUSDT"):
        sub = panels[sym][(panels[sym]["time"] >= t0_a) & (panels[sym]["time"] <= FULL_END)].reset_index(drop=True)
        aave_arr = load_aave_hourly_series(sub["time"])
        for tier in ("low", "zero"):
            d_curves: Dict[str, np.ndarray] = {}
            for key in ("USDT_0_0", "Aave_Idle_USDT_Margin", "TT_IdleOnly_1_0", "TT_Full_1_1_Ideal", "OES_BUIDL_Scenario", "RWUSD_Internal", "BFUSD_Internal_Base"):
                summ, curve = simulate_carry_p0_fixed(sub, leverage=3.0, spec=suite[key], tier=tier, rebal_hours=24.0, aave_ann=aave_arr)
                d_curves[key] = to_daily_returns(curve).to_numpy()
                perf_rows.append({"window": "2024-12_2026-10_AaveOverlap", "symbol": sym, "tier": tier, "coll_key": key, **summ})

            for a_k, b_k, lbl in [
                ("Aave_Idle_USDT_Margin", "TT_Full_1_1_Ideal", "Real Aave Idle vs TT Full (-15bp)"),
                ("Aave_Idle_USDT_Margin", "OES_BUIDL_Scenario", "Real Aave Idle vs OES BUIDL (-45bp)"),
                ("TT_Full_1_1_Ideal", "BFUSD_Internal_Base", "TT Full (-15bp) vs BFUSD (2.93% snap)"),
                ("OES_BUIDL_Scenario", "RWUSD_Internal", "OES BUIDL (-45bp) vs RWUSD Proxy (-25bp)"),
            ]:
                da, db = d_curves[a_k], d_curves[b_k]
                t_nw, p_nw = newey_west_tstat((da - db) * 10000.0, lags=5)
                bt = paired_block_bootstrap_diff(da * 365.0 * 100.0, db * 365.0 * 100.0, block_size=5, n_boot=2000, seed=42)
                pair_rows.append({
                    "window": "2024-12_2026-10_AaveOverlap",
                    "symbol": sym,
                    "tier": tier,
                    "comparison": lbl,
                    "ann_diff_pct": round(bt["mean_diff"], 3),
                    "ci95_low": round(bt["ci_low"], 3),
                    "ci95_high": round(bt["ci_high"], 3),
                    "nw_t": round(t_nw, 2) if np.isfinite(t_nw) else float("nan"),
                    "nw_p": round(p_nw, 6) if np.isfinite(p_nw) else float("nan"),
                    "boot_p_le0": round(bt["p_le_zero"], 4),
                })

    # 2. Window B: 2026-04-04 .. 2026-10-31 (211 days, 100% REAL OBSERVED ON-CHAIN BUIDL/USYC/USTB + Aave!)
    t0_b = "2026-04-04 00:00:00+00:00"
    for sym in ("BTCUSDT", "ETHUSDT"):
        sub = panels[sym][(panels[sym]["time"] >= t0_b) & (panels[sym]["time"] <= FULL_END)].reset_index(drop=True)
        aave_arr = load_aave_hourly_series(sub["time"])
        buidl_arr = load_empirical_rwa_hourly("BUIDL_eth", sub["time"])
        usyc_arr = load_empirical_rwa_hourly("USYC_bsc", sub["time"])
        ustb_arr = load_empirical_rwa_hourly("USTB_eth", sub["time"])

        emp_specs = [
            ("USDT_0_0", suite["USDT_0_0"], None, None),
            ("Emp_Aave_USDC_Idle", CollateralSpec("Empirical Aave USDC Idle", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0), aave_arr, None),
            ("Emp_BUIDL_IdleOnly", CollateralSpec("Empirical BUIDL Idle-Only", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0), buidl_arr, None),
            ("Emp_BUIDL_OES_25bpCust", CollateralSpec("Empirical BUIDL OES (h=2%, -25bp cust)", "empirical", "empirical", haircut=0.02, fee_drag_ann=0.0025), buidl_arr, buidl_arr),
            ("Emp_USYC_IdleOnly", CollateralSpec("Empirical USYC Idle-Only", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0), usyc_arr, None),
            ("Emp_USTB_IdleOnly", CollateralSpec("Empirical USTB Idle-Only", "empirical", "zero", haircut=0.0, fee_drag_ann=0.0), ustb_arr, None),
            ("BFUSD_293bp_Snap", suite["BFUSD_Internal_Base"], None, None),
        ]
        for tier in ("low", "zero"):
            d_curves = {}
            for key, sp, ci, cm in emp_specs:
                summ, curve = simulate_carry_p0_fixed(
                    sub, leverage=3.0, spec=sp, tier=tier, rebal_hours=24.0,
                    custom_idle_ann=ci, custom_margin_ann=cm,
                )
                d_curves[key] = to_daily_returns(curve).to_numpy()
                perf_rows.append({"window": "2026-04_2026-10_RealRWA", "symbol": sym, "tier": tier, "coll_key": key, **summ})

            for a_k, b_k, lbl in [
                ("Emp_BUIDL_IdleOnly", "USDT_0_0", "Real BUIDL Idle vs USDT(0%)"),
                ("Emp_BUIDL_IdleOnly", "Emp_USYC_IdleOnly", "Real BUIDL vs Real USYC"),
                ("Emp_BUIDL_IdleOnly", "Emp_USTB_IdleOnly", "Real BUIDL vs Real USTB"),
                ("Emp_BUIDL_IdleOnly", "Emp_Aave_USDC_Idle", "Real BUIDL vs Real Aave USDC"),
                ("Emp_BUIDL_OES_25bpCust", "Emp_BUIDL_IdleOnly", "Real BUIDL OES (-25bp) vs BUIDL Idle-Only"),
                ("Emp_BUIDL_IdleOnly", "BFUSD_293bp_Snap", "Real BUIDL vs BFUSD (2.93% snap)"),
            ]:
                da, db = d_curves[a_k], d_curves[b_k]
                t_nw, p_nw = newey_west_tstat((da - db) * 10000.0, lags=5)
                bt = paired_block_bootstrap_diff(da * 365.0 * 100.0, db * 365.0 * 100.0, block_size=5, n_boot=2000, seed=42)
                pair_rows.append({
                    "window": "2026-04_2026-10_RealRWA",
                    "symbol": sym,
                    "tier": tier,
                    "comparison": lbl,
                    "ann_diff_pct": round(bt["mean_diff"], 3),
                    "ci95_low": round(bt["ci_low"], 3),
                    "ci95_high": round(bt["ci_high"], 3),
                    "nw_t": round(t_nw, 2) if np.isfinite(t_nw) else float("nan"),
                    "nw_p": round(p_nw, 6) if np.isfinite(p_nw) else float("nan"),
                    "boot_p_le0": round(bt["p_le_zero"], 4),
                })

    return pd.DataFrame(perf_rows), pd.DataFrame(pair_rows)


def run_multi_asset_robustness(panels: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Table 5: 5-Asset Cross-Crypto Robustness (BTC, ETH, XRP, DOGE, SOL)."""
    suite = default_collateral_suite()
    rows: List[dict] = []
    for sym, df in panels.items():
        # Full-history check at L=1x, 4x, 7x, 10x
        for L in (1.0, 4.0, 7.0, 10.0):
            attr = compute_fixed_path_2x2_attribution(df, leverage=L, tier="low", rebal_hours=24.0, haircut=0.02, fee_drag_ann=0.0015)
            s_u, _ = simulate_carry_p0_fixed(df, leverage=L, spec=suite["USDT_0_0"], tier="low", rebal_hours=24.0)
            s_t, _ = simulate_carry_p0_fixed(df, leverage=L, spec=suite["TT_Full_1_1_Ideal"], tier="low", rebal_hours=24.0)
            s_f, _ = simulate_carry_p0_fixed(df, leverage=L, spec=suite["TT_IdleOnly_FedwireDelay"], tier="low", rebal_hours=24.0)
            rows.append({
                "symbol": sym,
                "window": f"full_{str(df['time'].min().date())}_{str(df['time'].max().date())}",
                "leverage": L,
                "Active_pct": s_u["Active_pct"],
                "FixedPath_IdleShare_pct": attr["Idle_Share_of_Yield_pct"],
                "FixedPath_MarginShare_pct": attr["Margin_Share_of_Yield_pct"],
                "USDT_AnnRet": s_u["AnnRet_pct"],
                "USDT_Sharpe": s_u["ExcessSharpe"],
                "TT_Full_AnnRet": s_t["AnnRet_pct"],
                "TT_Full_Sharpe": s_t["ExcessSharpe"],
                "Liq_Instant": s_t["Liquidations"],
                "Liq_FedwireDelay": s_f["Liquidations"],
            })

        # Post-paper 2024-03-12..2026-10-31 active_pct check (shows altcoin carry opportunity vs BTC/ETH)
        sub_p = df[df["time"] >= "2024-03-12 00:00:00+00:00"].reset_index(drop=True)
        for tier in ("low", "zero"):
            s_u, _ = simulate_carry_p0_fixed(sub_p, leverage=3.0, spec=suite["USDT_0_0"], tier=tier, rebal_hours=24.0)
            s_t, _ = simulate_carry_p0_fixed(sub_p, leverage=3.0, spec=suite["TT_Full_1_1_Ideal"], tier=tier, rebal_hours=24.0)
            attr = compute_fixed_path_2x2_attribution(sub_p, leverage=3.0, tier=tier, rebal_hours=24.0, haircut=0.02, fee_drag_ann=0.0015)
            rows.append({
                "symbol": sym,
                "window": f"post_2024_03_{tier}",
                "leverage": 3.0,
                "Active_pct": s_u["Active_pct"],
                "FixedPath_IdleShare_pct": attr["Idle_Share_of_Yield_pct"],
                "FixedPath_MarginShare_pct": attr["Margin_Share_of_Yield_pct"],
                "USDT_AnnRet": s_u["AnnRet_pct"],
                "USDT_Sharpe": s_u["ExcessSharpe"],
                "TT_Full_AnnRet": s_t["AnnRet_pct"],
                "TT_Full_Sharpe": s_t["ExcessSharpe"],
                "Liq_Instant": s_t["Liquidations"],
                "Liq_FedwireDelay": -1,
            })

    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_asset_panels()
    print(f"Loaded {len(panels)} crypto carry panels: {list(panels.keys())}")

    t2b = run_fedwire_liquidation_tests(panels)
    t2b.to_csv(OUT_DIR / "table2b_fedwire_liquidation_tests.csv", index=False)
    print("\n=== TABLE 2B: Paired Fedwire Delay Liquidation Tests (BTC, ETH, Altcoins & 5-Asset Pooled) ===")
    print(t2b[t2b["symbol"].isin(["BTCUSDT", "ETHUSDT", "POOLED_5ASSETS"])][
        ["symbol", "leverage", "Liq_Instant", "Liq_Fedwire", "Liq_Diff_Fed_minus_Inst", "LiqDays_Fed_Only", "LiqDays_Inst_Only", "McNemar_p", "Boot_Liq_p_le0", "RetDrag_Inst_minus_Fed_ann_pct", "RetDrag_NW_t"]
    ].to_string(index=False))

    t4_perf, t4_pairs = run_empirical_rwa_and_aave_paired(panels)
    t4_perf.to_csv(OUT_DIR / "table4b_real_rwa_and_aave_perf.csv", index=False)
    t4_pairs.to_csv(OUT_DIR / "table4c_real_rwa_and_aave_paired.csv", index=False)
    print("\n=== TABLE 4B: 2026-04..2026-10 100% Real On-Chain RWA APY Window (BTCUSDT, L=3x, low vs zero tier) ===")
    sub4b = t4_perf[(t4_perf["window"] == "2026-04_2026-10_RealRWA") & (t4_perf["symbol"] == "BTCUSDT")]
    print(sub4b[["tier", "coll_key", "AnnRet_pct", "ExcessSharpe", "Active_pct", "PnL_IdleYield_pct", "PnL_MarginYield_pct"]].to_string(index=False))
    print("\n=== TABLE 4C: Paired Statistical Tests on Real Aave & Real 2026 RWA Windows (BTCUSDT) ===")
    sub4c = t4_pairs[t4_pairs["symbol"] == "BTCUSDT"]
    print(sub4c[["window", "tier", "comparison", "ann_diff_pct", "ci95_low", "ci95_high", "nw_t", "boot_p_le0"]].to_string(index=False))

    t5 = run_multi_asset_robustness(panels)
    t5.to_csv(OUT_DIR / "table5_multi_asset_robustness.csv", index=False)
    print("\n=== TABLE 5: 5-Asset Cross-Crypto Robustness (BTC, ETH, XRP, DOGE, SOL) ===")
    print(t5[t5["leverage"].isin([1.0, 4.0, 10.0]) | t5["window"].str.startswith("post_")].to_string(index=False))

    print(f"\nSaved all paper-grade robustness tables to {OUT_DIR}")


if __name__ == "__main__":
    main()
