"""Dynamic Exchange Cash Buffer Frontier & Spot-Unwind Latency Sensitivity for ③ Crypto Carry.

Complements `carry_vol_only.py` with two core institutional collateral & execution studies on the
exact same 5-asset common panel (`BTC, ETH, XRP, DOGE, SOL`, `2020-10-01 ~ 2026-10-31`, `h=0%`):
  1. Exchange Cash Liquidity Buffer Frontier (`Static 0%, 2%, 5%, 10%` vs deterministic Fedwire
     weekend `DynBuf 5%, 10%` vs `SameExchange` internal spot-proceeds top-up) across `Fixed_4x`,
     `Fixed_5x`, `VolCap4_k5`, and `VolCap4_k6`, with exact EW5 paired 5-day circular block bootstrap.
  2. Liquidation Event Ledger & Spot-Unwind Latency Sensitivity (`next_bar_open` conservative 1h delay
     vs `barrier_synced` contemporaneous OCO unwind bounded strictly in `[S_low, S_high]`), isolating
     how much of altcoin liquidation MDD (e.g., 2021 XRP pump-and-dump wicks) stems from 1h unwind
     latency vs margin forfeiture.

Outputs written to `results/runs/carry_dynamic_suite/`.
"""
from __future__ import annotations

import json
import math
import pathlib
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from finda_perp.experiments.carry_p0_2x2 import to_daily_returns
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.carry_vol_only import (
    NOV24_END,
    NOV24_START,
    SPLIT_TS,
    _cagr_pct,
    _consistent_es95_loss,
    _daily_liq_series,
    _mdd_pct,
    _paired_ew5_bootstrap,
    _safe_excess_sharpe,
)
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    build_dynamic_buffer_schedule,
    compute_vol_only_leverage_schedule,
    default_collateral_suite,
    simulate_carry_p0_fixed,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT_DIR = REPO_ROOT / "results" / "runs" / "carry_dynamic_suite"


def run_dynamic_buffer_and_unwind_study() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    panels = load_asset_panels()
    expected_syms = {"BTCUSDT", "ETHUSDT", "XRPUSDT", "DOGEUSDT", "SOLUSDT"}
    if set(panels.keys()) != expected_syms:
        raise RuntimeError(f"Expected all 5 crypto panels {sorted(expected_syms)}, got {sorted(panels.keys())}")

    suite = default_collateral_suite()

    # Exact common 5-asset daily index & aligned RF / Passive TT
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
    rf_arr = pd.DataFrame(daily_rf_map).loc[common_dates].mean(axis=1).to_numpy(dtype=float)
    pt_arr = pd.DataFrame(daily_pt_map).loc[common_dates].mean(axis=1).to_numpy(dtype=float)

    regimes: List[Tuple[str, np.ndarray]] = [
        ("Full_20.10_26.10", np.ones(len(common_dates), dtype=bool)),
        ("Pre_20.10_24.03", (common_dates < SPLIT_TS)),
        ("Post_24.03_26.10", (common_dates >= SPLIT_TS)),
        ("Post_ExNov24", (common_dates >= SPLIT_TS) & (~((common_dates >= NOV24_START) & (common_dates <= NOV24_END)))),
    ]

    # Pre-build per-asset VolCap4 schedules & DynBuf schedules
    vol_scheds: Dict[Tuple[str, str], np.ndarray] = {}
    dynbuf_scheds: Dict[Tuple[str, float], np.ndarray] = {}
    for sym, df in panels.items():
        vol_scheds[(sym, "VolCap4_k5")] = compute_vol_only_leverage_schedule(df, k_sigma=5.0, mmr=0.005, l_min=1.0, l_max=4.0)
        vol_scheds[(sym, "VolCap4_k6")] = compute_vol_only_leverage_schedule(df, k_sigma=6.0, mmr=0.005, l_min=1.0, l_max=4.0)
        vol_scheds[(sym, "VolCap4_k6_LongPre")] = compute_vol_only_leverage_schedule(
            df, k_sigma=6.0, mmr=0.005, l_min=1.0, l_max=4.0, weekend_horizon_mult=math.sqrt(2.1), min_closure_hours=12
        )
        for wb in (0.05, 0.10):
            dynbuf_scheds[(sym, wb)] = build_dynamic_buffer_schedule(df["time"], base_buffer=0.0, weekend_buffer=wb, min_closure_hours=12)

    # =========================================================================
    # PART 1: Exchange Cash Liquidity Buffer Frontier (h=0% Fedwire RebalOnly & Both)
    # =========================================================================
    buf_rails: List[Tuple[str, CollateralSpec]] = [
        ("Fedwire_RebalOnly", suite["TT_IdleOnly_FedwireRebalOnly"]),
        ("Fedwire_Both", suite["TT_IdleOnly_FedwireDelay"]),
    ]
    lev_policies = [
        ("Fixed_4x", 4.0, None),
        ("Fixed_5x", 5.0, None),
        ("VolCap4_k5", 1.0, "VolCap4_k5"),
        ("VolCap4_k6", 1.0, "VolCap4_k6"),
    ]
    # (buf_name, static_buf, dyn_wknd_buf, allow_spot_topup, force_two_bucket)
    # Buf_0pct_TwoBucket shares the EXACT two-bucket cash/weekend rule as Static & DynBuf (unconfounded control)
    buf_configs = [
        ("Buf_0pct_TwoBucket", 0.0, None, False, True),
        ("Static_2pct", 0.02, None, False, True),
        ("Static_5pct", 0.05, None, False, True),
        ("Static_10pct", 0.10, None, False, True),
        ("DynBuf_5pct", 0.0, 0.05, False, True),
        ("DynBuf_10pct", 0.0, 0.10, False, True),
        ("SameEx_SpotTopup", 0.0, None, True, True),
    ]

    buf_ew5_rows: List[dict] = []
    buf_boot_rows: List[dict] = []

    for rail_name, spec in buf_rails:
        print(f"[carry_dynamic_suite] Part 1 Buffer Frontier (same-rule two-bucket): {rail_name}...", flush=True)
        for lev_name, fixed_l, sched_key in lev_policies:
            ew_ret: Dict[str, np.ndarray] = {}
            ew_liq: Dict[str, np.ndarray] = {}
            ew_exbuf: Dict[str, np.ndarray] = {}
            ew_resc: Dict[str, np.ndarray] = {}
            ew_rdel: Dict[str, np.ndarray] = {}

            for bname, s_buf, d_buf, allow_spot, f_tb in buf_configs:
                r_map: Dict[str, pd.Series] = {}
                l_map: Dict[str, pd.Series] = {}
                eb_map: Dict[str, pd.Series] = {}
                rc_map: Dict[str, pd.Series] = {}
                rd_map: Dict[str, pd.Series] = {}
                for sym, df in panels.items():
                    l_sched = vol_scheds[(sym, sched_key)] if sched_key is not None else None
                    b_sched = dynbuf_scheds[(sym, d_buf)] if d_buf is not None else None
                    s, out = simulate_carry_p0_fixed(
                        df,
                        leverage=fixed_l,
                        spec=spec,
                        tier="low",
                        rebal_hours=24.0,
                        leverage_schedule=l_sched,
                        exchange_buffer_target=s_buf,
                        exchange_buffer_schedule=b_sched,
                        allow_spot_proceeds_for_topup=allow_spot,
                        force_two_bucket=f_tb,
                    )
                    r_map[sym] = to_daily_returns(out)
                    l_map[sym] = _daily_liq_series(out)
                    tmp_op = out[["time", "ex_cash_bal", "nav", "buf_rescue", "rebal_delay_start"]].copy()
                    tmp_op["date"] = pd.to_datetime(tmp_op["time"], utc=True).dt.floor("D")
                    tmp_op["ex_share"] = (tmp_op["ex_cash_bal"] / np.maximum(tmp_op["nav"], 1e-12)) * 100.0
                    eb_map[sym] = tmp_op.groupby("date")["ex_share"].mean()
                    rc_map[sym] = tmp_op.groupby("date")["buf_rescue"].sum().astype(int)
                    rd_map[sym] = tmp_op.groupby("date")["rebal_delay_start"].sum().astype(int)

                ew_ret[bname] = pd.DataFrame(r_map).loc[common_dates].mean(axis=1).to_numpy(dtype=float)
                ew_liq[bname] = pd.DataFrame(l_map).reindex(common_dates, fill_value=0).sum(axis=1).to_numpy(dtype=float)
                ew_exbuf[bname] = pd.DataFrame(eb_map).reindex(common_dates).mean(axis=1).to_numpy(dtype=float)
                ew_resc[bname] = pd.DataFrame(rc_map).reindex(common_dates, fill_value=0).sum(axis=1).to_numpy(dtype=float)
                ew_rdel[bname] = pd.DataFrame(rd_map).reindex(common_dates, fill_value=0).sum(axis=1).to_numpy(dtype=float)

            for reg_name, mask in regimes:
                n_days = int(mask.sum())
                pt_cagr = _cagr_pct(pt_arr[mask])
                for bname, *_ in buf_configs:
                    r_sub = ew_ret[bname][mask]
                    l_sub = ew_liq[bname][mask]
                    cagr = _cagr_pct(r_sub)
                    sr = _safe_excess_sharpe(r_sub, rf_arr[mask])
                    buf_ew5_rows.append({
                        "rail": rail_name,
                        "lev_policy": lev_name,
                        "regime": reg_name,
                        "buffer_policy": bname,
                        "n_days": n_days,
                        "AvgExCashBuf_pct": round(float(np.nanmean(ew_exbuf[bname][mask])), 2),
                        "BufferRescues_5A": int(round(ew_resc[bname][mask].sum())),
                        "RebalDelayEp_5A": int(round(ew_rdel[bname][mask].sum())),
                        "Liq_5Assets_Common": int(round(l_sub.sum())),
                        "EW_AnnRet_pct": round(cagr, 2),
                        "Excess_vs_TT_pp": round(cagr - pt_cagr, 2),
                        "EW_ExcessSharpe": round(sr, 2) if np.isfinite(sr) else float("nan"),
                        "EW_MaxDD_pct": round(_mdd_pct(r_sub), 2),
                        "EW_DailyES95_pct": round(_consistent_es95_loss(r_sub), 3),
                    })
                    if bname != "Buf_0pct_TwoBucket":
                        boot = _paired_ew5_bootstrap(
                            r_sub,
                            ew_ret["Buf_0pct_TwoBucket"][mask],
                            rf_arr[mask],
                            l_sub,
                            ew_liq["Buf_0pct_TwoBucket"][mask],
                            block_len=5,
                            n_boot=2000,
                            seed=42,
                        )
                        buf_boot_rows.append({
                            "rail": rail_name,
                            "lev_policy": lev_name,
                            "regime": reg_name,
                            "buffer_policy": bname,
                            "control": "Buf_0pct_TwoBucket",
                            "n_days": n_days,
                            **boot,
                        })
                # Direct paired tests: DynBuf_5pct vs Static_5pct, DynBuf_10pct vs Static_10pct
                for dyn_b, stat_b in [("DynBuf_5pct", "Static_5pct"), ("DynBuf_10pct", "Static_10pct")]:
                    boot_ds = _paired_ew5_bootstrap(
                        ew_ret[dyn_b][mask],
                        ew_ret[stat_b][mask],
                        rf_arr[mask],
                        ew_liq[dyn_b][mask],
                        ew_liq[stat_b][mask],
                        block_len=5,
                        n_boot=2000,
                        seed=43,
                    )
                    buf_boot_rows.append({
                        "rail": rail_name,
                        "lev_policy": lev_name,
                        "regime": reg_name,
                        "buffer_policy": dyn_b,
                        "control": stat_b,
                        "n_days": n_days,
                        **boot_ds,
                    })

    # =========================================================================
    # PART 2: Spot-Unwind Latency Sensitivity (`next_bar_open` vs `barrier_synced`) + Liquidation Ledger
    # =========================================================================
    print("[carry_dynamic_suite] Part 2 Spot-Unwind Latency Sensitivity & Liquidation Ledger...", flush=True)
    unwind_rows: List[dict] = []
    unwind_asset_rows: List[dict] = []
    ledger_rows: List[dict] = []

    unwind_rails = [
        ("TT_Idle_Ideal", suite["TT_IdleOnly_1_0"]),
        ("Fedwire_RebalOnly", suite["TT_IdleOnly_FedwireRebalOnly"]),
        ("Fedwire_Both", suite["TT_IdleOnly_FedwireDelay"]),
    ]
    unwind_pols = [
        ("Fixed_4x", 4.0, None, False),
        ("VolCap4_k5", 1.0, "VolCap4_k5", False),
        ("VolCap4_k6", 1.0, "VolCap4_k6", False),
        ("VolCap4_k6_LongPre", 1.0, "VolCap4_k6_LongPre", True),
    ]

    for rail_name, spec in unwind_rails:
        for pol_name, fixed_l, sched_key, pre_fed in unwind_pols:
            for mode in ("next_bar_open", "barrier_synced"):
                r_map = {}
                l_map = {}
                for sym, df in panels.items():
                    l_sched = vol_scheds[(sym, sched_key)] if sched_key is not None else None
                    s, out = simulate_carry_p0_fixed(
                        df,
                        leverage=fixed_l,
                        spec=spec,
                        tier="low",
                        rebal_hours=24.0,
                        leverage_schedule=l_sched,
                        pre_fedwire_close_rebal=pre_fed,
                        spot_unwind_mode=mode,
                    )
                    r_map[sym] = to_daily_returns(out)
                    l_map[sym] = _daily_liq_series(out)
                    unwind_asset_rows.append({
                        "rail": rail_name,
                        "policy": pol_name,
                        "unwind_mode": mode,
                        "symbol": sym,
                        "AnnRet_pct": s["AnnRet_pct"],
                        "ExcessSharpe": s["ExcessSharpe"],
                        "MaxDD_pct": s["MaxDD_pct"],
                        "Liquidations": s["Liquidations"],
                        "PnL_LiqForfeit_pct": s["PnL_LiqForfeit_pct"],
                    })
                    if rail_name == "Fedwire_Both" and pol_name in ("Fixed_4x", "VolCap4_k6_LongPre"):
                        for ev in out.attrs.get("liq_events", []):
                            ledger_rows.append({
                                "rail": rail_name,
                                "policy": pol_name,
                                "unwind_mode": mode,
                                "symbol": sym,
                                **ev,
                            })

                ew_r = pd.DataFrame(r_map).loc[common_dates].mean(axis=1).to_numpy(dtype=float)
                ew_l = pd.DataFrame(l_map).reindex(common_dates, fill_value=0).sum(axis=1).to_numpy(dtype=float)
                for reg_name, mask in regimes[:3]:  # Full, Pre, Post
                    r_sub = ew_r[mask]
                    l_sub = ew_l[mask]
                    sr = _safe_excess_sharpe(r_sub, rf_arr[mask])
                    unwind_rows.append({
                        "rail": rail_name,
                        "regime": reg_name,
                        "policy": pol_name,
                        "unwind_mode": mode,
                        "Liq_5Assets_Common": int(round(l_sub.sum())),
                        "EW_AnnRet_pct": round(_cagr_pct(r_sub), 2),
                        "EW_ExcessSharpe": round(sr, 2) if np.isfinite(sr) else float("nan"),
                        "EW_MaxDD_pct": round(_mdd_pct(r_sub), 2),
                        "EW_DailyES95_pct": round(_consistent_es95_loss(r_sub), 3),
                    })

    df_buf = pd.DataFrame(buf_ew5_rows)
    df_buf_boot = pd.DataFrame(buf_boot_rows)
    df_unw = pd.DataFrame(unwind_rows)
    df_unw_asset = pd.DataFrame(unwind_asset_rows)
    df_ledger = pd.DataFrame(ledger_rows)

    df_buf.to_csv(OUT_DIR / "table_buffer_frontier_ew5.csv", index=False)
    df_buf_boot.to_csv(OUT_DIR / "table_buffer_frontier_bootstrap.csv", index=False)
    df_unw.to_csv(OUT_DIR / "table_unwind_sensitivity_ew5.csv", index=False)
    df_unw_asset.to_csv(OUT_DIR / "table_unwind_sensitivity_per_asset.csv", index=False)
    df_ledger.to_csv(OUT_DIR / "table_liquidation_event_ledger.csv", index=False)

    manifest = {
        "script": "finda_perp.experiments.carry_dynamic_buffer_and_unwind",
        "version": "v2_two_bucket_aligned",
        "pandas_version": pd.__version__,
        "assets": list(panels.keys()),
        "common_days": len(common_dates),
        "outputs": [
            "table_buffer_frontier_ew5.csv",
            "table_buffer_frontier_bootstrap.csv",
            "table_unwind_sensitivity_ew5.csv",
            "table_unwind_sensitivity_per_asset.csv",
            "table_liquidation_event_ledger.csv",
        ],
    }
    (OUT_DIR / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== PART 1: BUFFER FRONTIER (Fedwire_RebalOnly, Full 2,222d & Post 964d) ===")
    sub_b = df_buf[
        (df_buf["rail"] == "Fedwire_RebalOnly")
        & df_buf["regime"].isin(["Full_20.10_26.10", "Post_24.03_26.10"])
        & df_buf["lev_policy"].isin(["Fixed_4x", "Fixed_5x", "VolCap4_k5"])
    ]
    print(sub_b[[
        "lev_policy", "regime", "buffer_policy", "AvgExCashBuf_pct", "BufferRescues_5A",
        "Liq_5Assets_Common", "EW_AnnRet_pct", "EW_ExcessSharpe", "EW_MaxDD_pct", "EW_DailyES95_pct"
    ]].to_string(index=False))

    print("\n=== PART 1B: DIRECT BOOTSTRAP (DynBuf vs Buf_0pct_TwoBucket & DynBuf vs Static, Full 2,222d) ===")
    sub_bb = df_buf_boot[
        (df_buf_boot["regime"] == "Full_20.10_26.10")
        & df_buf_boot["buffer_policy"].isin(["Static_2pct", "Static_5pct", "DynBuf_5pct", "DynBuf_10pct"])
        & df_buf_boot["lev_policy"].isin(["Fixed_4x", "VolCap4_k5"])
    ]
    print(sub_bb[[
        "rail", "lev_policy", "buffer_policy", "control", "Liq_Diff", "Liq_p_lt0",
        "CAGR_Diff_pp", "CAGR_p_gt0", "SR_Diff", "SR_p_gt0", "ES95_Diff_pp", "ES95_p_lt0"
    ]].to_string(index=False))

    print("\n=== PART 2: SPOT-UNWIND SENSITIVITY (EW5 Full & XRP Per-Asset) ===")
    print(df_unw[df_unw["regime"] == "Full_20.10_26.10"].to_string(index=False))
    print("\n--- XRP Per-Asset Unwind Sensitivity (Fedwire_Both) ---")
    print(df_unw_asset[(df_unw_asset["rail"] == "Fedwire_Both") & (df_unw_asset["symbol"] == "XRPUSDT")].to_string(index=False))


if __name__ == "__main__":
    run_dynamic_buffer_and_unwind_study()
