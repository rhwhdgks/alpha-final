"""Reproducible v5 Collateral Baseline: Official Fedwire + Causal Lag-1 Shock + Statistical Tests.

Reads exclusively from repo-relative `data/raw/legacy_ps/` and `data/raw/rwa/` (zero absolute paths).
Outputs summary CSV to `results/runs/collateral_v5_summary.csv`.
"""
from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from finda_perp.collateral.calendar import build_fedwire_open_dates
from finda_perp.collateral.ledger import simulate_unified_cash_ledger
from finda_perp.evaluation import newey_west_tstat, shortfall_mcnemar_fisher

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RAW_PS = REPO_ROOT / "data" / "raw" / "legacy_ps"
OUT_DIR = REPO_ROOT / "results" / "runs"


def calc_cagr_pct(ret_s: pd.Series, ann_factor: int = 365) -> float:
    arr = ret_s.to_numpy(dtype=np.float64)
    yrs = len(arr) / float(ann_factor)
    return float((np.prod(1.0 + arr) ** (1.0 / yrs) - 1.0) * 100.0) if yrs > 0.0 else 0.0


def build_mop12_crypto_weights(price_s: pd.Series, irx_s: pd.Series, eval_start: str, eval_end: str):
    """Exact Moskowitz-Ooi-Pedersen (2012) TSMOM crypto weights (matches verified v5 backbone)."""
    p = price_s.dropna()
    irx = irx_s.reindex(p.index).ffill()
    ret = p.pct_change()
    rf_tb = np.maximum(irx.shift(1) / 100.0, 0.0) / 365.0
    rf_us = np.maximum(irx.shift(1) / 100.0 - 0.0015, 0.0) / 365.0
    ex = ret - rf_tb

    cum_ex_365 = np.expm1(np.log1p(ex).rolling(365, min_periods=365).sum().shift(1))
    sig_lc = np.sign(cum_ex_365).clip(lower=0.0)
    vol = (ex.ewm(com=60, min_periods=20).std().shift(1) * np.sqrt(365.0)).clip(lower=0.10)

    dates = ex.index[(ex.index >= eval_start) & (ex.index <= eval_end)]
    w_t = pd.Series(0.0, index=dates)
    reb = pd.Series(False, index=dates)
    cur = 0.0
    for i, d_idx in enumerate(dates):
        if i == 0 or (d_idx.year, d_idx.month) != (dates[i - 1].year, dates[i - 1].month):
            reb.iloc[i] = True
            cur = float(np.clip(float(sig_lc.loc[d_idx]) * (0.30 / float(vol.loc[d_idx])), 0.0, 1.0))
        w_t.iloc[i] = cur
    return w_t, reb, ret.loc[dates], rf_tb.loc[dates], rf_us.loc[dates]


def main() -> None:
    if not (RAW_PS / "crypto_daily.csv").exists():
        raise FileNotFoundError(f"Missing raw data under {RAW_PS}. Populate data/raw/ per data/manifests/data_manifest.json.")

    crypto_df = pd.read_csv(RAW_PS / "crypto_daily.csv", index_col="date", parse_dates=True)
    crypto_df = crypto_df.loc[crypto_df.index <= "2026-11-26"].copy()
    fed_dates = build_fedwire_open_dates("2015-01-01", "2026-12-31")
    btc_r = crypto_df["BTC-USD"].pct_change().fillna(0.0)
    fed_open = pd.Series([d in set(fed_dates) for d in crypto_df.index], index=crypto_df.index)
    shock_lag1 = fed_open & (btc_r.abs().shift(1).fillna(0.0) >= 0.05)
    vol_alert = pd.Series(False, index=crypto_df.index)

    w_b, reb_b, r_b, tb_b, us_b = build_mop12_crypto_weights(crypto_df["BTC-USD"], crypto_df["IRX"], "2016-01-01", "2026-11-26")

    sim_u0 = simulate_unified_cash_ledger(
        w_b.to_frame("BTC"), reb_b, r_b.to_frame("BTC"), tb_b, pd.Series(0.0, index=w_b.index),
        fed_dates, shock_lag1, vol_alert, "USDC_0pct", 10.0, enforce_fill_constraint=False,
    )
    sim_0 = simulate_unified_cash_ledger(
        w_b.to_frame("BTC"), reb_b, r_b.to_frame("BTC"), tb_b, us_b,
        fed_dates, shock_lag1, vol_alert, "IdleFrac_0pct_USTB100", 10.0,
        enforce_fill_constraint=True, gas_usd_per_tx=10.0, aum_usd=10_000_000.0,
    )
    sim_10 = simulate_unified_cash_ledger(
        w_b.to_frame("BTC"), reb_b, r_b.to_frame("BTC"), tb_b, us_b,
        fed_dates, shock_lag1, vol_alert, "AUMFloor_10pct", 10.0,
        enforce_fill_constraint=True, gas_usd_per_tx=10.0, aum_usd=10_000_000.0, deadband_aum=0.02,
    )

    ev = sim_0["deploy_events"]
    sf_stats = shortfall_mcnemar_fisher(sim_0["shortfall"][ev] > 1e-9, sim_10["shortfall"][ev] > 1e-9)
    t_lift, p_lift = newey_west_tstat((sim_10["total_ret"] - sim_u0["total_ret"]).to_numpy(), lags=7)

    out_df = pd.DataFrame([
        {
            "Strategy": "BTC_Momentum_v5_OfficialFedwire",
            "USDC0_CAGR_pct": round(calc_cagr_pct(sim_u0["total_ret"]), 2),
            "Buf0_CAGR_pct": round(calc_cagr_pct(sim_0["total_ret"]), 2),
            "Buf10_Deadband2pp_CAGR_pct": round(calc_cagr_pct(sim_10["total_ret"]), 2),
            "Lift_vs_USDC0_NW_t": round(t_lift, 2),
            "Lift_vs_USDC0_p": f"{p_lift:.2e}",
            "Shortfall_0pct": f"{sf_stats['k_baseline']}/{sf_stats['n_events']}",
            "Shortfall_10pct": f"{sf_stats['k_policy']}/{sf_stats['n_events']}",
            "Shortfall_McNemar_p": f"{sf_stats['p_mcnemar']:.2e}",
        }
    ])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "collateral_v5_summary.csv"
    out_df.to_csv(out_path, index=False)
    print(out_df.to_string(index=False))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
