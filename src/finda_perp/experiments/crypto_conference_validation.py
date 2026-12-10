"""Conference-grade on-ledger realistic validation for crypto dynamic collateral control.

Implements the three referee upgrades cleanly on top of `crypto_dynamic_collateral.py`:
1. On-ledger `$10M` square-root market impact (feeding directly into fills, cash/token balances,
   surviving emergency perp deposit, and liquidation checks) + official Binance 2025 USDT-M
   tiered maintenance margin brackets (`notional * rate - cum`) + isolated emergency-only `+1h` lag.
2. Observed `BUIDL_eth` DeFiLlama APY cross-check (`2026-04-04 ~ 2026-10-31`, causal D+1 lag,
   no double-deduction of 20bp fund fee) separating Passive / USDT / Idle-Only / Full OES value.
3. Primary hypothesis 5-day Paired Block Bootstrap (`AlphaL - TopUpOnly`, 5,000 reps) and
   leave-one-out crisis episode sensitivity.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS,
    END,
    HOURS_PER_YEAR,
    OUT,
    START,
    SYMBOLS,
    _liquidation_episodes,
    _paired_block_bootstrap,
    _solve_alpha_grid,
    prepare_crypto_context,
)
from finda_perp.strategies.common_capital import simulate_common_capital

ROOT = Path(__file__).resolve().parents[3]
RWA_CSV = ROOT / "data" / "raw" / "rwa" / "defillama_rwa_yields_daily.csv"
BRACKETS_JSON = ROOT / "data" / "manifests" / "binance_mmr_brackets_snapshot.json"


def _load_binance_mmr_brackets(path: Path = BRACKETS_JSON) -> dict[str, list[tuple[float, float, float]]]:
    """Load exact official Binance USDT-M tiered maintenance margin brackets from committed snapshot."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[tuple[float, float, float]]] = {}
    for sym, rows in raw["brackets"].items():
        tiers = [(float(r["cap"]), float(r["mmr"]), float(r["cum"])) for r in rows]
        # Ensure top tier covers arbitrary notional cleanly
        last_cap, last_rate, last_cum = tiers[-1]
        if np.isfinite(last_cap):
            tiers.append((float("inf"), last_rate, last_cum))
        out[sym] = tiers
    return out


# Official Binance USDT-M tiered maintenance margin brackets (live public snapshot; applied uniformly across sample)
BINANCE_MMR_BRACKETS: dict[str, list[tuple[float, float, float]]] = _load_binance_mmr_brackets()


def _marginal_mmr_at_notional(sym: str, notional_usd: float) -> float:
    for cap_usd, rate, _ in BINANCE_MMR_BRACKETS[sym]:
        if notional_usd <= cap_usd:
            return rate
    return BINANCE_MMR_BRACKETS[sym][-1][1]


# Marginal $2M-notional maintenance margin rate from official Binance bracket snapshot
TIER_2M_THETA_F: dict[str, float] = {sym: _marginal_mmr_at_notional(sym, 2e6) for sym in SYMBOLS}


def load_observed_buidl_hourly(clock: pd.DatetimeIndex, csv_path: Path = RWA_CSV) -> pd.Series:
    """Load strictly causal D+1 lagged observed `BUIDL_eth` DeFiLlama daily APY onto hourly clock.

    Note: DeFiLlama `apy_pct` for `BUIDL_eth` is already net of BlackRock's 20bp fund management fee
    (do NOT deduct 20bp again).
    """
    raw = pd.read_csv(csv_path)
    sub = raw[raw["pool_label"] == "BUIDL_eth"].copy()
    if sub.empty:
        raise RuntimeError(f"No BUIDL_eth rows found in {csv_path}")
    sub["date"] = pd.to_datetime(sub["date_utc"], utc=True)
    sub = sub.sort_values("date").drop_duplicates("date", keep="last")
    # Strict causal D+1 publication lag: date `d` APY becomes available at `d + 1 day` 00:00 UTC
    sub["available_at"] = sub["date"] + pd.Timedelta(days=1)
    sub["apy"] = sub["apy_pct"].astype(float) / 100.0
    aligned = pd.merge_asof(
        pd.DataFrame({"time": clock}),
        sub[["available_at", "apy"]].rename(columns={"available_at": "time"}),
        on="time",
        direction="backward",
    )
    if aligned["apy"].isna().any():
        raise ValueError("Observed BUIDL_eth APY contains NaN inside overlap window")
    apy_s = pd.Series(aligned["apy"].to_numpy(dtype=float), index=clock, dtype=float)
    return pd.Series(np.expm1(np.log1p(apy_s.clip(lower=0.0)) / HOURS_PER_YEAR), index=clock, dtype=float)


def prepare_tiered_krestenko_schedules(ctx: dict) -> dict:
    """Recompute Krestenko `(lev_1d, lev_fw, alpha_l, feasible)` using per-coin `$2M` marginal tier MMR."""
    clock = ctx["clock"]
    h_fw = ctx["h_fedwire"]
    h_24 = pd.Series(24.0, index=clock, dtype=float)
    h_3 = pd.Series(3.0, index=clock, dtype=float)

    from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels

    histories = load_asset_panels()
    lev_sched: dict[str, dict[str, pd.Series]] = {"kr_1d": {}, "kr_fedwire": {}}
    feas_sched: dict[str, dict[str, pd.Series]] = {"kr_1d": {}, "kr_fedwire": {}}
    alpha_l_map: dict[str, pd.Series] = {}

    for sym in SYMBOLS:
        h = histories[sym].set_index("time").copy()
        h["M_close"] = h["M_close"].fillna(h["F_close"])
        log_ret = np.log(h["M_close"] / h["M_close"].shift(1))
        sig_180d = (log_ret.rolling(4320, min_periods=4320).std(ddof=1) * np.sqrt(HOURS_PER_YEAR)).shift(1).loc[clock]
        sig_daily = sig_180d.where(sig_180d.index.hour == 0).ffill()

        tf = TIER_2M_THETA_F[sym]
        a_1d = _solve_alpha_grid(sig_daily, h_24, eps=0.001, stress=1.5, theta_f=tf)
        a_fw = _solve_alpha_grid(sig_daily, h_fw, eps=0.001, stress=1.5, theta_f=tf)
        a_l_raw = _solve_alpha_grid(sig_daily, h_3, eps=1e-4, stress=1.5, theta_f=tf)

        feas_sched["kr_1d"][sym] = (a_1d <= 0.50).astype(bool)
        feas_sched["kr_fedwire"][sym] = (a_fw <= 0.50).astype(bool)
        lev_1d = ((1.0 - a_1d) / a_1d).clip(lower=1.0, upper=4.0)
        lev_fw = ((1.0 - a_fw) / a_fw).clip(lower=1.0, upper=4.0)
        lev_sched["kr_1d"][sym] = lev_1d
        lev_sched["kr_fedwire"][sym] = lev_fw

        a_liq = tf / (1.0 + tf)
        a_target_fw = 1.0 / (1.0 + lev_fw)
        alpha_l_map[sym] = pd.Series(
            np.minimum(a_l_raw, np.maximum(a_liq + 0.01, a_target_fw - 0.015)),
            index=clock,
            dtype=float,
        )
    return {"lev_schedules": lev_sched, "feasible_schedules": feas_sched, "alpha_l_map": alpha_l_map}


def _attach_impact_cols(p: pd.DataFrame, bs: pd.DataFrame) -> pd.DataFrame:
    """Attach `qvol`, `qvol_prev`, `vol_1h`, `vol_1h_prev` onto panel for on-ledger `$10M` impact."""
    out = p.copy()
    sub = bs.loc[out.index]
    for col in ("qvol", "qvol_prev", "vol_1h", "vol_1h_prev"):
        out[col] = sub[col]
    return out


def _build_realistic_panels(
    ctx: dict,
    tiered: dict,
    lkey: str,
    use_al: bool,
    s_ts: pd.Timestamp,
    e_ts: pd.Timestamp,
    fixed_lev_val: float | None = None,
) -> dict[str, pd.DataFrame]:
    out = {}
    for sym in SYMBOLS:
        p = _attach_impact_cols(ctx["base_panels"][sym].loc[s_ts:e_ts], ctx["bar_stats"][sym])
        if lkey == "fixed4":
            p["leverage"] = 4.0
        elif lkey == "prior_fixed":
            assert fixed_lev_val is not None
            p["leverage"] = float(fixed_lev_val)
        else:
            p["leverage"] = tiered["lev_schedules"][lkey][sym].loc[s_ts:e_ts]
            feas = tiered["feasible_schedules"][lkey][sym].loc[s_ts:e_ts]
            p["enter"] = p["enter"] & feas
            p["exit"] = p["exit"] | (~feas)
        if use_al:
            tf = TIER_2M_THETA_F[sym]
            al = tiered["alpha_l_map"][sym].loc[s_ts:e_ts]
            at = 1.0 / (1.0 + p["leverage"])
            p["alpha_lower"] = np.minimum(al, np.maximum(tf / (1.0 + tf) + 0.01, at - 0.015))
        out[sym] = p
    return out


def _leave_one_out_crisis(
    nav_a: pd.Series,
    nav_b: pd.Series,
    ords_a: pd.DataFrame,
    ords_b: pd.DataFrame,
    label_a: str,
    label_b: str,
    window_name: str,
) -> list[dict]:
    """Drop each 5-day crisis window around every liquidation day in `ords_b` one at a time."""
    d_a = nav_a.resample("1D").last().dropna()
    d_b = nav_b.resample("1D").last().dropna()
    idx = d_a.index.intersection(d_b.index)
    lr_a = pd.Series(np.log(d_a.loc[idx] / d_a.loc[idx].shift(1).fillna(1.0)), index=idx)
    lr_b = pd.Series(np.log(d_b.loc[idx] / d_b.loc[idx].shift(1).fillna(1.0)), index=idx)

    def liq_days_set(ords: pd.DataFrame) -> set[pd.Timestamp]:
        liqs = ords[ords["kind"] == "liquidation"]
        if len(liqs) == 0:
            return set()
        return set(pd.to_datetime(liqs["fill_ts"], utc=True).dt.floor("D").unique())

    days_a = liq_days_set(ords_a)
    days_b = sorted(liq_days_set(ords_b))
    rows = []
    for drop_day in days_b:
        excl = (idx >= drop_day - pd.Timedelta(days=2)) & (idx <= drop_day + pd.Timedelta(days=2))
        keep = ~excl
        if int(keep.sum()) == 0:
            continue
        c_a = float(np.expm1(lr_a.loc[keep].mean() * 365.0) * 100.0)
        c_b = float(np.expm1(lr_b.loc[keep].mean() * 365.0) * 100.0)
        rem_a = sum(1 for d in days_a if abs((d - drop_day).days) > 2)
        rem_b = sum(1 for d in days_b if abs((d - drop_day).days) > 2)
        rows.append(
            {
                "window": window_name,
                "policy_a": label_a,
                "policy_b": label_b,
                "dropped_crisis_day": drop_day.strftime("%Y-%m-%d"),
                "cagr_diff_excl_pp": round(c_a - c_b, 2),
                "liq_days_a_excl": rem_a,
                "liq_days_b_excl": rem_b,
                "liq_days_diff_excl": rem_a - rem_b,
            }
        )
    return rows


def run_conference_validation(directory: Path = OUT, write_outputs: bool = True) -> dict[str, pd.DataFrame]:
    """Run all three referee Accept upgrades and save clean CSV tables."""
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    wire = ctx["wire"]
    token_h = ctx["token_h"]
    no_yield = ctx["no_yield"]
    cust_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))
    aum_10m = 10e6

    # Causal pre-sample realized active leverage under on-ledger $10M + tiered MMR
    pre_s, pre_e = START, pd.Timestamp("2024-03-31 23:00Z")
    pm_pre = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, pre_s, pre_e)
    bk_pre, _ = simulate_common_capital(
        pm_pre, set(), token_h.loc[pre_s:pre_e], wire.loc[pre_s:pre_e],
        buffer=0.05, cap=0.25, margin_haircut=0.02, margin_yield_on=True,
        margin_yield_equities=True, custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
    )
    act_pre = bk_pre["crypto_short"] > 1e-12
    prior_lev = float(
        np.clip((bk_pre.loc[act_pre, "crypto_short"] / np.maximum(bk_pre.loc[act_pre, "margin"], 1e-12)).mean(), 1.0, 4.0)
    )

    # 1. On-ledger $10M impact + official Binance tiered MMR snapshot + isolated emergency-only +1h lag
    specs = [
        ("Fixed_4x", "fixed4", False, True, 0),
        ("PriorWin_Fixed_Snapshot", "prior_fixed", False, True, 0),
        ("Krestenko_Fedwire_NoAlphaL", "kr_fedwire", False, True, 0),
        ("Krestenko_Fedwire_TopUpOnly", "kr_fedwire", True, False, 0),
        ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True, True, 0),
        ("Krestenko_Fedwire_AlphaL_EmergLag1h", "kr_fedwire", True, True, 1),
        ("Krestenko_1d_NoAlphaL", "kr_1d", False, True, 0),
        ("Krestenko_1d_TopUpOnly", "kr_1d", True, False, 0),
        ("Krestenko_1d_AlphaL", "kr_1d", True, True, 0),
        ("Krestenko_1d_AlphaL_EmergLag1h", "kr_1d", True, True, 1),
    ]

    windows = [
        ("Main_PostBUIDL_2.6yr_24Apr_26Oct", pd.Timestamp("2024-04-01 00:00Z"), END),
        ("Stress_PreBUIDL_3.0yr_21Apr_24Mar", START, pd.Timestamp("2024-03-31 23:00Z")),
    ]

    real_rows: list[dict] = []
    liq_event_rows: list[dict] = []
    run_cache: dict[tuple[str, str], tuple[pd.Series, pd.DataFrame]] = {}
    for w_name, s_ts, e_ts in windows:
        sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        nyrs = len(sub_t) / HOURS_PER_YEAR
        pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
        for label, lkey, use_al, em_on, em_lag in specs:
            if lkey == "prior_fixed" and w_name.startswith("Stress_PreBUIDL"):
                continue
            pmap = _build_realistic_panels(ctx, tiered, lkey, use_al, s_ts, e_ts, fixed_lev_val=prior_lev)
            bk0, _ = simulate_common_capital(
                pmap, set(), sub_0, sub_w, buffer=0.05, cap=0.25,
                rebalance_deadband=0.20, emergency_deleverage_on=em_on,
                crypto_fill_lag_bars=0, emergency_fill_lag_bars=em_lag,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
            )
            np.testing.assert_allclose(bk0[ACCT_COLS].sum(axis=1), bk0.nav, rtol=0.0, atol=1e-9)
            bko, ords = simulate_common_capital(
                pmap, set(), sub_t, sub_w, buffer=0.05, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                emergency_deleverage_on=em_on, crypto_fill_lag_bars=0, emergency_fill_lag_bars=em_lag,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
            )
            np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)

            usdt_net = float((bk0.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
            oes_net = float((bko.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
            mdd_onledger = float((bko.nav / bko.nav.cummax() - 1.0).min() * 100.0)
            n_liqs, n_days = _liquidation_episodes(ords)
            n_em = int((ords["kind"] == "emergency_deleverage").sum())
            act = bko["crypto_short"] > 1e-12
            real_lev = (
                float((bko.loc[act, "crypto_short"] / np.maximum(bko.loc[act, "margin"], 1e-12)).mean())
                if act.any()
                else 0.0
            )
            real_rows.append(
                {
                    "window": w_name,
                    "buffer_pct": 5.0,
                    "policy": label,
                    "realized_active_lev": round(real_lev, 2),
                    "passive_cagr_pct": round(pass_cagr, 2),
                    "usdt_onledger10m_cagr_pct": round(usdt_net, 2),
                    "oes_onledger10m_cagr_pct": round(oes_net, 2),
                    "vs_passive_pp": round(oes_net - pass_cagr, 2),
                    "vs_usdt_pp": round(oes_net - usdt_net, 2),
                    "mdd_onledger10m_pct": round(mdd_onledger, 2),
                    "liqs": n_liqs,
                    "crash_days": n_days,
                    "n_emerg_trades": n_em,
                    "rejections": int(bko["rejections"].sum()),
                    "shortfall_hours": int((bko["margin_shortfall"] > 1e-12).sum()),
                }
            )
            run_cache[(w_name, label)] = (bko["nav"], ords)
            for lr in ords[ords["kind"] == "liquidation"].itertuples(index=False):
                liq_event_rows.append(
                    {
                        "window": w_name,
                        "policy": label,
                        "fill_ts": str(lr.fill_ts),
                        "symbol": lr.symbol,
                        "liq_price": round(float(lr.perp_price), 5),
                    }
                )

    realistic_df = pd.DataFrame(real_rows)
    liq_events_df = pd.DataFrame(liq_event_rows, columns=["window", "policy", "fill_ts", "symbol", "liq_price"])

    # 2. Observed BUIDL_eth APY overlap cross-check (2026-04-04 ~ 2026-10-31, 211 days)
    ov_s = pd.Timestamp("2026-04-04 00:00:00+00:00")
    ov_e = END
    ov_clock = pd.date_range(ov_s, ov_e, freq="h", name="time")
    ov_wire = wire.loc[ov_s:ov_e]
    ov_proxy_h = token_h.loc[ov_s:ov_e]
    ov_obs_h = load_observed_buidl_hourly(ov_clock)
    ov_zero_h = no_yield.loc[ov_s:ov_e]
    ov_pmap = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, ov_s, ov_e)

    buidl_rows: list[dict] = []
    for src_name, r_h in [("DTB3_minus_20bp_Proxy", ov_proxy_h), ("Observed_BUIDL_eth_APY", ov_obs_h)]:
        pass_0bp = float(((1.0 + r_h).prod() - 1.0) * 100.0)
        pass_25bp = float(((1.0 + (r_h - cust_25bp_h)).prod() - 1.0) * 100.0)
        # USDT (0% yield, same Fedwire)
        bk_u, _ = simulate_common_capital(
            ov_pmap, set(), ov_zero_h, ov_wire, buffer=0.05, cap=0.25,
            rebalance_deadband=0.20, mmr_brackets=BINANCE_MMR_BRACKETS,
            aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
        )
        # Idle-Only BUIDL (margin_yield_on=False, 0% haircut, 0bp custody on idle)
        bk_idle, _ = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.0, margin_yield_on=False, custody_fee_hourly=0.0,
            rebalance_deadband=0.20, mmr_brackets=BINANCE_MMR_BRACKETS,
            aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
        )
        # Full OES BUIDL (2% haircut, 25bp custody)
        bk_oes25, o_oes = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
            mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
            on_ledger_impact_aum=aum_10m, impact_y=0.7,
        )
        # Full OES BUIDL (2% haircut, 0bp custody)
        bk_oes0, _ = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=0.0, rebalance_deadband=0.20,
            mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
            on_ledger_impact_aum=aum_10m, impact_y=0.7,
        )
        r_u = float((bk_u.nav.iloc[-1] - 1.0) * 100.0)
        r_idle = float((bk_idle.nav.iloc[-1] - 1.0) * 100.0)
        r_oes25 = float((bk_oes25.nav.iloc[-1] - 1.0) * 100.0)
        r_oes0 = float((bk_oes0.nav.iloc[-1] - 1.0) * 100.0)
        n_liqs, _ = _liquidation_episodes(o_oes)
        buidl_rows.append(
            {
                "overlap_window": "2026-04-04_to_2026-10-31",
                "days": int(len(ov_clock) // 24),
                "yield_source": src_name,
                "passive_0bp_pct": round(pass_0bp, 3),
                "passive_25bp_pct": round(pass_25bp, 3),
                "usdt_carry_pct": round(r_u, 3),
                "idle_only_buidl_pct": round(r_idle, 3),
                "full_oes_25bp_pct": round(r_oes25, 3),
                "full_oes_0bp_pct": round(r_oes0, 3),
                "idle_vs_usdt_bp": round((r_idle - r_u) * 100.0, 1),
                "oes25_vs_idle_bp": round((r_oes25 - r_idle) * 100.0, 1),
                "oes0_vs_idle_bp": round((r_oes0 - r_idle) * 100.0, 1),
                "oes25_vs_passive0_bp": round((r_oes25 - pass_0bp) * 100.0, 1),
                "oes25_vs_passive25_bp": round((r_oes25 - pass_25bp) * 100.0, 1),
                "liqs": n_liqs,
            }
        )
    buidl_df = pd.DataFrame(buidl_rows)

    # 3. Primary hypothesis Paired Block Bootstrap (`AlphaL - TopUpOnly`) & Leave-One-Out Crisis Sensitivity
    boot_rows: list[dict] = []
    loo_rows: list[dict] = []
    for w_name, _, _ in windows:
        pairs = [
            ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_TopUpOnly"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_NoAlphaL"),
            ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
            ("Krestenko_1d_AlphaL", "Krestenko_1d_TopUpOnly"),
            ("Krestenko_1d_AlphaL", "Fixed_4x"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_1d_AlphaL"),
        ]
        if w_name == "Main_PostBUIDL_2.6yr_24Apr_26Oct":
            pairs.append(("Krestenko_Fedwire_AlphaL", "PriorWin_Fixed_Snapshot"))
            pairs.append(("Krestenko_1d_AlphaL", "PriorWin_Fixed_Snapshot"))
        for pa, pb in pairs:
            na, oa = run_cache[(w_name, pa)]
            nb, ob = run_cache[(w_name, pb)]
            res_b = _paired_block_bootstrap(na, nb, oa, ob, block_days=5, n_boot=5000, seed=42)
            boot_rows.append({"window": w_name, "policy_a": pa, "policy_b": pb, **res_b})

        if w_name == "Main_PostBUIDL_2.6yr_24Apr_26Oct":
            for pa, pb in [
                ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_TopUpOnly"),
                ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
                ("Krestenko_1d_AlphaL", "Krestenko_1d_TopUpOnly"),
            ]:
                na, oa = run_cache[(w_name, pa)]
                nb, ob = run_cache[(w_name, pb)]
                loo_rows.extend(_leave_one_out_crisis(na, nb, oa, ob, pa, pb, w_name))

    boot_df = pd.DataFrame(boot_rows)
    loo_df = pd.DataFrame(
        loo_rows,
        columns=[
            "window", "policy_a", "policy_b", "dropped_crisis_day",
            "cagr_diff_excl_pp", "liq_days_a_excl", "liq_days_b_excl", "liq_days_diff_excl",
        ],
    )

    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        realistic_df.to_csv(directory / "crypto_onledger_realistic.csv", index=False)
        liq_events_df.to_csv(directory / "crypto_onledger_liq_events.csv", index=False)
        buidl_df.to_csv(directory / "crypto_buidl_observed_crosscheck.csv", index=False)
        boot_df.to_csv(directory / "crypto_onledger_bootstrap.csv", index=False)
        loo_df.to_csv(directory / "crypto_onledger_loo.csv", index=False)
    return {
        "realistic": realistic_df,
        "liq_events": liq_events_df,
        "buidl": buidl_df,
        "bootstrap": boot_df,
        "loo": loo_df,
    }


if __name__ == "__main__":
    res = run_conference_validation()
    print("=== 1. On-Ledger $10M Impact + Binance Tiered MMR + Emergency-Only +1h Lag (5% Buffer) ===")
    print(res["realistic"].to_string(index=False))
    print("\n=== 2. Observed BUIDL_eth APY Overlap Cross-Check (2026-04-04 ~ 2026-10-31) ===")
    print(res["buidl"].to_string(index=False))
    print("\n=== 3. On-Ledger 5-Day Paired Block Bootstrap (5,000 reps) ===")
    print(res["bootstrap"].to_string(index=False))
    print("\n=== 4. Leave-One-Out Crisis Sensitivity (Main Post-BUIDL) ===")
    print(res["loo"].to_string(index=False))
    print("\n=== 5. Main Post-BUIDL On-Ledger Liquidation Events ===")
    main_ev = res["liq_events"][res["liq_events"]["window"] == "Main_PostBUIDL_2.6yr_24Apr_26Oct"]
    print(main_ev.to_string(index=False))
