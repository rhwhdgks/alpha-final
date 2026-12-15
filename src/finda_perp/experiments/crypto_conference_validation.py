"""Conference-grade on-ledger realistic validation for crypto dynamic collateral control.

Implements all audit-hardened referee checks cleanly on top of `crypto_dynamic_collateral.py`:
1. Strictly causal on-ledger `$10M` square-root market impact (completed prior-bar `qvol_prev`,
   `vol_1h_prev` only) + official `2026-12-10` Binance USDT-M tiered maintenance margin snapshot
   (`notional * rate - cum`, applied retrospectively as a scenario) + isolated emergency-only `+1h` lag
   + emergency taker-fee sensitivity + off-wire OES collateral release kept in `token`.
2. Side-by-side comparison of BOTH Fedwire risk-horizon definitions:
   - `Krestenko_Fedwire_*`: off-wire wait horizon (`closed_only`)
   - `Krestenko_Fedwire_NextOpen24h_*`: exact next scheduled rebalance Fedwire-open horizon
     (`tau_t = min{u >= 24 : FedwireOpen(t + u) == 1}`)
3. Observed `BUIDL_eth` DeFiLlama APY 211-day overlap cross-check (`2026-04-04 ~ 2026-10-31`,
   causal D+1 lag, no double-deduction of 20bp fund fee) with per-path liquidation counts.
4. Full-policy and mechanism 5-day + 30-day `Paired Block Bootstrap` (5,000 reps), Leave-One-Out
   crisis sensitivity, Pre/Post-OES announcement split, `2024-11` & `DOGE`/`XRP` exclusion checks,
   final on-ledger `{0, 2, 5, 7.5, 10}%` buffer grid, and fixed-order 2x2 collateral attribution.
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
OES_ANNOUNCE_TS = pd.Timestamp("2025-11-14 00:00:00+00:00")


def _load_binance_mmr_brackets(path: Path = BRACKETS_JSON) -> dict[str, list[tuple[float, float, float]]]:
    """Load exact official Binance USDT-M tiered maintenance margin brackets from committed 2026-12-10 snapshot."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, list[tuple[float, float, float]]] = {}
    for sym, rows in raw["brackets"].items():
        tiers = [(float(r["cap"]), float(r["mmr"]), float(r["cum"])) for r in rows]
        last_cap, last_rate, last_cum = tiers[-1]
        if np.isfinite(last_cap):
            tiers.append((float("inf"), last_rate, last_cum))
        out[sym] = tiers
    return out


# Official 2026-12-10 Binance USDT-M tiered maintenance margin snapshot (applied retrospectively as a scenario)
BINANCE_MMR_BRACKETS: dict[str, list[tuple[float, float, float]]] = _load_binance_mmr_brackets()


def _marginal_mmr_at_notional(sym: str, notional_usd: float) -> float:
    for cap_usd, rate, _ in BINANCE_MMR_BRACKETS[sym]:
        if notional_usd <= cap_usd:
            return rate
    return BINANCE_MMR_BRACKETS[sym][-1][1]


# Marginal $2M-notional maintenance margin rate from official 2026-12-10 Binance bracket snapshot
TIER_2M_THETA_F: dict[str, float] = {sym: _marginal_mmr_at_notional(sym, 2e6) for sym in SYMBOLS}


def load_observed_buidl_hourly(
    clock: pd.DatetimeIndex, csv_path: Path = RWA_CSV, max_stale_days: int = 4
) -> pd.Series:
    """Load strictly causal D+1 lagged observed `BUIDL_eth` DeFiLlama daily APY onto hourly clock.

    DeFiLlama `apy_pct` for `BUIDL_eth` is already net of BlackRock's 20bp fund management fee.
    Enforces `tolerance=Timedelta(days=max_stale_days)` so stale APY values are never reused silently.
    """
    raw = pd.read_csv(csv_path)
    sub = raw[raw["pool_label"] == "BUIDL_eth"].copy()
    if sub.empty:
        raise RuntimeError(f"No BUIDL_eth rows found in {csv_path}")
    sub["date"] = pd.to_datetime(sub["date_utc"], utc=True)
    sub = sub.sort_values("date").drop_duplicates("date", keep="last")
    sub["available_at"] = sub["date"] + pd.Timedelta(days=1)
    sub["apy"] = sub["apy_pct"].astype(float) / 100.0
    aligned = pd.merge_asof(
        pd.DataFrame({"time": clock}),
        sub[["available_at", "apy"]].rename(columns={"available_at": "time"}),
        on="time",
        direction="backward",
        tolerance=pd.Timedelta(days=max_stale_days),
    )
    if aligned["apy"].isna().any():
        raise ValueError("Observed BUIDL_eth APY contains NaN or stale gap inside overlap window")
    apy_s = pd.Series(aligned["apy"].to_numpy(dtype=float), index=clock, dtype=float)
    return pd.Series(np.expm1(np.log1p(apy_s.clip(lower=0.0)) / HOURS_PER_YEAR), index=clock, dtype=float)


def prepare_tiered_krestenko_schedules(ctx: dict, *, histories: dict | None = None) -> dict:
    """Recompute Krestenko schedules using per-coin `$2M` marginal tier MMR for 1d, closed_only, and next_rebal_open."""
    clock = ctx["clock"]
    h_fw = ctx["h_fedwire"]
    h_fw_next = ctx["h_fedwire_next_open"]
    h_24 = pd.Series(24.0, index=clock, dtype=float)
    h_3 = pd.Series(3.0, index=clock, dtype=float)

    from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels

    if histories is None:
        histories = load_asset_panels()
    lev_sched: dict[str, dict[str, pd.Series]] = {
        "kr_1d": {},
        "kr_fedwire": {},
        "kr_fedwire_next_open": {},
    }
    feas_sched: dict[str, dict[str, pd.Series]] = {
        "kr_1d": {},
        "kr_fedwire": {},
        "kr_fedwire_next_open": {},
    }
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
        a_fw_next = _solve_alpha_grid(sig_daily, h_fw_next, eps=0.001, stress=1.5, theta_f=tf)
        a_l_raw = _solve_alpha_grid(sig_daily, h_3, eps=1e-4, stress=1.5, theta_f=tf)

        feas_sched["kr_1d"][sym] = (a_1d <= 0.50).astype(bool)
        feas_sched["kr_fedwire"][sym] = (a_fw <= 0.50).astype(bool)
        feas_sched["kr_fedwire_next_open"][sym] = (a_fw_next <= 0.50).astype(bool)

        lev_1d = ((1.0 - a_1d) / a_1d).clip(lower=1.0, upper=4.0)
        lev_fw = ((1.0 - a_fw) / a_fw).clip(lower=1.0, upper=4.0)
        lev_fw_next = ((1.0 - a_fw_next) / a_fw_next).clip(lower=1.0, upper=4.0)

        lev_sched["kr_1d"][sym] = lev_1d
        lev_sched["kr_fedwire"][sym] = lev_fw
        lev_sched["kr_fedwire_next_open"][sym] = lev_fw_next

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
    symbols: list[str] | tuple[str, ...] = SYMBOLS,
    signal_mode: str = "zero_cross",
    use_raw_funding_events: bool = False,
) -> dict[str, pd.DataFrame]:
    if signal_mode not in ("zero_cross", "he_daily", "ou_cost_amort", "simple_carry"):
        raise ValueError(f"Unsupported signal_mode: {signal_mode}")
    out = {}
    for sym in symbols:
        p = _attach_impact_cols(ctx["base_panels"][sym].loc[s_ts:e_ts], ctx["bar_stats"][sym])
        if signal_mode == "simple_carry":
            # Always seek the hedge, even through negative funding. Risk gates apply below.
            p["enter_raw"] = True
            p["exit_raw"] = False
        elif signal_mode == "he_daily":
            hs = ctx["he_signals"][sym].loc[s_ts:e_ts]
            p["enter_raw"] = hs["enter_raw"].astype(bool)
            p["exit_raw"] = hs["exit_raw"].astype(bool)
        elif signal_mode == "ou_cost_amort":
            osig = ctx["ou_signals"][sym].loc[s_ts:e_ts]
            p["enter_raw"] = osig["enter_raw"].astype(bool)
            p["exit_raw"] = osig["exit_raw"].astype(bool)
        else:
            p["enter_raw"] = p["enter_raw"].astype(bool)
            p["exit_raw"] = p["exit_raw"].astype(bool)
        if use_raw_funding_events:
            p["funding_events"] = ctx["funding_events_map"][sym].loc[s_ts:e_ts]

        if lkey == "fixed4":
            p["leverage"] = 4.0
            p["enter"] = p["enter_raw"]
            p["exit"] = p["exit_raw"]
        elif lkey == "prior_fixed":
            assert fixed_lev_val is not None
            p["leverage"] = float(fixed_lev_val)
            p["enter"] = p["enter_raw"]
            p["exit"] = p["exit_raw"]
        else:
            p["leverage"] = tiered["lev_schedules"][lkey][sym].loc[s_ts:e_ts]
            feas = tiered["feasible_schedules"][lkey][sym].loc[s_ts:e_ts]
            p["enter"] = p["enter_raw"] & feas
            p["exit"] = p["exit_raw"] | (~feas)
        if use_al:
            tf = TIER_2M_THETA_F[sym]
            al = tiered["alpha_l_map"][sym].loc[s_ts:e_ts]
            at = 1.0 / (1.0 + p["leverage"])
            p["alpha_lower"] = np.minimum(al, np.maximum(tf / (1.0 + tf) + 0.01, at - 0.015))
        out[sym] = p
    return out


def _assert_raw_signal_identity(
    pmap: dict[str, pd.DataFrame],
    ctx: dict,
    s_ts: pd.Timestamp,
    e_ts: pd.Timestamp,
    signal_mode: str = "zero_cross",
) -> None:
    """Guarantee zero raw-signal divergence across all compared collateral/control policies."""
    for sym, p in pmap.items():
        if signal_mode == "simple_carry":
            if not p["enter_raw"].all() or p["exit_raw"].any():
                raise AssertionError(f"Unexpected timing filter for {sym} under {signal_mode}")
            continue
        if signal_mode == "he_daily":
            ref = ctx["he_signals"][sym].loc[s_ts:e_ts]
        elif signal_mode == "ou_cost_amort":
            ref = ctx["ou_signals"][sym].loc[s_ts:e_ts]
        else:
            ref = ctx["base_panels"][sym].loc[s_ts:e_ts]
        if not (p["enter_raw"].equals(ref["enter_raw"]) and p["exit_raw"].equals(ref["exit_raw"])):
            raise AssertionError(f"Raw signal mismatch detected for {sym} under {signal_mode}")


def _summarize_onledger_run(
    bko: pd.DataFrame,
    ords: pd.DataFrame,
    bk0: pd.DataFrame | None,
    nyrs: float,
    pass_cagr: float,
    window_name: str,
    policy_label: str,
    buffer_pct: float = 5.0,
) -> dict:
    oes_net = float((bko.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
    usdt_net = float((bk0.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0) if bk0 is not None else float("nan")
    mdd_onledger = float((bko.nav / bko.nav.cummax().clip(lower=1.0) - 1.0).min() * 100.0)
    n_liqs, n_days = _liquidation_episodes(ords)
    n_em = int((ords["kind"] == "emergency_deleverage").sum())
    exec_mask = ~ords["kind"].isin(["rejected", "liquidation"]) if len(ords) else pd.Series(dtype=bool)
    n_trades = int(exec_mask.sum()) if len(ords) else 0
    n_entries = int((ords["kind"] == "enter").sum()) if len(ords) else 0
    n_exits = int((ords["kind"] == "exit").sum()) if len(ords) else 0
    if len(ords) and n_trades > 0:
        eo = ords.loc[exec_mask]
        px_s = eo["perp_price"].where(eo["perp_price"].notna(), eo["spot_price"]).astype(float)
        # Annualized one-leg traded notional / initial capital (multiples per year)
        ann_turnover_x = float((eo["qty"].astype(float).abs() * px_s).sum() / max(nyrs, 1e-9))
    else:
        ann_turnover_x = 0.0
    total_cost_pct = float(bko["fees"].sum() * 100.0)
    act = bko["crypto_short"] > 1e-12
    active_pct = float(act.mean() * 100.0)
    real_lev = (
        float((bko.loc[act, "crypto_short"] / np.maximum(bko.loc[act, "margin"], 1e-12)).mean())
        if act.any()
        else 0.0
    )
    end_uf = bko["end_underfunded_target_margin"]
    max_uf_pct = float((end_uf / np.maximum(bko["nav"], 1e-12)).max() * 100.0)
    return {
        "window": window_name,
        "buffer_pct": round(buffer_pct, 1),
        "policy": policy_label,
        "active_pct": round(active_pct, 1),
        "realized_active_lev": round(real_lev, 2),
        "passive_cagr_pct": round(pass_cagr, 2),
        "usdt_onledger10m_cagr_pct": round(usdt_net, 2) if np.isfinite(usdt_net) else np.nan,
        "oes_onledger10m_cagr_pct": round(oes_net, 2),
        "vs_passive_pp": round(oes_net - pass_cagr, 2),
        "vs_usdt_pp": round(oes_net - usdt_net, 2) if np.isfinite(usdt_net) else np.nan,
        "mdd_onledger10m_pct": round(mdd_onledger, 2),
        "liqs": n_liqs,
        "crash_days": n_days,
        "n_trades": n_trades,
        "n_entries": n_entries,
        "n_exits": n_exits,
        "n_emerg_trades": n_em,
        "ann_turnover_x": round(ann_turnover_x, 2),
        "total_cost_pct": round(total_cost_pct, 2),
        "rejections": int(bko["rejections"].sum()),
        "shortfall_hours": int((bko["margin_shortfall"] > 1e-12).sum()),
        "end_underfunded_hours": int((end_uf > 1e-12).sum()),
        "max_underfunded_pct": round(max_uf_pct, 2),
        "missing_price_emerg_deferrals": int(bko["missing_price_emerg_deferrals"].sum()),
    }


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


def _fixed_order_attribution(
    bk_base: pd.DataFrame,
    token_h: pd.Series,
    cust_25bp_h: float,
    nyrs: float,
    window_name: str,
    policy_label: str,
) -> dict:
    """Complete 4-cell fixed-order 2x2 collateral yield attribution holding exact order path & principal fixed."""
    r_net = token_h.loc[bk_base.index] - cust_25bp_h
    idle_inc = float((bk_base["idle_accrual_base"] * r_net).sum())
    # Use exact posted collateral principal (`margin_accrual_base`), never MtM PnL equity.
    margin_inc = float((bk_base["margin_accrual_base"] * r_net).sum())
    base_nav_end = float(bk_base["nav"].iloc[-1])
    base_cagr = float((base_nav_end ** (1.0 / nyrs) - 1.0) * 100.0)
    idle_cagr = float(((base_nav_end + idle_inc) ** (1.0 / nyrs) - 1.0) * 100.0)
    margin_cagr = float(((base_nav_end + margin_inc) ** (1.0 / nyrs) - 1.0) * 100.0)
    full_cagr = float(((base_nav_end + idle_inc + margin_inc) ** (1.0 / nyrs) - 1.0) * 100.0)
    tot_inc = idle_inc + margin_inc
    return {
        "window": window_name,
        "policy": policy_label,
        "usdt_fixed_path_cagr_pct": round(base_cagr, 2),
        "idle_only_fixed_path_cagr_pct": round(idle_cagr, 2),
        "margin_only_fixed_path_cagr_pct": round(margin_cagr, 2),
        "full_oes_fixed_path_cagr_pct": round(full_cagr, 2),
        "idle_yield_cum_bp": round(idle_inc * 10000.0, 1),
        "margin_yield_cum_bp": round(margin_inc * 10000.0, 1),
        "total_yield_cum_bp": round(tot_inc * 10000.0, 1),
        "margin_share_pct": round(margin_inc / tot_inc * 100.0, 1) if tot_inc > 1e-12 else 0.0,
    }


def _market_funding_rates(events: dict[str, pd.Series], windows: list[tuple]) -> pd.DataFrame:
    """Sum signed settlements per coin, then annualize over calendar hours including non-events."""
    hourly = pd.DataFrame({
        sym: series.map(lambda settlements: sum(rate for _, rate, _ in settlements))
        for sym, series in events.items()
    })
    rows = []
    for window, start, end in windows:
        panel = hourly.loc[start:end]
        if not panel.index.equals(pd.date_range(start, end, freq="h")) or not np.isfinite(panel).all().all():
            raise ValueError("Incomplete hourly funding calendar")
        for period, block in [("full", panel), *panel.groupby(panel.index.year)]:
            rates = block.mean() * HOURS_PER_YEAR * 100
            rows.append({
                "window": window, "period": str(period),
                "start_utc": block.index[0].isoformat(), "end_utc": block.index[-1].isoformat(),
                "hours": len(block), "equal_weight_apr_pct": rates.mean(),
                **{f"{sym}_apr_pct": rate for sym, rate in rates.items()},
            })
    return pd.DataFrame(rows)


def _funding_attribution(
    book: pd.DataFrame, token_h: pd.Series, window: str, signal: str, policy: str, aum_usd: float,
    *, allow_zero_exposure: bool = False,
) -> dict:
    """Link hourly contributions to CAGR and price the terminal cash gap on the original short path."""
    if book.empty or not book.index.equals(token_h.index) or not np.isfinite(token_h).all():
        raise ValueError("Passive and strategy hours must match")
    columns = ["nav", "crypto_short", "funding", "fees", "idle_yield", "margin_yield"]
    if not np.isfinite(book[columns]).all().all():
        raise ValueError("Nonfinite funding attribution inputs")
    nav = book.nav
    short_years = book.crypto_short.sum() / HOURS_PER_YEAR
    zero_invalid = short_years < 0 if allow_zero_exposure else short_years <= 0
    if zero_invalid or (book.crypto_short < 0).any() or (nav <= 0).any() or (token_h <= -1).any():
        raise ValueError("Need positive wealth and short exposure to quote a funding rate")

    # Both paths start at NAV 1. Use the limiting ratio of one for zero-return hours and years.
    prior = nav.shift(fill_value=1.0)
    ret = (nav / prior - 1).to_numpy()
    log_ret = np.log1p(ret)
    ann_log = log_ret.mean() * HOURS_PER_YEAR
    cagr = np.expm1(ann_log)
    link = np.divide(log_ret, ret, out=np.ones_like(ret), where=ret != 0)
    link *= cagr / ann_log if ann_log != 0 else 1.0
    flows = pd.DataFrame({
        "funding": book.funding, "fees": -book.fees, "net_yield": book.idle_yield + book.margin_yield,
    })
    flows["other"] = nav - prior - flows.sum(axis=1)
    contributions = flows.div(prior, axis=0).mul(link, axis=0).mean() * HOURS_PER_YEAR * 100
    np.testing.assert_allclose(contributions.sum(), cagr * 100, atol=1e-8, rtol=0)

    # Keep trades, costs and liquidations fixed. Do not reinvest the hypothetical difference.
    passive_end = (1.0 + token_h).prod()
    passive_cagr = passive_end ** (HOURS_PER_YEAR / len(book)) - 1
    gap = passive_end - nav.iloc[-1]
    funding = book.funding.sum()
    return {
        "window": window, "signal_mode": signal, "policy": policy,
        "oes_cagr_pct": cagr * 100, "passive_cagr_pct": passive_cagr * 100,
        "excess_cagr_pp": (cagr - passive_cagr) * 100,
        **{f"{k}_cagr_pp": v for k, v in contributions.items()},
        "mean_short_nav_pct": (book.crypto_short / nav).mean() * 100,
        "short_usd_years": short_years * aum_usd, "funding_usd": funding * aum_usd,
        "required_funding_usd": (funding + gap) * aum_usd, "passive_minus_oes_end_usd": gap * aum_usd,
        "held_funding_apr_pct": funding / short_years * 100 if short_years > 0 else float("nan"),
        "breakeven_funding_apr_pct": (funding + gap) / short_years * 100 if short_years > 0 else float("nan"),
    }


def run_conference_validation(directory: Path = OUT, write_outputs: bool = True) -> dict[str, pd.DataFrame]:
    """Run all audit-hardened on-ledger conference validations and save CSV tables."""
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    wire = ctx["wire"]
    token_h = ctx["token_h"]
    no_yield = ctx["no_yield"]
    cust_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))
    aum_10m = 10e6
    taker_fees = (0.0010, 0.0005)  # configs/crypto_arb.toml taker assumption (10bp spot, 5bp perp)

    # Causal pre-sample realized active leverage under on-ledger $10M + 2026-12-10 tiered MMR
    pre_s, pre_e = START, pd.Timestamp("2024-03-31 23:00Z")
    pm_pre = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, pre_s, pre_e)
    _assert_raw_signal_identity(pm_pre, ctx, pre_s, pre_e, signal_mode="zero_cross")
    bk_pre, _ = simulate_common_capital(
        pm_pre, set(), token_h.loc[pre_s:pre_e], wire.loc[pre_s:pre_e],
        buffer=0.05, cap=0.25, margin_haircut=0.02, margin_yield_on=True,
        margin_yield_equities=True, custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
        release_collateral_to_token_when_wire_closed=True,
    )
    np.testing.assert_allclose(bk_pre[ACCT_COLS].sum(axis=1), bk_pre.nav, rtol=0.0, atol=1e-9)
    act_pre = bk_pre["crypto_short"] > 1e-12
    if not act_pre.any():
        raise RuntimeError("Pre-sample active leverage calculation found zero active hours")
    prior_lev = float(
        np.clip((bk_pre.loc[act_pre, "crypto_short"] / np.maximum(bk_pre.loc[act_pre, "margin"], 1e-12)).mean(), 1.0, 4.0)
    )

    # 1. Core on-ledger $10M + 2026-12-10 Binance tiered MMR + both Fedwire horizons + lag & taker sensitivities
    # Tuple: (label, lkey, use_al, em_on, em_lag, em_taker_fees)
    specs = [
        ("Fixed_4x", "fixed4", False, True, 0, None),
        ("PriorWin_Fixed_Snapshot", "prior_fixed", False, True, 0, None),
        ("Krestenko_Fedwire_NoAlphaL", "kr_fedwire", False, True, 0, None),
        ("Krestenko_Fedwire_TopUpOnly", "kr_fedwire", True, False, 0, None),
        ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True, True, 0, None),
        ("Krestenko_Fedwire_AlphaL_EmergLag1h", "kr_fedwire", True, True, 1, None),
        ("Krestenko_Fedwire_AlphaL_EmergTaker", "kr_fedwire", True, True, 0, taker_fees),
        ("Krestenko_Fedwire_NextOpen24h_NoAlphaL", "kr_fedwire_next_open", False, True, 0, None),
        ("Krestenko_Fedwire_NextOpen24h_TopUpOnly", "kr_fedwire_next_open", True, False, 0, None),
        ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open", True, True, 0, None),
        ("Krestenko_Fedwire_NextOpen24h_AlphaL_EmergLag1h", "kr_fedwire_next_open", True, True, 1, None),
        ("Krestenko_1d_NoAlphaL", "kr_1d", False, True, 0, None),
        ("Krestenko_1d_TopUpOnly", "kr_1d", True, False, 0, None),
        ("Krestenko_1d_AlphaL", "kr_1d", True, True, 0, None),
        ("Krestenko_1d_AlphaL_EmergLag1h", "kr_1d", True, True, 1, None),
    ]

    windows = [
        ("Main_PostBUIDL_2.6yr_24Apr_26Oct", pd.Timestamp("2024-04-01 00:00Z"), END),
        ("Stress_PreBUIDL_3.0yr_21Apr_24Mar", START, pd.Timestamp("2024-03-31 23:00Z")),
    ]

    market_funding_df = _market_funding_rates(ctx["funding_events_map"], windows)
    funding_rows: list[dict] = []
    real_rows: list[dict] = []
    liq_event_rows: list[dict] = []
    run_cache: dict[tuple[str, str], tuple[pd.Series, pd.DataFrame]] = {}
    usdt_bk_cache: dict[tuple[str, str], pd.DataFrame] = {}
    for w_name, s_ts, e_ts in windows:
        sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        nyrs = len(sub_t) / HOURS_PER_YEAR
        pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
        for label, lkey, use_al, em_on, em_lag, em_tfees in specs:
            if lkey == "prior_fixed" and w_name.startswith("Stress_PreBUIDL"):
                continue
            pmap = _build_realistic_panels(ctx, tiered, lkey, use_al, s_ts, e_ts, fixed_lev_val=prior_lev)
            _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode="zero_cross")
            bk0, _ = simulate_common_capital(
                pmap, set(), sub_0, sub_w, buffer=0.05, cap=0.25,
                rebalance_deadband=0.20, emergency_deleverage_on=em_on,
                crypto_fill_lag_bars=0, emergency_fill_lag_bars=em_lag,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
                emergency_taker_fees=em_tfees,
            )
            np.testing.assert_allclose(bk0[ACCT_COLS].sum(axis=1), bk0.nav, rtol=0.0, atol=1e-9)
            bko, ords = simulate_common_capital(
                pmap, set(), sub_t, sub_w, buffer=0.05, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                emergency_deleverage_on=em_on, crypto_fill_lag_bars=0, emergency_fill_lag_bars=em_lag,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
                release_collateral_to_token_when_wire_closed=True,
                emergency_taker_fees=em_tfees,
            )
            np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
            real_rows.append(
                _summarize_onledger_run(bko, ords, bk0, nyrs, pass_cagr, w_name, label, buffer_pct=5.0)
            )
            run_cache[(w_name, label)] = (bko["nav"], ords)
            if label == "Krestenko_Fedwire_AlphaL":
                funding_rows.append(_funding_attribution(bko, sub_t, w_name, "zero_cross", label, aum_10m))
            if label in ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_NextOpen24h_AlphaL"):
                usdt_bk_cache[(w_name, label)] = bk0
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

    # 2. Observed BUIDL_eth APY 211-day overlap cross-check (2026-04-04 ~ 2026-10-31)
    ov_s = pd.Timestamp("2026-04-04 00:00:00+00:00")
    ov_e = END
    ov_clock = pd.date_range(ov_s, ov_e, freq="h", name="time")
    ov_wire = wire.loc[ov_s:ov_e]
    ov_proxy_h = token_h.loc[ov_s:ov_e]
    ov_obs_h = load_observed_buidl_hourly(ov_clock)
    ov_zero_h = no_yield.loc[ov_s:ov_e]
    ov_pmap = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, ov_s, ov_e)
    _assert_raw_signal_identity(ov_pmap, ctx, ov_s, ov_e, signal_mode="zero_cross")

    buidl_rows: list[dict] = []
    for src_name, r_h in [("DTB3_minus_20bp_Proxy", ov_proxy_h), ("Observed_BUIDL_eth_APY", ov_obs_h)]:
        pass_0bp = float(((1.0 + r_h).prod() - 1.0) * 100.0)
        pass_25bp = float(((1.0 + (r_h - cust_25bp_h)).prod() - 1.0) * 100.0)
        bk_u, o_u = simulate_common_capital(
            ov_pmap, set(), ov_zero_h, ov_wire, buffer=0.05, cap=0.25,
            rebalance_deadband=0.20, mmr_brackets=BINANCE_MMR_BRACKETS,
            aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
        )
        np.testing.assert_allclose(bk_u[ACCT_COLS].sum(axis=1), bk_u.nav, rtol=0.0, atol=1e-9)
        bk_idle, o_idle = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.0, margin_yield_on=False, custody_fee_hourly=0.0,
            rebalance_deadband=0.20, mmr_brackets=BINANCE_MMR_BRACKETS,
            aum_usd=aum_10m, on_ledger_impact_aum=aum_10m, impact_y=0.7,
            release_collateral_to_token_when_wire_closed=True,
        )
        np.testing.assert_allclose(bk_idle[ACCT_COLS].sum(axis=1), bk_idle.nav, rtol=0.0, atol=1e-9)
        bk_oes25, o_oes25 = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
            mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
            on_ledger_impact_aum=aum_10m, impact_y=0.7,
            release_collateral_to_token_when_wire_closed=True,
        )
        np.testing.assert_allclose(bk_oes25[ACCT_COLS].sum(axis=1), bk_oes25.nav, rtol=0.0, atol=1e-9)
        bk_oes0, o_oes0 = simulate_common_capital(
            ov_pmap, set(), r_h, ov_wire, buffer=0.05, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=0.0, rebalance_deadband=0.20,
            mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
            on_ledger_impact_aum=aum_10m, impact_y=0.7,
            release_collateral_to_token_when_wire_closed=True,
        )
        np.testing.assert_allclose(bk_oes0[ACCT_COLS].sum(axis=1), bk_oes0.nav, rtol=0.0, atol=1e-9)
        r_u = float((bk_u.nav.iloc[-1] - 1.0) * 100.0)
        r_idle = float((bk_idle.nav.iloc[-1] - 1.0) * 100.0)
        r_oes25 = float((bk_oes25.nav.iloc[-1] - 1.0) * 100.0)
        r_oes0 = float((bk_oes0.nav.iloc[-1] - 1.0) * 100.0)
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
                "usdt_liqs": _liquidation_episodes(o_u)[0],
                "idle_liqs": _liquidation_episodes(o_idle)[0],
                "oes25_liqs": _liquidation_episodes(o_oes25)[0],
                "oes0_liqs": _liquidation_episodes(o_oes0)[0],
                "liqs": _liquidation_episodes(o_oes25)[0],
            }
        )
    buidl_df = pd.DataFrame(buidl_rows)

    # 3. 5-day AND 30-day Paired Block Bootstrap (5,000 reps) + Leave-One-Out Crisis Sensitivity
    boot_rows: list[dict] = []
    loo_rows: list[dict] = []
    for w_name, _, _ in windows:
        pairs = [
            ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_TopUpOnly"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_NoAlphaL"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Fixed_4x"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Krestenko_Fedwire_NextOpen24h_TopUpOnly"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Krestenko_Fedwire_NextOpen24h_NoAlphaL"),
            ("Krestenko_1d_AlphaL", "Fixed_4x"),
            ("Krestenko_1d_AlphaL", "Krestenko_1d_TopUpOnly"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_1d_AlphaL"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Krestenko_Fedwire_AlphaL"),
        ]
        if w_name == "Main_PostBUIDL_2.6yr_24Apr_26Oct":
            pairs.append(("Krestenko_Fedwire_AlphaL", "PriorWin_Fixed_Snapshot"))
            pairs.append(("Krestenko_Fedwire_NextOpen24h_AlphaL", "PriorWin_Fixed_Snapshot"))
        for block_d in (5, 30):
            for pa, pb in pairs:
                na, oa = run_cache[(w_name, pa)]
                nb, ob = run_cache[(w_name, pb)]
                res_b = _paired_block_bootstrap(na, nb, oa, ob, block_days=block_d, n_boot=5000, seed=42)
                boot_rows.append({"window": w_name, "block_days": block_d, "policy_a": pa, "policy_b": pb, **res_b})

        if w_name == "Main_PostBUIDL_2.6yr_24Apr_26Oct":
            for pa, pb in [
                ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_TopUpOnly"),
                ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
                ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Fixed_4x"),
                ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Krestenko_Fedwire_NextOpen24h_TopUpOnly"),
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

    # 4. P1-3: On-ledger tiered-MMR buffer grid `{0, 2, 5, 7.5, 10}%`
    buf_rows: list[dict] = []
    for w_name, s_ts, e_ts in windows:
        sub_t, sub_w = token_h.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        nyrs = len(sub_t) / HOURS_PER_YEAR
        pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
        for label, lkey in [
            ("Krestenko_Fedwire_AlphaL", "kr_fedwire"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open"),
        ]:
            pmap = _build_realistic_panels(ctx, tiered, lkey, True, s_ts, e_ts)
            _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode="zero_cross")
            for buf in (0.0, 0.02, 0.05, 0.075, 0.10):
                bko, ords = simulate_common_capital(
                    pmap, set(), sub_t, sub_w, buffer=buf, cap=0.25,
                    margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                    custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                    mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                    on_ledger_impact_aum=aum_10m, impact_y=0.7,
                    release_collateral_to_token_when_wire_closed=True,
                )
                np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
                buf_rows.append(
                    _summarize_onledger_run(bko, ords, None, nyrs, pass_cagr, w_name, label, buffer_pct=buf * 100.0)
                )
    buffer_grid_df = pd.DataFrame(buf_rows)

    # 5. P1-2: Pre/Post Binance OES announcement split + 2024-11 & DOGE/XRP exclusion sensitivities
    sub_excl_rows: list[dict] = []
    main_s, main_e = pd.Timestamp("2024-04-01 00:00Z"), END
    sub_windows = [
        ("PreOES_24Apr_25Nov13", main_s, pd.Timestamp("2025-11-13 23:00Z")),
        ("PostOES_25Nov14_26Oct", OES_ANNOUNCE_TS, main_e),
    ]
    for sw_name, s_ts, e_ts in sub_windows:
        sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        nyrs = len(sub_t) / HOURS_PER_YEAR
        pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
        for label, lkey, use_al, em_on in [
            ("Fixed_4x", "fixed4", False, True),
            ("Krestenko_Fedwire_TopUpOnly", "kr_fedwire", True, False),
            ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True, True),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open", True, True),
        ]:
            pmap = _build_realistic_panels(ctx, tiered, lkey, use_al, s_ts, e_ts)
            _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode="zero_cross")
            bk0, _ = simulate_common_capital(
                pmap, set(), sub_0, sub_w, buffer=0.05, cap=0.25,
                rebalance_deadband=0.20, emergency_deleverage_on=em_on,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
            )
            np.testing.assert_allclose(bk0[ACCT_COLS].sum(axis=1), bk0.nav, rtol=0.0, atol=1e-9)
            bko, ords = simulate_common_capital(
                pmap, set(), sub_t, sub_w, buffer=0.05, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                emergency_deleverage_on=em_on,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
                release_collateral_to_token_when_wire_closed=True,
            )
            np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
            sub_excl_rows.append(
                _summarize_onledger_run(bko, ords, bk0, nyrs, pass_cagr, sw_name, label, buffer_pct=5.0)
            )

    # Post-hoc full-month 2024-11 daily log-return exclusion (same excluded dates for both strategy and passive)
    pass_nav_main = (1.0 + token_h.loc[main_s:main_e]).cumprod()
    d_pass = pass_nav_main.resample("1D").last().dropna()
    lr_pass = np.log(d_pass / d_pass.shift(1).fillna(1.0))
    keep_pass_exnov = ~((d_pass.index >= pd.Timestamp("2024-11-01", tz="UTC")) & (d_pass.index <= pd.Timestamp("2024-11-30", tz="UTC")))
    pass_cagr_exnov = float(np.expm1(lr_pass.loc[keep_pass_exnov].mean() * 365.0) * 100.0)
    for label in ("Fixed_4x", "Krestenko_Fedwire_TopUpOnly", "Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_NextOpen24h_AlphaL"):
        nav_s, ords_s = run_cache[("Main_PostBUIDL_2.6yr_24Apr_26Oct", label)]
        d_nav = nav_s.resample("1D").last().dropna()
        lr = np.log(d_nav / d_nav.shift(1).fillna(1.0))
        keep_exnov = ~((d_nav.index >= pd.Timestamp("2024-11-01", tz="UTC")) & (d_nav.index <= pd.Timestamp("2024-11-30", tz="UTC")))
        cagr_exnov = float(np.expm1(lr.loc[keep_exnov].mean() * 365.0) * 100.0)
        liqs_exnov = ords_s[ords_s["kind"] == "liquidation"]
        if len(liqs_exnov):
            fts = pd.to_datetime(liqs_exnov["fill_ts"], utc=True)
            liqs_exnov = liqs_exnov[~((fts >= pd.Timestamp("2024-11-01", tz="UTC")) & (fts < pd.Timestamp("2024-12-01", tz="UTC")))]
        sub_excl_rows.append(
            {
                "window": "Main_Excl_2024Nov_DailyReturnExcl",
                "buffer_pct": 5.0,
                "policy": label,
                "active_pct": np.nan,
                "realized_active_lev": np.nan,
                "passive_cagr_pct": round(pass_cagr_exnov, 2),
                "usdt_onledger10m_cagr_pct": np.nan,
                "oes_onledger10m_cagr_pct": round(cagr_exnov, 2),
                "vs_passive_pp": round(cagr_exnov - pass_cagr_exnov, 2),
                "vs_usdt_pp": np.nan,
                "mdd_onledger10m_pct": np.nan,
                "liqs": int(len(liqs_exnov)),
                "crash_days": int(pd.to_datetime(liqs_exnov["fill_ts"], utc=True).dt.floor("D").nunique()) if len(liqs_exnov) else 0,
                "n_trades": np.nan,
                "n_entries": np.nan,
                "n_exits": np.nan,
                "n_emerg_trades": np.nan,
                "ann_turnover_x": np.nan,
                "total_cost_pct": np.nan,
                "rejections": np.nan,
                "shortfall_hours": np.nan,
                "end_underfunded_hours": np.nan,
                "max_underfunded_pct": np.nan,
                "missing_price_emerg_deferrals": np.nan,
            }
        )

    # Full ledger re-run excluding DOGE, XRP, and DOGE+XRP on Main Post-BUIDL
    sub_t_m, sub_w_m = token_h.loc[main_s:main_e], wire.loc[main_s:main_e]
    nyrs_m = len(sub_t_m) / HOURS_PER_YEAR
    pass_m = float(((1.0 + sub_t_m).prod() ** (1.0 / nyrs_m) - 1.0) * 100.0)
    for ex_name, syms_keep in [
        ("Main_Excl_DOGE", [s for s in SYMBOLS if s != "DOGEUSDT"]),
        ("Main_Excl_XRP", [s for s in SYMBOLS if s != "XRPUSDT"]),
        ("Main_Excl_DOGE_XRP", [s for s in SYMBOLS if s not in ("DOGEUSDT", "XRPUSDT")]),
    ]:
        for label, lkey, use_al, em_on in [
            ("Fixed_4x", "fixed4", False, True),
            ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True, True),
        ]:
            pmap = _build_realistic_panels(ctx, tiered, lkey, use_al, main_s, main_e, symbols=syms_keep)
            _assert_raw_signal_identity(pmap, ctx, main_s, main_e, signal_mode="zero_cross")
            bko, ords = simulate_common_capital(
                pmap, set(), sub_t_m, sub_w_m, buffer=0.05, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                emergency_deleverage_on=em_on,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
                release_collateral_to_token_when_wire_closed=True,
            )
            np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
            sub_excl_rows.append(
                _summarize_onledger_run(bko, ords, None, nyrs_m, pass_m, ex_name, label, buffer_pct=5.0)
            )
    subperiod_exclusions_df = pd.DataFrame(sub_excl_rows)

    # 6. P1-6: Fixed-order 2x2 collateral attribution + 24/7 no-Fedwire USDT control
    attr_rows: list[dict] = []
    for w_name, s_ts, e_ts in windows:
        sub_t, sub_0 = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts]
        nyrs = len(sub_t) / HOURS_PER_YEAR
        always_wire = pd.Series(True, index=sub_t.index, dtype=bool)
        for label, lkey in [
            ("Krestenko_Fedwire_AlphaL", "kr_fedwire"),
            ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open"),
        ]:
            bk_u = usdt_bk_cache[(w_name, label)]
            row = _fixed_order_attribution(bk_u, sub_t, cust_25bp_h, nyrs, w_name, label)
            # 24/7 instant-liquidity USDT control (no Fedwire restriction)
            pmap = _build_realistic_panels(ctx, tiered, lkey, True, s_ts, e_ts)
            _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode="zero_cross")
            bk_u24, o_u24 = simulate_common_capital(
                pmap, set(), sub_0, always_wire, buffer=0.05, cap=0.25,
                rebalance_deadband=0.20, emergency_deleverage_on=True,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                on_ledger_impact_aum=aum_10m, impact_y=0.7,
            )
            np.testing.assert_allclose(bk_u24[ACCT_COLS].sum(axis=1), bk_u24.nav, rtol=0.0, atol=1e-9)
            row["usdt_24_7_nofedwire_cagr_pct"] = round(float((bk_u24.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0), 2)
            row["usdt_24_7_nofedwire_liqs"] = _liquidation_episodes(o_u24)[0]
            attr_rows.append(row)
    collateral_attribution_df = pd.DataFrame(attr_rows)

    # 7–8. Run both signal alternatives through the same policies as the Zero baseline.
    signal_specs = [
        ("Fixed_4x", "fixed4", False, True),
        ("Krestenko_Fedwire_NoAlphaL", "kr_fedwire", False, True),
        ("Krestenko_Fedwire_TopUpOnly", "kr_fedwire", True, False),
        ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True, True),
        ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open", True, True),
    ]
    signal_boot_rows: list[dict] = []
    alternatives = {}
    for signal in ("he_daily", "ou_cost_amort"):
        signal_rows: list[dict] = []
        policy_rows: list[dict] = []
        for w_name, s_ts, e_ts in windows:
            sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
            nyrs = len(sub_t) / HOURS_PER_YEAR
            pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
            signal_cache: dict[str, tuple[pd.Series, pd.DataFrame]] = {}
            for label, lkey, use_al, em_on in signal_specs:
                pmap = _build_realistic_panels(
                    ctx, tiered, lkey, use_al, s_ts, e_ts, signal_mode=signal
                )
                _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode=signal)
                bk0, _ = simulate_common_capital(
                    pmap, set(), sub_0, sub_w, buffer=0.05, cap=0.25,
                    rebalance_deadband=0.20, emergency_deleverage_on=em_on,
                    mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                    on_ledger_impact_aum=aum_10m, impact_y=0.7,
                )
                np.testing.assert_allclose(bk0[ACCT_COLS].sum(axis=1), bk0.nav, rtol=0.0, atol=1e-9)
                bko, ords = simulate_common_capital(
                    pmap, set(), sub_t, sub_w, buffer=0.05, cap=0.25,
                    margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                    custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                    emergency_deleverage_on=em_on,
                    mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                    on_ledger_impact_aum=aum_10m, impact_y=0.7,
                    release_collateral_to_token_when_wire_closed=True,
                )
                np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
                signal_rows.append(_summarize_onledger_run(bko, ords, bk0, nyrs, pass_cagr, w_name, label, buffer_pct=5.0))
                signal_cache[label] = (bko["nav"], ords)
                if label == "Krestenko_Fedwire_AlphaL":
                    funding_rows.append(_funding_attribution(bko, sub_t, w_name, signal, label, aum_10m))
            for block_d in (5, 30):
                for pa, pb in [
                    ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
                    ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_TopUpOnly"),
                    ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire_NoAlphaL"),
                    ("Krestenko_Fedwire_NextOpen24h_AlphaL", "Fixed_4x"),
                ]:
                    na, oa = signal_cache[pa]
                    nb, ob = signal_cache[pb]
                    res_b = _paired_block_bootstrap(na, nb, oa, ob, block_days=block_d, n_boot=5000, seed=42)
                    policy_rows.append({"window": w_name, "block_days": block_d, "policy_a": pa, "policy_b": pb, **res_b})
                if signal != "ou_cost_amort":
                    continue
                # Hold the policy fixed. Retain bounds close to zero at sub-bp precision.
                policy = "Krestenko_Fedwire_AlphaL"
                na, oa = signal_cache[policy]
                nb, ob = run_cache[(w_name, policy)]
                signal_boot_rows.append({
                    "window": w_name, "block_days": block_d, "policy": policy,
                    "signal_a": "ou_cost_amort", "signal_b": "zero_cross",
                    **_paired_block_bootstrap(
                        na, nb, oa, ob, block_days=block_d, n_boot=5000, seed=42, cagr_decimals=6
                    ),
                })
        alternatives[signal] = pd.DataFrame(signal_rows), pd.DataFrame(policy_rows)
    he_robustness_df, he_bootstrap_df = alternatives["he_daily"]
    ou_robustness_df, ou_bootstrap_df = alternatives["ou_cost_amort"]
    signal_bootstrap_df = pd.DataFrame(signal_boot_rows)

    # Retain the original no-custody benchmark and show the same custody rate
    # as OES. Compound the hourly net rate as in the observed BUIDL cross-check.
    passive_25bp = {
        name: round(float(np.expm1(np.log1p(token_h.loc[start:end] - cust_25bp_h).mean() * HOURS_PER_YEAR) * 100), 2)
        for name, start, end in windows
    }
    for table in (realistic_df, he_robustness_df, ou_robustness_df):
        table["passive_25bp_cagr_pct"] = table["window"].map(passive_25bp)

    # 9. P0-2: Exact raw Binance millisecond funding timing sensitivity (pre-open vs post-open for offset_ms > 0)
    ft_rows: list[dict] = []
    for sig_mode in ("zero_cross", "he_daily", "ou_cost_amort"):
        for w_name, s_ts, e_ts in windows:
            sub_t, sub_w = token_h.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
            nyrs = len(sub_t) / HOURS_PER_YEAR
            pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
            for label, lkey, use_al in [
                ("Fixed_4x", "fixed4", False),
                ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True),
                ("Krestenko_Fedwire_NextOpen24h_AlphaL", "kr_fedwire_next_open", True),
            ]:
                # The hourly ledger tests solvency at the opening mark. Add an event-price
                # control at offset zero to isolate the ordering effect from this mark choice.
                for ordering in ("hour_pre_open", "event_pre_open", "raw_ms_offset"):
                    pmap = _build_realistic_panels(
                        ctx, tiered, lkey, use_al, s_ts, e_ts,
                        signal_mode=sig_mode, use_raw_funding_events=ordering != "hour_pre_open",
                    )
                    if ordering == "event_pre_open":
                        for panel in pmap.values():
                            panel["funding_events"] = panel["funding_events"].map(
                                lambda events: tuple((0, rate, px) for _, rate, px in events)
                            )
                    _assert_raw_signal_identity(pmap, ctx, s_ts, e_ts, signal_mode=sig_mode)
                    bko, ords = simulate_common_capital(
                        pmap, set(), sub_t, sub_w, buffer=0.05, cap=0.25,
                        margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                        custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
                        mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=aum_10m,
                        on_ledger_impact_aum=aum_10m, impact_y=0.7,
                        release_collateral_to_token_when_wire_closed=True,
                    )
                    np.testing.assert_allclose(bko[ACCT_COLS].sum(axis=1), bko.nav, rtol=0.0, atol=1e-9)
                    row = _summarize_onledger_run(bko, ords, None, nyrs, pass_cagr, w_name, label, buffer_pct=5.0)
                    row["signal_mode"] = sig_mode
                    row["funding_order"] = ordering
                    row["oes_cagr_unrounded_pct"] = float((bko.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
                    ft_rows.append(row)
    funding_timing_df = pd.DataFrame(ft_rows)
    funding_attribution_df = pd.DataFrame(funding_rows)

    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        realistic_df.to_csv(directory / "crypto_onledger_realistic.csv", index=False)
        liq_events_df.to_csv(directory / "crypto_onledger_liq_events.csv", index=False)
        buidl_df.to_csv(directory / "crypto_buidl_observed_crosscheck.csv", index=False)
        boot_df.to_csv(directory / "crypto_onledger_bootstrap.csv", index=False)
        loo_df.to_csv(directory / "crypto_onledger_loo.csv", index=False)
        buffer_grid_df.to_csv(directory / "crypto_onledger_buffer_grid.csv", index=False)
        subperiod_exclusions_df.to_csv(directory / "crypto_onledger_subperiod_and_exclusions.csv", index=False)
        collateral_attribution_df.to_csv(directory / "crypto_onledger_collateral_attribution.csv", index=False)
        he_robustness_df.to_csv(directory / "crypto_onledger_he_robustness.csv", index=False)
        he_bootstrap_df.to_csv(directory / "crypto_onledger_he_bootstrap.csv", index=False)
        ou_robustness_df.to_csv(directory / "crypto_onledger_ou_robustness.csv", index=False)
        ou_bootstrap_df.to_csv(directory / "crypto_onledger_ou_bootstrap.csv", index=False)
        signal_bootstrap_df.to_csv(directory / "crypto_onledger_signal_bootstrap.csv", index=False)
        funding_timing_df.to_csv(directory / "crypto_onledger_funding_timing_sensitivity.csv", index=False)
        market_funding_df.to_csv(directory / "crypto_onledger_market_funding.csv", index=False)
        funding_attribution_df.to_csv(directory / "crypto_onledger_funding_attribution.csv", index=False)

    return {
        "realistic": realistic_df,
        "liq_events": liq_events_df,
        "buidl": buidl_df,
        "bootstrap": boot_df,
        "loo": loo_df,
        "buffer_grid": buffer_grid_df,
        "subperiod_exclusions": subperiod_exclusions_df,
        "collateral_attribution": collateral_attribution_df,
        "he_robustness": he_robustness_df,
        "he_bootstrap": he_bootstrap_df,
        "ou_robustness": ou_robustness_df,
        "ou_bootstrap": ou_bootstrap_df,
        "signal_bootstrap": signal_bootstrap_df,
        "funding_timing": funding_timing_df,
        "market_funding": market_funding_df,
        "funding_attribution": funding_attribution_df,
    }


if __name__ == "__main__":
    res = run_conference_validation()
    print("=== 1. On-Ledger $10M Impact + 2026-12-10 Binance Tiered MMR (Zero-Crossing Baseline, 5% Buffer) ===")
    print(res["realistic"].to_string(index=False))
    print("\n=== 2. Observed BUIDL_eth APY Overlap Cross-Check (2026-04-04 ~ 2026-10-31) ===")
    print(res["buidl"].to_string(index=False))
    print("\n=== 3. On-Ledger 5-Day & 30-Day Paired Block Bootstrap (5,000 reps) ===")
    print(res["bootstrap"].to_string(index=False))
    print("\n=== 4. On-Ledger Tiered-MMR Buffer Grid ({0, 2, 5, 7.5, 10}%) ===")
    print(res["buffer_grid"].to_string(index=False))
    print("\n=== 5. Pre/Post-OES Split & 2024-11 / DOGE / XRP Exclusions ===")
    print(res["subperiod_exclusions"].to_string(index=False))
    print("\n=== 6. Fixed-Order 2x2 Collateral Attribution & 24/7 No-Fedwire USDT Control ===")
    print(res["collateral_attribution"].to_string(index=False))
    print("\n=== 7. He et al. (2026)-Based Daily Signal ===")
    print(res["he_robustness"].to_string(index=False))
    print("\n=== 7b. He et al. (2026)-Based Daily Signal Paired Block Bootstrap ===")
    print(res["he_bootstrap"].to_string(index=False))
    print("\n=== 8. 1st-Order OU Cost-Amortization Band Signal ===")
    print(res["ou_robustness"].to_string(index=False))
    print("\n=== 8b. OU Cost-Amortization Paired Block Bootstrap ===")
    print(res["ou_bootstrap"].to_string(index=False))
    print("\n=== 8c. OU vs Zero-Crossing under the same AlphaL policy ===")
    print(res["signal_bootstrap"].to_string(index=False))
    print("\n=== 9. Raw Binance Millisecond Funding Timing Sensitivity ===")
    print(res["funding_timing"][["signal_mode", "window", "policy", "funding_order", "oes_onledger10m_cagr_pct", "mdd_onledger10m_pct", "liqs"]].to_string(index=False))
    print("\n=== 10. Market funding and fixed-path parity with passive Treasury tokens ===")
    print(res["market_funding"].to_string(index=False))
    print(res["funding_attribution"].to_string(index=False))
