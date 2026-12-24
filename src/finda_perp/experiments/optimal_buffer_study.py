"""M3 Cash Buffer Study on the OU Common-Capital Crypto Ledger.

Evaluates the frozen protocol (`optimal_buffer_protocol.py`) across:
  - Stress (2021-04-01 .. 2024-03-31, DTB3 - 20bp matching crypto_dynamic_collateral.py)
  - Main (2024-04-01 .. 2026-10-31, DTB3 - 20bp matching crypto_dynamic_collateral.py)
  - USYC_Published (2025-07-25 .. 2026-10-31, 464d exact Ethereum USYC oracle NAV)
  - USYC_Published_UniformAccrual (464d USYC continuous-accrual economic sensitivity,
    eliminating Monday lump-sum weekend-sweep oracle-timing artifacts with exact NAV conservation)

Policies compared under Official Fedwire transfer constraints:
  - Static grid: 0.0%, 2.0%, 5.0% (baseline), 7.5%, 10.0%
  - Dynamic_Q99: strictly causal volatility x Fedwire-closure quantile buffer b_t*
  - Static_PriorMean: causal prior-window realized-mean-cash matched static control
  - Static_SameMean_ExPost: ex-post same-window realized-mean-cash matched static control
    (calibrated via bisection on realized cash fraction so residual cash mismatch is minimal)

Plus Cash-Arrival Sensitivity (`instant_24x7_pool` vs `official_fedwire`, holding the
Krestenko_Fedwire_AlphaL leverage schedule fixed) and per-policy liquidation audit log.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.collateral.token_reports import hourly_returns, load_reports
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.crypto_conference_validation import (
    BINANCE_MMR_BRACKETS,
    _assert_raw_signal_identity,
    _build_realistic_panels,
    _summarize_onledger_run,
    prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS,
    HOURS_PER_YEAR,
    OUT,
    SYMBOLS,
    _paired_block_bootstrap,
    prepare_crypto_context,
)
from finda_perp.experiments.crypto_token_carry import custodian_hourly
from finda_perp.experiments.optimal_buffer_protocol import (
    AUM_USD_BASE,
    BASELINE_BUFFER,
    BOOTSTRAP_BLOCK_DAYS,
    BOOTSTRAP_REPS,
    CAP_PER_SYMBOL,
    CUSTODY_BP_BASE,
    DYNAMIC_BUFFER_SPEC,
    ES_ALPHA,
    HAIRCUT_BASE,
    IMPACT_Y_BASE,
    PRE_USYC_PRIOR_WINDOW,
    REBALANCE_DEADBAND,
    STATIC_BUFFER_GRID,
    STUDY_WINDOWS,
    build_extended_fedwire_series,
    compute_causal_dynamic_buffer,
    count_shortfall_episodes,
    expected_shortfall_daily,
    usyc_uniform_accrual_hourly,
)
from finda_perp.strategies.common_capital import simulate_common_capital

DIRECTORY = OUT.parent / "optimal_buffer_study"
SIGNAL = "ou_cost_amort"


def _build_mark_close_frame(histories: dict[str, pd.DataFrame]) -> pd.DataFrame:
    cols = {}
    for sym in SYMBOLS:
        h = histories[sym].set_index("time")
        mc = h["M_close"].fillna(h["F_close"]).astype(float)
        cols[sym] = mc
    return pd.DataFrame(cols).sort_index()


def _run_ou_ledger(
    panels: dict[str, pd.DataFrame],
    token_h: pd.Series,
    wire: pd.Series,
    *,
    buffer: float = BASELINE_BUFFER,
    buffer_series: pd.Series | None = None,
    custody_h: float | None = None,
    haircut: float = HAIRCUT_BASE,
    oes: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ch = custodian_hourly(CUSTODY_BP_BASE) if custody_h is None else float(custody_h)
    book, orders = simulate_common_capital(
        panels,
        set(),
        token_h if oes else token_h * 0.0,
        wire,
        buffer=buffer,
        buffer_series=buffer_series,
        cap=CAP_PER_SYMBOL,
        margin_haircut=haircut if oes else 0.0,
        margin_yield_on=oes,
        custody_fee_hourly=ch if oes else 0.0,
        rebalance_deadband=REBALANCE_DEADBAND,
        emergency_deleverage_on=True,
        mmr_brackets=BINANCE_MMR_BRACKETS,
        aum_usd=AUM_USD_BASE,
        on_ledger_impact_aum=AUM_USD_BASE,
        impact_y=IMPACT_Y_BASE,
        release_collateral_to_token_when_wire_closed=oes,
    )
    np.testing.assert_allclose(book[ACCT_COLS].sum(axis=1), book.nav, rtol=0, atol=1e-9)
    if len(orders):
        planned = orders[orders.kind.isin(["enter", "exit", "resize", "emergency_deleverage"])]
        if len(planned) and not (planned.decision_ts < planned.fill_ts).all():
            raise ValueError("Noncausal execution detected in buffer study")
    return book, orders


def _calibrate_static_buffer_to_realized_cash(
    panels: dict[str, pd.DataFrame],
    token_h: pd.Series,
    wire: pd.Series,
    target_realized_cash: float,
    custody_h: float,
    n_iter: int = 6,
) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    """Find scalar static buffer whose realized mean cash/NAV closely matches `target_realized_cash`."""
    lo, hi = max(0.0, target_realized_cash * 0.70), min(0.20, max(target_realized_cash * 1.60, 0.05))
    best_b = float(target_realized_cash)
    best_bk, best_ords = _run_ou_ledger(panels, token_h, wire, buffer=best_b, custody_h=custody_h)
    best_rc = float((best_bk["cash"] / np.maximum(best_bk["nav"], 1e-12)).mean())
    best_err = abs(best_rc - target_realized_cash)
    if best_rc < target_realized_cash:
        lo = best_b
    else:
        hi = best_b
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        bk, ords = _run_ou_ledger(panels, token_h, wire, buffer=mid, custody_h=custody_h)
        rc = float((bk["cash"] / np.maximum(bk["nav"], 1e-12)).mean())
        err = abs(rc - target_realized_cash)
        if err < best_err:
            best_b, best_bk, best_ords, best_err = mid, bk, ords, err
        if rc < target_realized_cash:
            lo = mid
        else:
            hi = mid
    return float(best_b), best_bk, best_ords


def _extract_liquidation_rows(
    orders: pd.DataFrame, window: str, arrival_mode: str, policy: str
) -> list[dict]:
    if not len(orders):
        return []
    liqs = orders[orders["kind"] == "liquidation"]
    if not len(liqs):
        return []
    return [
        {
            "window": window,
            "arrival_mode": arrival_mode,
            "policy": policy,
            "fill_ts": str(r.fill_ts),
            "symbol": str(r.symbol),
            "qty": round(float(r.qty), 6),
            "perp_price": round(float(r.perp_price), 6),
        }
        for r in liqs.itertuples()
    ]


def _summarize_buffer_run(
    book: pd.DataFrame,
    orders: pd.DataFrame,
    token_h: pd.Series,
    custody_h: float,
    passive_cagr: float,
    window: str,
    arrival_mode: str,
    policy_label: str,
    target_mean_pct: float,
    is_expost_control: bool = False,
) -> dict:
    nyrs = len(token_h) / HOURS_PER_YEAR
    base_stats = _summarize_onledger_run(
        book, orders, None, nyrs, passive_cagr, window, policy_label, buffer_pct=target_mean_pct
    )
    n_ep, n_sf_days = count_shortfall_episodes(book["margin_shortfall"])
    es_975 = expected_shortfall_daily(book["nav"], alpha=ES_ALPHA)
    # Use exact pre-sweep cash accrual base (same valuation point as idle_accrual_base)
    cash_base = book["cash_accrual_base"] if "cash_accrual_base" in book.columns else book["cash"]
    gross_forgone_bp_yr = float((cash_base * token_h).sum() / max(nyrs, 1e-9) * 1e4)
    custody_saved_bp_yr = float((cash_base * custody_h).sum() / max(nyrs, 1e-9) * 1e4)
    net_forgone_bp_yr = gross_forgone_bp_yr - custody_saved_bp_yr
    mean_cash_pct = float((book["cash"] / np.maximum(book["nav"], 1e-12)).mean() * 100.0)
    mean_token_pct = float((book["token"] / np.maximum(book["nav"], 1e-12)).mean() * 100.0)
    cum_shortfall_pct_hrs = float((book["margin_shortfall"] / np.maximum(book["nav"], 1e-12)).sum() * 100.0)
    peak_shortfall_pct = float((book["margin_shortfall"] / np.maximum(book["nav"], 1e-12)).max() * 100.0)
    oes_cagr = float((book.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
    return {
        "window": window,
        "arrival_mode": arrival_mode,
        "policy": policy_label,
        "is_expost_control": bool(is_expost_control),
        "target_buffer_mean_pct": round(target_mean_pct, 3),
        "realized_cash_mean_pct": round(mean_cash_pct, 3),
        "realized_token_mean_pct": round(mean_token_pct, 3),
        "passive_cagr_pct": round(passive_cagr, 3),
        "oes_cagr_pct": round(oes_cagr, 3),
        "vs_passive_pp": round(oes_cagr - passive_cagr, 3),
        "mdd_pct": round(float((book.nav / book.nav.cummax().clip(lower=1.0) - 1.0).min() * 100.0), 3),
        "es_975_daily_pct": round(es_975, 4),
        "liqs": int(base_stats["liqs"]),
        "crash_days": int(base_stats["crash_days"]),
        "n_emerg_trades": int(base_stats["n_emerg_trades"]),
        "rejections": int(base_stats["rejections"]),
        "shortfall_episodes": int(n_ep),
        "shortfall_days": int(n_sf_days),
        "shortfall_hours": int(base_stats["shortfall_hours"]),
        "cum_shortfall_pct_nav_hours": round(cum_shortfall_pct_hrs, 4),
        "peak_shortfall_pct_nav": round(peak_shortfall_pct, 4),
        "end_underfunded_hours": int(base_stats["end_underfunded_hours"]),
        "max_underfunded_pct": round(float(base_stats["max_underfunded_pct"]), 3),
        "gross_forgone_yield_bp_yr": round(gross_forgone_bp_yr, 2),
        "custody_saved_on_cash_bp_yr": round(custody_saved_bp_yr, 2),
        "net_forgone_yield_bp_yr": round(net_forgone_bp_yr, 2),
        "active_pct": float(base_stats["active_pct"]),
        "ann_turnover_x": float(base_stats["ann_turnover_x"]),
        "total_cost_pct": float(base_stats["total_cost_pct"]),
    }


def run(directory: Path = DIRECTORY) -> dict[str, pd.DataFrame]:
    histories = load_asset_panels()
    mark_close_frame = _build_mark_close_frame(histories)
    ctx = prepare_crypto_context(histories=histories)
    tiered = prepare_tiered_krestenko_schedules(ctx, histories=histories)
    reports, _ = load_reports()
    custody_h = custodian_hourly(CUSTODY_BP_BASE)

    # Padded Fedwire calendar extending +/- 7 days beyond full history so boundary weekends see full duration
    wire_ext = build_extended_fedwire_series(ctx["clock"], pad_days=7)

    # Pre-compute causal prior-window matched static target for USYC windows using Pre_USYC_Main only
    pre_s = pd.Timestamp(PRE_USYC_PRIOR_WINDOW[0])
    pre_e = pd.Timestamp(PRE_USYC_PRIOR_WINDOW[1])
    pre_token = ctx["token_h"].loc[pre_s:pre_e]
    pre_wire = wire_ext.reindex(pre_token.index)
    pre_panels = _build_realistic_panels(
        ctx, tiered, "kr_fedwire", True, pre_s, pre_e, signal_mode=SIGNAL, use_raw_funding_events=True
    )
    pre_dyn_buf = compute_causal_dynamic_buffer(mark_close_frame, wire_ext, pre_token.index, DYNAMIC_BUFFER_SPEC)
    pre_book, _ = _run_ou_ledger(pre_panels, pre_token, pre_wire, buffer_series=pre_dyn_buf, custody_h=custody_h)
    pre_usyc_realized_cash = float((pre_book["cash"] / np.maximum(pre_book["nav"], 1e-12)).mean())
    pre_usyc_prior_static_target, _, _ = _calibrate_static_buffer_to_realized_cash(
        pre_panels, pre_token, pre_wire, pre_usyc_realized_cash, custody_h
    )

    summary_rows: list[dict] = []
    paired_rows: list[dict] = []
    arrival_rows: list[dict] = []
    dyn_stats_rows: list[dict] = []
    liq_rows: list[dict] = []
    prior_static_target_by_window: dict[str, float] = {}

    for window_name, start_s, end_s, token_mode in STUDY_WINDOWS:
        s_ts, e_ts = pd.Timestamp(start_s), pd.Timestamp(end_s)
        clock = pd.date_range(s_ts, e_ts, freq="h")
        if token_mode == "usyc_oracle":
            token_h = hourly_returns(reports["USYC"], clock)
        elif token_mode == "usyc_uniform":
            token_h = usyc_uniform_accrual_hourly(reports["USYC"], clock)
        else:
            token_h = ctx["token_h"].loc[s_ts:e_ts]
        wire_fw = wire_ext.reindex(clock)
        wire_24x7 = pd.Series(True, index=clock, dtype=bool)
        nyrs = len(clock) / HOURS_PER_YEAR
        passive = (1.0 + token_h).cumprod()
        passive_cagr = float((passive.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)

        panels = _build_realistic_panels(
            ctx, tiered, "kr_fedwire", True, s_ts, e_ts, signal_mode=SIGNAL, use_raw_funding_events=True
        )
        _assert_raw_signal_identity(panels, ctx, s_ts, e_ts, signal_mode=SIGNAL)

        # 1. Official Fedwire: Static grid
        books_fw: dict[str, pd.DataFrame] = {}
        orders_fw: dict[str, pd.DataFrame] = {}
        for b in STATIC_BUFFER_GRID:
            label = f"Static_{b * 100:.1f}%"
            bk, ords = _run_ou_ledger(panels, token_h, wire_fw, buffer=b, custody_h=custody_h)
            books_fw[label] = bk
            orders_fw[label] = ords
            liq_rows.extend(_extract_liquidation_rows(ords, window_name, "official_fedwire", label))
            summary_rows.append(
                _summarize_buffer_run(
                    bk, ords, token_h, custody_h, passive_cagr, window_name, "official_fedwire", label, b * 100.0
                )
            )

        # 2. Official Fedwire: Causal Dynamic Quantile Buffer
        dyn_buf_fw = compute_causal_dynamic_buffer(mark_close_frame, wire_ext, clock, DYNAMIC_BUFFER_SPEC)
        bk_dyn, ords_dyn = _run_ou_ledger(
            panels, token_h, wire_fw, buffer_series=dyn_buf_fw, custody_h=custody_h
        )
        books_fw["Dynamic_Q99"] = bk_dyn
        orders_fw["Dynamic_Q99"] = ords_dyn
        liq_rows.extend(_extract_liquidation_rows(ords_dyn, window_name, "official_fedwire", "Dynamic_Q99"))
        dyn_mean_cash = float((bk_dyn["cash"] / np.maximum(bk_dyn["nav"], 1e-12)).mean())
        summary_rows.append(
            _summarize_buffer_run(
                bk_dyn,
                ords_dyn,
                token_h,
                custody_h,
                passive_cagr,
                window_name,
                "official_fedwire",
                "Dynamic_Q99",
                float(dyn_buf_fw.mean() * 100.0),
            )
        )
        dyn_stats_rows.append(
            {
                "window": window_name,
                "target_mean_pct": round(float(dyn_buf_fw.mean() * 100.0), 3),
                "target_median_pct": round(float(dyn_buf_fw.median() * 100.0), 3),
                "target_p90_pct": round(float(dyn_buf_fw.quantile(0.90) * 100.0), 3),
                "target_max_pct": round(float(dyn_buf_fw.max() * 100.0), 3),
                "weekday_open_mean_pct": round(float(dyn_buf_fw[wire_fw].mean() * 100.0), 3),
                "weekend_closed_mean_pct": round(float(dyn_buf_fw[~wire_fw].mean() * 100.0), 3),
                "realized_cash_mean_pct": round(dyn_mean_cash * 100.0, 3),
            }
        )

        # 3. Ex-Post Same-Window Equal-Realized-Cash Static Control (bisection-matched on realized cash/NAV)
        matched_same_b, bk_sm, ords_sm = _calibrate_static_buffer_to_realized_cash(
            panels, token_h, wire_fw, dyn_mean_cash, custody_h
        )
        prior_static_target_by_window[window_name] = matched_same_b
        books_fw["Static_SameMean_ExPost"] = bk_sm
        orders_fw["Static_SameMean_ExPost"] = ords_sm
        liq_rows.extend(_extract_liquidation_rows(ords_sm, window_name, "official_fedwire", "Static_SameMean_ExPost"))
        summary_rows.append(
            _summarize_buffer_run(
                bk_sm,
                ords_sm,
                token_h,
                custody_h,
                passive_cagr,
                window_name,
                "official_fedwire",
                "Static_SameMean_ExPost",
                matched_same_b * 100.0,
                is_expost_control=True,
            )
        )

        # 4. Causal Prior-Window Realized-Cash-Matched Static Control
        prior_b: float | None = None
        if window_name == "Main" and "Stress" in prior_static_target_by_window:
            prior_b = prior_static_target_by_window["Stress"]
        elif window_name in ("USYC_Published", "USYC_Published_UniformAccrual"):
            prior_b = pre_usyc_prior_static_target
        if prior_b is not None:
            bk_pm, ords_pm = _run_ou_ledger(panels, token_h, wire_fw, buffer=prior_b, custody_h=custody_h)
            books_fw["Static_PriorMean"] = bk_pm
            orders_fw["Static_PriorMean"] = ords_pm
            liq_rows.extend(_extract_liquidation_rows(ords_pm, window_name, "official_fedwire", "Static_PriorMean"))
            summary_rows.append(
                _summarize_buffer_run(
                    bk_pm,
                    ords_pm,
                    token_h,
                    custody_h,
                    passive_cagr,
                    window_name,
                    "official_fedwire",
                    "Static_PriorMean",
                    prior_b * 100.0,
                    is_expost_control=False,
                )
            )

        # 5. Paired 30-day Moving-Block Bootstrap (MBB30) comparisons
        base_key = f"Static_{BASELINE_BUFFER * 100:.1f}%"
        pairs = [(k, base_key) for k in books_fw if k != base_key]
        if "Static_PriorMean" in books_fw:
            pairs.append(("Dynamic_Q99", "Static_PriorMean"))
        pairs.append(("Dynamic_Q99", "Static_SameMean_ExPost"))
        for pol_a, pol_b in pairs:
            boot = _paired_block_bootstrap(
                books_fw[pol_a]["nav"],
                books_fw[pol_b]["nav"],
                orders_fw[pol_a],
                orders_fw[pol_b],
                block_days=BOOTSTRAP_BLOCK_DAYS,
                n_boot=BOOTSTRAP_REPS,
                cagr_decimals=4,
            )
            paired_rows.append(
                {
                    "window": window_name,
                    "policy_a": pol_a,
                    "policy_b": pol_b,
                    "bootstrap_method": "MBB30",
                    "block_days": BOOTSTRAP_BLOCK_DAYS,
                    **boot,
                }
            )

        # 6. Cash-Arrival Sensitivity: Instant 24/7 USDC Pool (wire_open = True always, fixed leverage schedule)
        if window_name != "USYC_Published_UniformAccrual":
            wire_24x7_ext = pd.Series(True, index=wire_ext.index, dtype=bool)
            for b in (0.00, 0.02, 0.05):
                label = f"Static_{b * 100:.1f}%"
                bk_i, ords_i = _run_ou_ledger(panels, token_h, wire_24x7, buffer=b, custody_h=custody_h)
                liq_rows.extend(_extract_liquidation_rows(ords_i, window_name, "instant_24x7_pool", label))
                arrival_rows.append(
                    _summarize_buffer_run(
                        bk_i, ords_i, token_h, custody_h, passive_cagr, window_name, "instant_24x7_pool", label, b * 100.0
                    )
                )
            # (a) Pure settlement-availability effect: hold Fedwire dynamic buffer schedule fixed
            bk_di_fixed, ords_di_fixed = _run_ou_ledger(
                panels, token_h, wire_24x7, buffer_series=dyn_buf_fw, custody_h=custody_h
            )
            liq_rows.extend(
                _extract_liquidation_rows(ords_di_fixed, window_name, "instant_24x7_pool", "Dynamic_Q99_FixedFWBuf")
            )
            arrival_rows.append(
                _summarize_buffer_run(
                    bk_di_fixed,
                    ords_di_fixed,
                    token_h,
                    custody_h,
                    passive_cagr,
                    window_name,
                    "instant_24x7_pool",
                    "Dynamic_Q99_FixedFWBuf",
                    float(dyn_buf_fw.mean() * 100.0),
                )
            )
            # (b) Re-sized 24/7 dynamic buffer on identically padded full-history wire calendar
            dyn_buf_24x7 = compute_causal_dynamic_buffer(mark_close_frame, wire_24x7_ext, clock, DYNAMIC_BUFFER_SPEC)
            bk_di, ords_di = _run_ou_ledger(
                panels, token_h, wire_24x7, buffer_series=dyn_buf_24x7, custody_h=custody_h
            )
            liq_rows.extend(_extract_liquidation_rows(ords_di, window_name, "instant_24x7_pool", "Dynamic_Q99"))
            arrival_rows.append(
                _summarize_buffer_run(
                    bk_di,
                    ords_di,
                    token_h,
                    custody_h,
                    passive_cagr,
                    window_name,
                    "instant_24x7_pool",
                    "Dynamic_Q99",
                    float(dyn_buf_24x7.mean() * 100.0),
                )
            )

    summary_df = pd.DataFrame(summary_rows)
    b5_map = (
        summary_df[summary_df["policy"] == f"Static_{BASELINE_BUFFER * 100:.1f}%"]
        .set_index("window")["oes_cagr_pct"]
        .to_dict()
    )
    summary_df["vs_buf5_pp"] = (summary_df["oes_cagr_pct"] - summary_df["window"].map(b5_map)).round(3)

    arrival_df = pd.DataFrame(arrival_rows)
    fw_cagr_map = summary_df.set_index(["window", "policy"])["oes_cagr_pct"].to_dict()
    fw_sf_map = summary_df.set_index(["window", "policy"])["shortfall_episodes"].to_dict()
    arrival_df["vs_fedwire_cagr_pp"] = [
        round(
            r["oes_cagr_pct"]
            - fw_cagr_map[(r["window"], "Dynamic_Q99" if r["policy"] == "Dynamic_Q99_FixedFWBuf" else r["policy"])],
            3,
        )
        for _, r in arrival_df.iterrows()
    ]
    arrival_df["fedwire_shortfall_episodes"] = [
        int(fw_sf_map[(r["window"], "Dynamic_Q99" if r["policy"] == "Dynamic_Q99_FixedFWBuf" else r["policy"])])
        for _, r in arrival_df.iterrows()
    ]

    tables = {
        "buffer_grid_summary": summary_df,
        "paired_bootstrap_mbb30": pd.DataFrame(paired_rows),
        "arrival_sensitivity": arrival_df,
        "dynamic_buffer_diagnostics": pd.DataFrame(dyn_stats_rows),
        "liquidation_events": pd.DataFrame(liq_rows),
    }
    directory.mkdir(parents=True, exist_ok=True)
    # Remove stale cbb30 filename if present from earlier run
    stale = directory / "paired_bootstrap_cbb30.csv"
    if stale.exists():
        stale.unlink()
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    out = run()
    for name, df in out.items():
        print(f"\n=== {name} ===")
        print(df.to_string(index=False))
