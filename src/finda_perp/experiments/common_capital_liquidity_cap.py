"""2x2 ablation of causal liquidity-proportional caps and rebalance deadbands for institutional capacity.

Addresses the capacity bottleneck identified in `common_capital_capacity_audit.py`
(where naive uniform 15% caps exhaust the 3.85bp/dollar headroom below $10M AUM,
with COIN alone contributing ~31-35% of $10M execution cost) WITHOUT hardcoding
symbol names or using any future volume information (`available_at <= decision_ts < fill_ts`).

Design rules (pre-registered as of 2026-12-08 for prospective post-freeze OOS comparison
starting 2026-12-09 through 2026-12-31 US closes; 2026-11-21..2026-12-08 is warm-up/bridge):
1. Causal per-symbol liquidity cap (`capital_cap`):
   - Equities: strictly prior 20 NYSE trading sessions' close-hour median 1h perp
     `quote_volume` (DST/holiday/early-close aware; bar opening at `s` becomes observable
     at `available_at = s + 1h <= decision_ts`, reindexed onto the exact NYSE session grid
     so missing bars cannot reach back beyond 20 sessions).
   - Cryptos: strictly prior 480 calendar hours' median 1h perp `quote_volume`, queried at
     exact crypto decision time `decision_ts = bar_open - 1ms` so `available_at = s + 1h < decision_ts`.
   - `cap_i(t) = clip(theta * V_hat_i(t-1) * (1 + 1 / L_i(t)) / W_0, 0.0, 0.15)` for reference
     institutional AUM `W_0 = $10M` (`nav = 1`) and pre-specified max 1h POV `theta in {0.15, 0.10}`.
2. Rebalance deadband (`rebalance_deadband = 0.20`):
   - Skip pair resizes on existing open positions when `|q_target - q_old| / q_old < 0.20`;
     entries, exits, and zero-fee margin `top_up()` rescue attempts remain unconditional.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_tradfi import build_nyse_trading_dates_2026, us_market_close_utc
from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask
from finda_perp.experiments.common_capital_capacity_audit import (
    CAP_RAW,
    _attach_bars,
    _evaluate_aum,
    _load_l2_snapshot,
    _load_perp_bar_stats,
    _solve_target_aum,
    _window_orders,
)
from finda_perp.experiments.common_capital_carry import (
    END,
    HOUR,
    HOURS_PER_YEAR,
    OUT,
    _calendar,
    _diagnostics,
    _fixed_order_cells,
    _performance,
    buidl_hourly_return,
    load_crypto_inputs,
    load_equity_inputs,
)
from finda_perp.experiments.common_capital_execution_audit import _mdd, _paired_interval
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols
from finda_perp.strategies.common_capital import simulate_common_capital


def build_causal_liquidity_caps(
    panels: dict[str, pd.DataFrame],
    equity_symbols: set[str],
    bar_stats: dict[str, pd.DataFrame],
    *,
    target_aum_usd: float = 10_000_000.0,
    pov_limit: float = 0.15,
    max_cap: float = 0.15,
    lookback_sessions: int = 20,
    min_sessions: int = 5,
) -> dict[str, pd.Series]:
    """Compute strictly causal (`available_at <= decision_ts < fill_ts`) per-symbol capital caps.

    For each equity close bar at `t` (decision at `15:00 ET`, fill at `16:00 ET`), only
    strictly prior US close bars (`bar_open_ts < t`) enter the trailing median volume.
    For each crypto bar `t`, only strictly prior hourly bars (`bar_open_ts < t`) enter.
    """
    caps: dict[str, pd.Series] = {}
    for sym, panel in panels.items():
        idx = panel.index
        psym = f"{sym}USDT" if sym in equity_symbols else sym
        st = bar_stats[psym].sort_index()
        if st.empty or st.index[-1] < idx[-1] - HOUR:
            raise ValueError(f"Volume stats for {sym} end before panel horizon ({st.index[-1] if not st.empty else None} < {idx[-1] - HOUR})")
        if sym in equity_symbols:
            # Exact NYSE regular-session close-hour bars (DST, holiday, and early-close aware).
            # Extend the NYSE grid through `max(st.index[-1], idx[-1])` so truncated or missing
            # volume files propagate NaN instead of silently carrying forward an expired median.
            start_d = st.index[0].tz_convert("America/New_York").date().isoformat()
            end_d = max(st.index[-1], idx[-1]).tz_convert("America/New_York").date().isoformat()
            nyse_days = build_nyse_trading_dates_2026(start_d, end_d)
            close_bar_opens = pd.DatetimeIndex([us_market_close_utc(d) - HOUR for d in nyse_days])
            close_qvol = st["qvol"].reindex(close_bar_opens)
            # Bar opening at `s` finishes and becomes observable at `available_at = s + HOUR`.
            # With backward merge_asof onto `decision_ts = t`, only bars with `s + HOUR <= t` enter:
            # session d (decision 15:00 ET, fill 16:00 ET) sees strictly prior sessions [d-1 .. d-20].
            trailing_med = close_qvol.rolling(lookback_sessions, min_periods=min_sessions).median()
            # Keep NaN rows intact so missing/insufficient windows raise immediately instead of reusing stale caps.
            prior_ref = pd.DataFrame({"ts": trailing_med.index + HOUR, "vhat": trailing_med.to_numpy()})
            grid = pd.DataFrame({"ts": idx})
            merged = pd.merge_asof(grid, prior_ref, on="ts", direction="backward")
            vhat = pd.Series(merged["vhat"].to_numpy(dtype=float), index=idx)
            if vhat.isna().any():
                raise ValueError(f"Missing causal trailing volume warm-up for {sym}")
        else:
            # Crypto: reindex onto complete continuous hourly grid through `max(st.index[-1], idx[-1])`
            # so dropped/missing/truncated rows cannot carry forward an expired rolling median.
            # Orders for bar `k` are decided at `k - 1ms` (`common_capital.py`), so querying
            # `available_at = s + HOUR` at `idx - 1ms` enforces strict `available_at < decision_ts < fill_ts`.
            full_hr = pd.date_range(st.index[0], max(st.index[-1], idx[-1]), freq="h", tz="UTC")
            win = f"{24 * lookback_sessions}h"
            trailing_med = st["qvol"].reindex(full_hr).rolling(win, min_periods=24).median()
            prior_ref = pd.DataFrame({"ts": trailing_med.index + HOUR, "vhat": trailing_med.to_numpy()})
            grid = pd.DataFrame({"ts": idx - pd.Timedelta(milliseconds=1)})
            merged = pd.merge_asof(grid, prior_ref, on="ts", direction="backward")
            vhat = pd.Series(merged["vhat"].to_numpy(dtype=float), index=idx)
            if vhat.isna().any():
                raise ValueError(f"Missing causal trailing volume warm-up for {sym}")

        lev = panel["leverage"].astype(float)
        # Capital cap so full single-name notional `cap * W0 * L / (L + 1) <= pov_limit * vhat`
        raw_cap = (pov_limit * vhat * (1.0 + 1.0 / lev)) / float(target_aum_usd)
        caps[sym] = raw_cap.clip(lower=0.0, upper=float(max_cap))
    return caps


def _equity_closes(equities: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    """Return agreed US equity close bar-open timestamps and verify zero missing NYSE sessions."""
    cals = [panel.index[panel["is_us_close"]] for panel in equities.values()]
    closes = cals[0]
    if any(not closes.equals(other) for other in cals[1:]):
        raise ValueError("Equity closing calendars disagree")
    if len(closes) < 1:
        raise ValueError("No US equity close bars found in window")
    start_d = closes[0].tz_convert("America/New_York").date().isoformat()
    end_d = closes[-1].tz_convert("America/New_York").date().isoformat()
    expected = pd.DatetimeIndex([us_market_close_utc(d) - HOUR for d in build_nyse_trading_dates_2026(start_d, end_d)])
    if not closes.equals(expected):
        raise ValueError("Equity closing calendar has missing or unexpected NYSE sessions")
    return closes


def run(
    directory: Path = OUT,
    cap_raw: Path = CAP_RAW,
    *,
    end_ts_arg: pd.Timestamp | None = None,
    eval_start_ts: pd.Timestamp | None = None,
    output_prefix: str | None = None,
) -> pd.DataFrame:
    if (eval_start_ts is None) != (end_ts_arg is None):
        raise ValueError("Prospective OOS mode requires both eval_start_ts and end_ts_arg")
    prospective_mode = eval_start_ts is not None
    pfx = output_prefix if output_prefix is not None else ("oos_" if prospective_mode else "")
    if prospective_mode and not pfx.strip():
        raise ValueError("Prospective OOS mode requires a non-empty output_prefix to protect historical CSVs")
    # In prospective mode, `end_ts_arg` is the terminal US close timestamp (e.g. 2026-12-31T21:00Z),
    # so the final simulated hourly bar opens at `end_ts_arg - 1h` and closes at `end_ts_arg`.
    run_end = END if end_ts_arg is None else (pd.Timestamp(end_ts_arg) - HOUR)
    crypto = load_crypto_inputs(run_end)
    equities = load_equity_inputs(run_end)
    panels = {**crypto, **equities}
    eq_syms = set(invested_equity_symbols())

    captured_utc, books = _load_l2_snapshot(cap_raw / "l2_depth_snapshot.json")
    share_df = pd.read_csv(cap_raw / "close_hour_5m_share.csv").set_index("symbol")
    share5_map = share_df["med_5m_share"].to_dict()
    eq_perp_syms = {f"{s}USDT" for s in eq_syms}
    bar_stats = _load_perp_bar_stats(sorted(books.keys()), eq_perp_syms)

    # Recent Nov-Dec scale factors (matching capacity_audit.py; crypto stays 1.0)
    sym_liq = pd.read_csv(directory / "capacity_symbol_liquidity.csv")
    recent_scale_map: dict[str, float] = {}
    for r in sym_liq.itertuples(index=False):
        if np.isfinite(r.recent_20d_1h_med_musd) and r.hist_1h_qvol_med_musd > 0:
            recent_scale_map[r.perp_symbol] = float(r.recent_20d_1h_med_musd / r.hist_1h_qvol_med_musd)
        else:
            recent_scale_map[r.perp_symbol] = 1.0

    if not prospective_mode:
        closes = _calendar(equities)
        clock = next(iter(panels.values())).index
        token = buidl_hourly_return(clock)
        no_yield = pd.Series(0.0, index=clock)
        wire = pd.Series(build_fedwire_hourly_mask(pd.Series(clock)), index=clock)
        rf = next(iter(panels.values())).rf_h
        session_nav = pd.read_csv(directory / "session_nav.csv", parse_dates=["close_ts"])
        benchmark = (
            session_nav.loc[session_nav.strategy.eq("token_only") & session_nav.collateral.eq("BUIDL")]
            .set_index("close_ts")
            .nav
        )
        start_ts, end_ts = benchmark.index[[0, -1]]
    else:
        # Prospective OOS mode: flat cash NAV=1.0 at `eval_start_ts` (e.g. 2026-12-08T21:00Z close).
        # The first simulated hourly bar opens AT `eval_start_ts` (immediately after the start close),
        # so zero pre-start equity entries can execute at `eval_start_ts`.
        eval_start_utc = pd.Timestamp(eval_start_ts) if eval_start_ts is not None else (
            _equity_closes(equities)[0] + HOUR
        )
        panels = {s: p.loc[eval_start_utc:].copy() for s, p in panels.items()}
        equities = {s: panels[s] for s in equities}
        closes = _equity_closes(equities)
        clock = next(iter(panels.values())).index
        token = buidl_hourly_return(clock)
        no_yield = pd.Series(0.0, index=clock)
        wire = pd.Series(build_fedwire_hourly_mask(pd.Series(clock)), index=clock)
        rf = next(iter(panels.values())).rf_h
        # Benchmark includes flat-start anchor `eval_start_utc` (NAV=1.0) followed by every OOS US close.
        token_nav = (1.0 + token).cumprod()
        token_nav.index = clock + HOUR
        close_ends = closes + HOUR
        benchmark = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([eval_start_utc])), token_nav.loc[close_ends]])
        start_ts, end_ts = benchmark.index[[0, -1]]
    passive_return = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)

    caps_15 = build_causal_liquidity_caps(panels, eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)
    caps_10 = (
        None
        if prospective_mode
        else build_causal_liquidity_caps(panels, eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.10, max_cap=0.15)
    )

    def _with_caps(cap_map: dict[str, pd.Series] | None) -> dict[str, pd.DataFrame]:
        if cap_map is None:
            return panels
        return {s: p.assign(capital_cap=cap_map[s]) for s, p in panels.items()}

    designs = [
        ("Baseline_Uniform15_DB0", None, 0.0, np.nan),
        ("LiqCap15_DB0", caps_15, 0.0, 0.15),
        ("Uniform15_DB20", None, 0.20, np.nan),
        ("LiqCap15_DB20", caps_15, 0.20, 0.15),
    ]
    if not prospective_mode:
        designs.append(("LiqCap10_DB20", caps_10, 0.20, 0.10))
    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))
    cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]

    summary_rows = []
    cap_rows = []
    base_close_nav: pd.Series | None = None
    for label, cap_map, db, pov_lim in designs:
        inp = _with_caps(cap_map)
        # 1. Zero-yield reference ledger -> fixed-order two-balance BUIDL attribution
        bk_usdt, ords_usdt = simulate_common_capital(
            inp, set(equities), no_yield, wire, buffer=0.02, cap=0.15, rebalance_deadband=db
        )
        np.testing.assert_allclose(bk_usdt[cols].sum(axis=1), bk_usdt.nav, rtol=0.0, atol=1e-10)
        if not prospective_mode:
            _, periods = _performance(bk_usdt.nav, closes, rf, label, "USDT")
            fixed_cells = pd.DataFrame(_fixed_order_cells(bk_usdt, token, periods, label))
            both_cell = fixed_cells.loc[
                fixed_cells.period.eq("full") & fixed_cells.idle_yield_on & fixed_cells.margin_yield_on
            ].iloc[0]
            zero_yield_ret_pct = float(
                fixed_cells.loc[
                    fixed_cells.period.eq("full") & ~fixed_cells.idle_yield_on & ~fixed_cells.margin_yield_on,
                    "period_return_pct",
                ].iloc[0]
            )
            hourly_win = bk_usdt.loc[start_ts - HOUR : end_ts - HOUR].copy()
            rates_win = buidl_hourly_return(hourly_win.index)
            earnings = ((hourly_win.idle_accrual_base + hourly_win.margin_accrual_base) * rates_win).cumsum()
            nav_both = hourly_win.nav + (earnings - earnings.iloc[0])
            nav_both.index = hourly_win.index + HOUR
            close_nav = nav_both.loc[benchmark.index]
            base_nav = float(close_nav.iloc[0])
            both_ret_pct = float((close_nav.iloc[-1] / base_nav - 1.0) * 100.0)
            np.testing.assert_allclose(both_ret_pct, float(both_cell.period_return_pct), rtol=0.0, atol=1e-10)
            idle_int_bp = float(both_cell.idle_interest_bp)
            margin_int_bp = float(both_cell.margin_interest_bp)
            win_fees_bp = float(hourly_win.iloc[1:].fees.sum() / base_nav * 10_000.0)
            diag = _diagnostics(bk_usdt, start_ts - HOUR, end_ts - HOUR)
        else:
            # Flat-start prospective OOS: every bar in `bk_usdt` belongs to (start_ts, end_ts], anchored at NAV=1.0.
            hourly_win = bk_usdt.loc[start_ts : end_ts - HOUR].copy()
            rates_win = buidl_hourly_return(hourly_win.index)
            idle_inc = hourly_win.idle_accrual_base * rates_win
            margin_inc = hourly_win.margin_accrual_base * rates_win
            nav_both_bars = hourly_win.nav + (idle_inc + margin_inc).cumsum()
            nav_both_bars.index = hourly_win.index + HOUR
            nav_both = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([start_ts])), nav_both_bars])
            close_nav = nav_both.loc[benchmark.index]
            base_nav = 1.0
            zero_yield_ret_pct = float((hourly_win.nav.iloc[-1] / base_nav - 1.0) * 100.0)
            both_ret_pct = float((close_nav.iloc[-1] / base_nav - 1.0) * 100.0)
            idle_int_bp = float(idle_inc.sum() / base_nav * 10_000.0)
            margin_int_bp = float(margin_inc.sum() / base_nav * 10_000.0)
            win_fees_bp = float(hourly_win.fees.sum() / base_nav * 10_000.0)
            diag = _diagnostics(bk_usdt, start_ts, end_ts - HOUR)
        prem_bp = float((close_nav.iloc[-1] / base_nav - 1.0 - passive_return) * 10_000.0)
        ci_lo, ci_hi = _paired_interval(close_nav, benchmark, block=5)
        if base_close_nav is None:
            base_close_nav = close_nav.copy()
            diff_base_bp, diff_base_lo, diff_base_hi = 0.0, 0.0, 0.0
        else:
            base_ret = float(base_close_nav.iloc[-1] / base_close_nav.iloc[0] - 1.0)
            diff_base_bp = float((close_nav.iloc[-1] / base_nav - 1.0 - base_ret) * 10_000.0)
            diff_base_lo, diff_base_hi = _paired_interval(close_nav, base_close_nav, block=5)
        total_dep_pct = float(
            ((hourly_win.spot_value + hourly_win.margin + hourly_win.haircut_lock) / hourly_win.nav).mean() * 100.0
        )

        # 2. On-ledger OES (2% haircut, 25bp/yr custody)
        bk_oes, _ = simulate_common_capital(
            inp,
            set(equities),
            token,
            wire,
            buffer=0.02,
            cap=0.15,
            margin_haircut=0.02,
            margin_yield_on=True,
            margin_yield_equities=True,
            custody_fee_hourly=custody_25bp_h,
            rebalance_deadband=db,
        )
        np.testing.assert_allclose(bk_oes[cols].sum(axis=1), bk_oes.nav, rtol=0.0, atol=1e-10)
        if not prospective_mode:
            _, oes_periods = _performance(bk_oes.nav, closes, rf, label, "OES_2h_25bp")
            oes_ret_pct = float(next(r for r in oes_periods if r["period"] == "full")["period_return_pct"])
            oes_win = bk_oes.loc[start_ts - HOUR : end_ts - HOUR]
            oes_base_nav = float(oes_win.nav.iloc[0])
        else:
            oes_win = bk_oes.loc[start_ts : end_ts - HOUR]
            oes_base_nav = 1.0
            oes_ret_pct = float((oes_win.nav.iloc[-1] / oes_base_nav - 1.0) * 100.0)
        oes_liqs = int(oes_win["liquidations"].sum())
        oes_shortfall_bp = float(oes_win["margin_shortfall"].sum() / oes_base_nav * 10_000.0)

        # 3. Exact window orders & capacity evaluation (matching execution_audit & capacity_audit identically)
        tr_df = _attach_bars(_window_orders(ords_usdt, start_ts, end_ts), bar_stats)
        turnover = float((tr_df["spot_notional_nav"].sum() + tr_df["perp_notional_nav"].sum()) / base_nav)
        be_bp_per_dollar = prem_bp / turnover if turnover > 0 else float("nan")
        pov_10m_pct = (
            (tr_df["perp_notional_nav"].to_numpy(dtype=float) / base_nav * 10e6)
            / np.maximum(tr_df["qvol"].to_numpy(dtype=float), 1.0)
            * 100.0
        )
        p50_pov_10m = float(np.median(pov_10m_pct)) if len(pov_10m_pct) else 0.0
        p90_pov_10m = float(np.percentile(pov_10m_pct, 90)) if len(pov_10m_pct) else 0.0

        # Evaluate across key capacity models (Hist 1h Y=0.5/0.7, Recent Nov-Dec Y=0.7, Live L2 Sweep)
        eval_models = [
            ("Hist_1h_Sqrt_Y05_Spot0", "hist_1h", 0.5, 0.0),
            ("Hist_1h_Sqrt_Y07_Spot0", "hist_1h", 0.7, 0.0),
            ("Hist_1h_Sqrt_Y07_Spot1bp", "hist_1h", 0.7, 1.0),
            ("Recent_NovDec_1h_Sqrt_Y07_Spot0", "recent_1h", 0.7, 0.0),
            ("Live_L2_OffHours_Sweep_Spot0", "l2_sweep", 0.0, 0.0),
            ("Live_L2_OffHours_Sweep_Spot1bp", "l2_sweep", 0.0, 1.0),
        ]
        m_out: dict[str, dict] = {}
        for mlabel, mkind, yc, sp_bp in eval_models:
            ev10 = _evaluate_aum(tr_df, base_nav, 10e6, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            ev5 = _evaluate_aum(tr_df, base_nav, 5e6, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            be_aum = _solve_target_aum(tr_df, base_nav, prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            half_aum = _solve_target_aum(tr_df, base_nav, 0.5 * prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            m_out[mlabel] = {
                "ev10": ev10,
                "ev5": ev5,
                "be_musd": be_aum / 1e6,
                "half_musd": half_aum / 1e6,
            }
            cap_rows.append(
                {
                    "design": label,
                    "model": mlabel,
                    "turnover_both_legs_nav": turnover,
                    "premium_over_passive_bp": prem_bp,
                    "breakeven_bp_per_dollar": be_bp_per_dollar,
                    "extra_bp_per_dollar_at_5m": (ev5["extra_cost_bp_start_nav"] / turnover) if turnover > 0 else float("nan"),
                    "extra_bp_per_dollar_at_10m": (ev10["extra_cost_bp_start_nav"] / turnover) if turnover > 0 else float("nan"),
                    "net_premium_at_5m_bp": prem_bp - ev5["extra_cost_bp_start_nav"],
                    "net_premium_at_10m_bp": prem_bp - ev10["extra_cost_bp_start_nav"],
                    "half_alpha_aum_musd": half_aum / 1e6,
                    "breakeven_aum_musd": be_aum / 1e6,
                    "max_1h_pov_at_10m_pct": ev10["max_1h_pov_pct"],
                    "orders_above_10pct_1h_pov_at_10m": ev10["orders_above_10pct_1h_pov"],
                    "book_exhausted_at_10m": ev10["book_exhausted_orders"],
                    "top_cost_symbol_at_10m": ev10["top_cost_symbol"],
                    "top_cost_share_at_10m_pct": ev10["top_cost_share_pct"],
                }
            )

        summary_rows.append(
            {
                "design": label,
                "pov_limit": pov_lim,
                "rebalance_deadband": db,
                "zero_yield_ret_pct": zero_yield_ret_pct,
                "both_yield_ret_pct": both_ret_pct,
                "oes_2h_25bp_ret_pct": oes_ret_pct,
                "premium_over_passive_bp": prem_bp,
                "ci95_low_pp": ci_lo,
                "ci95_high_pp": ci_hi,
                "diff_vs_base_bp": diff_base_bp,
                "diff_vs_base_ci95_lo_pp": diff_base_lo,
                "diff_vs_base_ci95_hi_pp": diff_base_hi,
                "close_mdd_pct": _mdd(close_nav),
                "hourly_mdd_pct": _mdd(nav_both),
                "window_fills": int(len(tr_df)),
                "turnover_both_legs_nav": turnover,
                "window_fees_bp": win_fees_bp,
                "breakeven_bp_per_dollar": be_bp_per_dollar,
                "liquidations": int(diag["liquidations"]),
                "oes_liquidations": oes_liqs,
                "oes_margin_shortfall_bp": oes_shortfall_bp,
                "rejections": int(diag["rejections"]),
                "mean_total_deployed_pct": total_dep_pct,
                "mean_equity_deployed_pct": float(diag["mean_equity_deployed_pct"]),
                "mean_token_pct": float(diag["mean_token_pct"]),
                "idle_interest_bp": idle_int_bp,
                "margin_interest_bp": margin_int_bp,
                "hist_y07_extra_cost_10m_bp": m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "hist_y07_net_10m_bp": prem_bp - m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "hist_y07_be_musd": m_out["Hist_1h_Sqrt_Y07_Spot0"]["be_musd"],
                "hist_y05_be_musd": m_out["Hist_1h_Sqrt_Y05_Spot0"]["be_musd"],
                "recent_y07_net_10m_bp": prem_bp - m_out["Recent_NovDec_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "recent_y07_be_musd": m_out["Recent_NovDec_1h_Sqrt_Y07_Spot0"]["be_musd"],
                "l2_sweep_net_10m_bp": prem_bp - m_out["Live_L2_OffHours_Sweep_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "l2_sweep_be_musd": m_out["Live_L2_OffHours_Sweep_Spot0"]["be_musd"],
                "coin_mean_cap_pct": float(cap_map["COIN"].loc[hourly_win.index].mean() * 100.0) if cap_map else 15.0,
                "p50_1h_pov_10m_pct": p50_pov_10m,
                "p90_1h_pov_10m_pct": p90_pov_10m,
                "max_1h_pov_10m_pct": m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["max_1h_pov_pct"],
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    cap_df = pd.DataFrame(cap_rows)
    sum_df.to_csv(directory / f"{pfx}liquidity_cap_ablation_summary.csv", index=False)
    cap_df.to_csv(directory / f"{pfx}liquidity_cap_ablation_capacity.csv", index=False)
    return sum_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--cap-raw", type=Path, default=CAP_RAW)
    parser.add_argument("--eval-start", type=str, default=None, help="Optional UTC close timestamp for prospective OOS flat start")
    parser.add_argument("--end-ts", type=str, default=None, help="Optional UTC terminal US close timestamp for prospective OOS end")
    parser.add_argument("--output-prefix", type=str, default=None, help="Optional filename prefix (defaults to 'oos_' in prospective mode)")
    args = parser.parse_args()
    df = run(
        args.directory,
        args.cap_raw,
        end_ts_arg=pd.Timestamp(args.end_ts) if args.end_ts else None,
        eval_start_ts=pd.Timestamp(args.eval_start) if args.eval_start else None,
        output_prefix=args.output_prefix,
    )
    print(
        df[
            [
                "design",
                "both_yield_ret_pct",
                "oes_2h_25bp_ret_pct",
                "turnover_both_legs_nav",
                "breakeven_bp_per_dollar",
                "liquidations",
                "hist_y07_net_10m_bp",
                "hist_y07_be_musd",
                "recent_y07_be_musd",
                "l2_sweep_net_10m_bp",
                "l2_sweep_be_musd",
                "max_1h_pov_10m_pct",
            ]
        ].to_string(index=False)
    )
