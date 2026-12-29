"""Cost-aware exit hysteresis ablation on frozen LiqCap15_DB20 (`9636d65` common-capital engine).

Pre-specified 3-specification comparison (zero grid search; changes ONLY the causal `exit` signal):
  - `Exit_0`:       Baseline `LiqCap15_DB20` (`ann_fr_7d_lag <= 0%/yr` equity, `rho <= 0` crypto)
  - `Exit_SymBand`: Primary test — symmetric no-trade corridor reusing existing entry thresholds
                    (`ann_fr_7d_lag <= -3%/yr` equity, `rho <= -c_in` crypto; ZERO new hyperparameters)
  - `Exit_Hold`:    Diagnostic control — signal exit disabled (`exit = False`) after initial entry,
                    preserving VolOnly leverage, LiqCap15, DB20, margin top-ups, liquidations, and terminal close-out.

Primary evaluation (pre-specified prior to running):
  - `$10M` AUM, `Hist_1h_Sqrt_Y07_Spot0` net excess return over Passive BUIDL, plus paired
    5-session circular block bootstrap (10,000 draws) on `$10M` post-impact daily NAV for
    `Exit_SymBand - Exit_0` (bp).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments.common_capital_capacity_audit import (
    CAP_RAW,
    _attach_bars,
    _evaluate_aum,
    _load_l2_snapshot,
    _load_perp_bar_stats,
    _solve_target_aum,
    _window_orders,
    sqrt_impact_bp,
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
from finda_perp.experiments.common_capital_liquidity_cap import (
    _equity_closes,
    build_causal_liquidity_caps,
)
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols
from finda_perp.strategies.arb_replication import FEE_TIERS, KAPPA_ANN, compute_rho
from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask
from finda_perp.strategies.common_capital import simulate_common_capital
from finda_perp.strategies.equity_carry_sim import EquityCarryConfig, load_equity_carry_panel


def build_exit_variants(
    panels: dict[str, pd.DataFrame],
    eq_syms: set[str],
    variant: str,
) -> dict[str, pd.DataFrame]:
    """Return panels with causal `exit` adjusted for `Exit_0`, `Exit_SymBand`, or `Exit_Hold`."""
    if variant not in ("Exit_0", "Exit_SymBand", "Exit_Hold"):
        raise ValueError(f"Unknown exit variant: {variant}")
    if variant == "Exit_0":
        return panels
    if variant == "Exit_Hold":
        return {s: p.assign(exit=False) for s, p in panels.items()}

    # `Exit_SymBand`: symmetric exit threshold reusing exact entry thresholds (`-3%/yr` equity, `-c_in` crypto)
    cfg = EquityCarryConfig(leverage=4.0, use_vol_cap=True)
    spot_fee, perp_fee = FEE_TIERS["low"]
    crypto_thresh = KAPPA_ANN * 2.0 * (spot_fee + perp_fee)
    out: dict[str, pd.DataFrame] = {}
    for sym, panel in panels.items():
        if sym in eq_syms:
            hist = load_equity_carry_panel(sym).set_index("time")
            sig = hist["ann_fr_7d_lag"].reindex(panel.index)
            if sig.loc[panel["is_us_close"]].isna().any():
                raise ValueError(f"Missing causal ann_fr_7d_lag for {sym}")
            # Verify exact match with baseline `enter` / `exit` before constructing symmetric exit
            np.testing.assert_array_equal(
                (panel["is_us_close"] & sig.gt(cfg.enter_ann_fr)).to_numpy(),
                panel["enter"].to_numpy(),
            )
            np.testing.assert_array_equal(
                (panel["is_us_close"] & sig.le(cfg.exit_ann_fr)).to_numpy(),
                panel["exit"].to_numpy(),
            )
            out[sym] = panel.assign(exit=panel["is_us_close"] & sig.le(-cfg.enter_ann_fr))
        else:
            rho = compute_rho(panel["spot_value"], panel["perp_value"], panel["rf_h"] * HOURS_PER_YEAR).shift(1)
            # Verify exact alignment with baseline crypto signal on bars [1:]
            np.testing.assert_array_equal(rho.gt(crypto_thresh).iloc[1:].to_numpy(), panel["enter"].iloc[1:].to_numpy())
            np.testing.assert_array_equal(rho.le(0.0).iloc[1:].to_numpy(), panel["exit"].iloc[1:].to_numpy())
            sym_exit = rho.le(-crypto_thresh).fillna(False)
            out[sym] = panel.assign(exit=sym_exit)
    return out


def _post_impact_close_nav(
    nav_both: pd.Series,
    close_index: pd.DatetimeIndex,
    tr_df: pd.DataFrame,
    books: dict[str, dict],
    aum_usd: float,
    y_coeff: float = 0.7,
    spot_extra_bp: float = 0.0,
) -> pd.Series:
    """Deduct per-order modeled impact costs on exact fill timestamps to build `$10M` post-impact daily NAV."""
    base_nav = float(nav_both.loc[close_index[0]])
    if tr_df.empty:
        return nav_both.loc[close_index].copy()

    # Compute exact per-order cost in NAV units (identical formula to `_evaluate_aum(..., 'hist_1h')`)
    costs_nav = np.zeros(len(tr_df), dtype=float)
    for idx_i, r in enumerate(tr_df.itertuples(index=False)):
        q_usd = float(r.perp_notional_nav) / base_nav * aum_usd
        s_usd = float(r.spot_notional_nav) / base_nav * aum_usd
        hs_bp = float(books[r.perp_sym]["half_spread_bp"])
        p_bp = sqrt_impact_bp(q_usd, float(r.qvol), float(r.vol_1h), hs_bp, y_coeff=y_coeff)
        s_bp = spot_extra_bp if bool(r.is_equity) else (hs_bp + spot_extra_bp)
        c_usd = (q_usd * p_bp + s_usd * s_bp) / 10_000.0
        costs_nav[idx_i] = c_usd / aum_usd * base_nav

    # Map each window fill strictly into its evaluation interval `(close_index[j-1], close_index[j]]` (j >= 1):
    # - When `bar_open_ts` is present (all real `_window_orders` outputs), use `bar_end = bar_open_ts + HOUR`
    #   so equity open-gap liquidations at session boundary `T` map cleanly to `(T, T_next]`.
    # - Fallback for minimal synthetic DataFrames without `bar_open_ts`: equity `side="left"`, crypto `side="right"`.
    close_arr = close_index.to_numpy()
    if "bar_open_ts" in tr_df.columns and tr_df["bar_open_ts"].notna().all():
        bar_end_arr = (pd.DatetimeIndex(tr_df["bar_open_ts"]) + HOUR).to_numpy()
        pos = np.searchsorted(close_arr, bar_end_arr, side="left")
    else:
        fill_arr = pd.DatetimeIndex(tr_df["fill_ts"]).to_numpy()
        is_eq_arr = tr_df["is_equity"].to_numpy(dtype=bool)
        pos = np.where(
            is_eq_arr,
            np.searchsorted(close_arr, fill_arr, side="left"),
            np.searchsorted(close_arr, fill_arr, side="right"),
        )
    pos = np.clip(pos, 1, len(close_index) - 1)
    drag_by_close = np.zeros(len(close_index), dtype=float)
    np.add.at(drag_by_close, pos, costs_nav)
    cum_drag = np.cumsum(drag_by_close)
    # No cost is deducted at the initial anchor close_index[0] (pre-window)
    adj = nav_both.loc[close_index].to_numpy(dtype=float) - cum_drag
    return pd.Series(adj, index=close_index)


def _funding_and_entry_diagnostics(
    bk: pd.DataFrame,
    ords: pd.DataFrame,
    panels: dict[str, pd.DataFrame],
    eq_syms: set[str],
    close_index: pd.DatetimeIndex,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    base_nav: float,
    prospective_mode: bool,
) -> dict[str, float]:
    """Compute negative funding paid, worst consecutive negative-funding spell, and missed equity entries."""
    hourly_flows = bk.loc[start_ts : end_ts - HOUR] if prospective_mode else bk.loc[start_ts - HOUR : end_ts - HOUR].iloc[1:]
    f = hourly_flows["funding"].to_numpy(dtype=float)
    port_net_neg_bp = float(-np.minimum(f, 0.0).sum() / base_nav * 10_000.0)
    pos_rcvd_bp = float(np.maximum(f, 0.0).sum() / base_nav * 10_000.0)
    net_fund_bp = float(f.sum() / base_nav * 10_000.0)

    # Aggregate funding by evaluation session interval `(close_index[j-1], close_index[j]]`
    sess_funding_bp = []
    bar_ends = hourly_flows.index + HOUR
    for j in range(1, len(close_index)):
        mask = (bar_ends > close_index[j - 1]) & (bar_ends <= close_index[j])
        sess_funding_bp.append(float(hourly_flows.loc[mask, "funding"].sum() / base_nav * 10_000.0))

    # Worst consecutive streak of negative net-funding sessions
    worst_len, cur_len = 0, 0
    worst_bp, cur_bp = 0.0, 0.0
    for val in sess_funding_bp:
        if val < -1e-12:
            cur_len += 1
            cur_bp += val
            if cur_bp < worst_bp:
                worst_bp = cur_bp
                worst_len = cur_len
        else:
            cur_len = 0
            cur_bp = 0.0

    # Replay per-symbol open quantity to compute:
    # (a) exact gross per-symbol negative funding paid (without cross-symbol netting), and
    # (b) missed equity entry signals (excluding the final terminal bar where new buys are disabled).
    qty_kinds = {"enter", "resize", "exit", "terminal", "liquidation", "emergency_deleverage"}
    win_ords = _window_orders(ords, start_ts, end_ts, equity_symbols=eq_syms)
    syms = sorted(panels)
    qty_state = {s: 0.0 for s in syms}
    has_bar_col = "bar_open_ts" in ords.columns and ords["bar_open_ts"].notna().all()
    if has_bar_col:
        pre = ords.loc[pd.to_datetime(ords["bar_open_ts"], utc=True) < start_ts]
        for r in pre.itertuples(index=False):
            if r.kind in qty_kinds:
                qty_state[r.symbol] = float(r.short_target)
    else:
        pre = ords[ords["fill_ts"] <= start_ts]
        for r in pre.itertuples(index=False):
            if r.kind in qty_kinds:
                if (r.fill_ts < start_ts) or (r.symbol in eq_syms and r.fill_ts == start_ts):
                    qty_state[r.symbol] = float(r.short_target)

    has_phase_col = "phase" in win_ords.columns and win_ords["phase"].notna().all()
    win_by_bar: dict[pd.Timestamp, list] = {}
    for r in win_ords.itertuples(index=False):
        if r.kind in qty_kinds:
            win_by_bar.setdefault(pd.Timestamp(r.bar_open_ts), []).append(r)

    missed = 0
    gross_neg_paid_nav = 0.0
    replayed_net_nav = 0.0
    last_bar_open = hourly_flows.index[-1]
    for bar_open in hourly_flows.index:
        bar_end = bar_open + HOUR
        bar_orders = win_by_bar.get(bar_open, ())

        def _order_phase(row) -> str:
            if has_phase_col:
                return str(row.phase)
            fts = pd.Timestamp(row.fill_ts)
            if row.kind == "liquidation":
                if fts == bar_open:
                    return "open_liq"
                if fts == bar_end - pd.Timedelta(milliseconds=1):
                    return "intrabar_liq"
                return "post_open_funding_liq"
            if row.kind == "emergency_deleverage":
                return "open_emerg"
            if row.kind == "terminal":
                return "terminal_fill"
            return "close_fill" if row.symbol in eq_syms else "open_fill"

        liq_this_bar: set[str] = set()
        # 0) Open-gap liquidations at bar_open execute BEFORE funding (common_capital.py L756)
        for r in bar_orders:
            if _order_phase(r) == "open_liq":
                qty_state[r.symbol] = float(r.short_target)
                liq_this_bar.add(r.symbol)

        # 1) Lump funding + offset == 0 events accrue BEFORE crypto open fills (L757-L761)
        for s in syms:
            q = qty_state[s]
            if q <= 0.0:
                continue
            ev_list = panels[s].at[bar_open, "funding_events"] if "funding_events" in panels[s].columns else None
            if isinstance(ev_list, (list, tuple)):
                zero_evs = [(int(offset), float(rate), float(price)) for offset, rate, price in ev_list if int(offset) <= 0]
                zero_evs.sort(key=lambda x: x[0])
                for ev_idx, (offset, rate, price) in enumerate(zero_evs):
                    q_cur = qty_state[s]
                    if q_cur <= 0.0:
                        break
                    cf = q_cur * rate * price
                    replayed_net_nav += cf
                    if cf < 0.0:
                        gross_neg_paid_nav += -cf
                    # Apply funding liquidation only if price matches or this is the last event at (s, offset)
                    ev_ts = bar_open + pd.Timedelta(milliseconds=offset)
                    is_last_same_off = (ev_idx + 1 == len(zero_evs)) or (zero_evs[ev_idx + 1][0] != offset)
                    for r in bar_orders:
                        if (
                            r.symbol == s
                            and _order_phase(r) == "open_funding_liq"
                            and pd.Timestamp(r.fill_ts) == ev_ts
                            and (is_last_same_off or np.isclose(float(r.perp_price), price, rtol=1e-9, atol=1e-9))
                        ):
                            qty_state[s] = float(r.short_target)
                            liq_this_bar.add(s)
            else:
                cf = q * float(panels[s].at[bar_open, "funding_cash_per_short_unit"])
                replayed_net_nav += cf
                if cf < 0.0:
                    gross_neg_paid_nav += -cf

        # Post-lump-funding open liquidations + crypto open fills + emergency deleverage + post-emerg liquidations
        for r in bar_orders:
            ph = _order_phase(r)
            if ph in ("open_funding_liq", "open_fill", "open_emerg", "open_post_emerg_liq"):
                qty_state[r.symbol] = float(r.short_target)
                if r.kind == "liquidation":
                    liq_this_bar.add(r.symbol)

        # 2) offset > 0 funding events accrue AFTER crypto open fills in exact offset order (L872)
        post_events = []
        for s in syms:
            if qty_state[s] > 0.0 and "funding_events" in panels[s].columns:
                ev_list = panels[s].at[bar_open, "funding_events"]
                if isinstance(ev_list, (list, tuple)):
                    for offset, rate, price in ev_list:
                        if int(offset) > 0:
                            post_events.append((int(offset), s, float(rate), float(price)))
        post_events.sort(key=lambda x: (x[0], x[1]))
        for ev_idx, (offset, s, rate, price) in enumerate(post_events):
            q_cur = qty_state[s]
            if q_cur <= 0.0:
                continue
            cf = q_cur * rate * price
            replayed_net_nav += cf
            if cf < 0.0:
                gross_neg_paid_nav += -cf
            ev_ts = bar_open + pd.Timedelta(milliseconds=offset)
            is_last_same = (
                ev_idx + 1 == len(post_events)
                or post_events[ev_idx + 1][0] != offset
                or post_events[ev_idx + 1][1] != s
            )
            for r in bar_orders:
                if (
                    r.symbol == s
                    and _order_phase(r) == "post_open_funding_liq"
                    and pd.Timestamp(r.fill_ts) == ev_ts
                    and (is_last_same or np.isclose(float(r.perp_price), price, rtol=1e-9, atol=1e-9))
                ):
                    qty_state[s] = float(r.short_target)
                    liq_this_bar.add(s)

        # 3) Intrabar high-mark liquidations at bar_end - 1ms execute BEFORE equity close auction (L873)
        for r in bar_orders:
            if _order_phase(r) == "intrabar_liq":
                qty_state[r.symbol] = float(r.short_target)
                liq_this_bar.add(r.symbol)

        # 4) Equity close auction & terminal close-out at bar_end (L1001, L1035)
        flat_enters: set[str] = set()
        if bar_open < last_bar_open:
            flat_enters = {
                s
                for s in eq_syms
                if s not in liq_this_bar
                and bool(panels[s].at[bar_open, "is_us_close"])
                and bool(panels[s].at[bar_open, "enter"])
                and not bool(panels[s].at[bar_open, "exit"])
                and qty_state[s] <= 0.0
            }
        filled_enters: set[str] = set()
        for r in bar_orders:
            ph = _order_phase(r)
            if ph in ("close_fill", "terminal_fill"):
                qty_state[r.symbol] = float(r.short_target)
                if r.symbol in eq_syms and r.kind == "enter":
                    filled_enters.add(r.symbol)
        missed += len(flat_enters - filled_enters)

    replayed_net_bp = float(replayed_net_nav / base_nav * 10_000.0)
    np.testing.assert_allclose(replayed_net_bp, net_fund_bp, rtol=0.0, atol=1e-6)
    gross_neg_bp = float(gross_neg_paid_nav / base_nav * 10_000.0)
    assert gross_neg_bp + 1e-9 >= port_net_neg_bp

    return {
        "gross_neg_funding_paid_bp": gross_neg_bp,
        "port_net_neg_funding_bp": port_net_neg_bp,
        "pos_funding_rcvd_bp": pos_rcvd_bp,
        "net_funding_bp": net_fund_bp,
        "worst_neg_spell_sessions": int(worst_len),
        "worst_neg_spell_bp": float(worst_bp),
        "missed_entry_signals": int(missed),
    }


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
    pfx = output_prefix if output_prefix is not None else ("oos_exit_" if prospective_mode else "exit_hysteresis_")
    if prospective_mode and (not pfx.strip() or pfx == "exit_hysteresis_"):
        raise ValueError("Prospective OOS mode requires a distinct non-empty output_prefix (cannot be 'exit_hysteresis_')")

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
        eval_start_utc = pd.Timestamp(eval_start_ts)
        end_close_utc = pd.Timestamp(end_ts_arg)
        panels = {s: p.loc[eval_start_utc:].copy() for s, p in panels.items()}
        equities = {s: panels[s] for s in equities}
        closes = _equity_closes(equities)
        # Verify BOTH start (first NYSE session strictly after eval_start_utc) and end (exact NYSE close at end_close_utc)
        from finda_perp.data_sources.binance_tradfi import build_nyse_trading_dates_2026, us_market_close_utc

        d_start = (eval_start_utc.tz_convert("America/New_York").date() + pd.Timedelta(days=1)).isoformat()
        d_end = end_close_utc.tz_convert("America/New_York").date().isoformat()
        expected_oos_closes = pd.DatetimeIndex(
            [us_market_close_utc(d) - HOUR for d in build_nyse_trading_dates_2026(d_start, d_end)]
        )
        if not closes.equals(expected_oos_closes) or (closes[-1] + HOUR) != end_close_utc:
            raise ValueError(
                f"Prospective OOS closes mismatch expected NYSE schedule ({d_start}..{d_end}) or end_ts_arg ({end_close_utc})"
            )
        clock = next(iter(panels.values())).index
        token = buidl_hourly_return(clock)
        no_yield = pd.Series(0.0, index=clock)
        wire = pd.Series(build_fedwire_hourly_mask(pd.Series(clock)), index=clock)
        rf = next(iter(panels.values())).rf_h
        token_nav = (1.0 + token).cumprod()
        token_nav.index = clock + HOUR
        close_ends = closes + HOUR
        benchmark = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([eval_start_utc])), token_nav.loc[close_ends]])
        start_ts, end_ts = benchmark.index[[0, -1]]
    passive_return = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)

    # Identical causal LiqCap15 caps across all 3 exit specifications
    caps_15 = build_causal_liquidity_caps(panels, eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)
    base_capped = {s: p.assign(capital_cap=caps_15[s]) for s, p in panels.items()}

    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))
    cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]

    summary_rows = []
    cap_rows = []
    exit0_pre_nav: pd.Series | None = None
    exit0_net10_nav: pd.Series | None = None

    for variant in ("Exit_0", "Exit_SymBand", "Exit_Hold"):
        inp = build_exit_variants(base_capped, eq_syms, variant)
        bk_usdt, ords_usdt = simulate_common_capital(
            inp, set(equities), no_yield, wire, buffer=0.02, cap=0.15, rebalance_deadband=0.20
        )
        np.testing.assert_allclose(bk_usdt[cols].sum(axis=1), bk_usdt.nav, rtol=0.0, atol=1e-10)

        if not prospective_mode:
            _, periods = _performance(bk_usdt.nav, closes, rf, variant, "USDT")
            fixed_cells = pd.DataFrame(_fixed_order_cells(bk_usdt, token, periods, variant))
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
            win_div_bp = float(hourly_win.iloc[1:].dividends.sum() / base_nav * 10_000.0)
            diag = _diagnostics(bk_usdt, start_ts - HOUR, end_ts - HOUR)
        else:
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
            win_div_bp = float(hourly_win.dividends.sum() / base_nav * 10_000.0)
            diag = _diagnostics(bk_usdt, start_ts, end_ts - HOUR)

        prem_bp = float((close_nav.iloc[-1] / base_nav - 1.0 - passive_return) * 10_000.0)
        ci_lo, ci_hi = _paired_interval(close_nav, benchmark, block=5)
        fdiag = _funding_and_entry_diagnostics(
            bk_usdt, ords_usdt, inp, eq_syms, benchmark.index, start_ts, end_ts, base_nav, prospective_mode
        )
        # Residual basis/MTM PnL (bp) = zero-yield return - net_funding - dividends + fees
        basis_residual_bp = zero_yield_ret_pct * 100.0 - fdiag["net_funding_bp"] - win_div_bp + win_fees_bp
        total_dep_pct = float(
            ((hourly_win.spot_value + hourly_win.margin + hourly_win.haircut_lock) / hourly_win.nav).mean() * 100.0
        )

        # On-ledger OES (2% haircut, 25bp/yr custody)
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
            rebalance_deadband=0.20,
        )
        np.testing.assert_allclose(bk_oes[cols].sum(axis=1), bk_oes.nav, rtol=0.0, atol=1e-10)
        if not prospective_mode:
            _, oes_periods = _performance(bk_oes.nav, closes, rf, variant, "OES_2h_25bp")
            oes_ret_pct = float(next(r for r in oes_periods if r["period"] == "full")["period_return_pct"])
            oes_win = bk_oes.loc[start_ts - HOUR : end_ts - HOUR]
            oes_base_nav = float(oes_win.nav.iloc[0])
            oes_flows = oes_win.iloc[1:]
        else:
            oes_win = bk_oes.loc[start_ts : end_ts - HOUR]
            oes_base_nav = 1.0
            oes_ret_pct = float((oes_win.nav.iloc[-1] / oes_base_nav - 1.0) * 100.0)
            oes_flows = oes_win
        oes_liqs = int(oes_flows["liquidations"].sum())
        oes_shortfall_bp = float(oes_flows["margin_shortfall"].sum() / oes_base_nav * 10_000.0)
        # Portfolio-level aggregate maintenance-margin cushion using consistent mark-to-mark equity (`margin_mark`)
        tot_short = oes_flows["equity_short"] + oes_flows["crypto_short"]
        mmr_req = (
            oes_flows["mmr_req"]
            if "mmr_req" in oes_flows.columns
            else (oes_flows["equity_short"] * 0.01 + oes_flows["crypto_short"] * 0.005)
        )
        m_eq = oes_flows["margin_mark"] if "margin_mark" in oes_flows.columns else oes_flows["margin"]
        act_hrs = tot_short > 1e-12
        oes_min_port_mmr_cushion_pct = (
            float(((m_eq.loc[act_hrs] - mmr_req.loc[act_hrs]) / tot_short.loc[act_hrs]).min() * 100.0)
            if act_hrs.any()
            else float("nan")
        )

        # Window orders & turnover decomposition
        tr_df = _attach_bars(_window_orders(ords_usdt, start_ts, end_ts), bar_stats)
        both_leg = tr_df["spot_notional_nav"] + tr_df["perp_notional_nav"]
        turnover = float(both_leg.sum() / base_nav)
        enter_exit_turn = float(both_leg[tr_df["kind"].isin(["enter", "exit"])].sum() / base_nav)
        resize_turn = float(both_leg[tr_df["kind"] == "resize"].sum() / base_nav)
        terminal_turn = float(both_leg[tr_df["kind"] == "terminal"].sum() / base_nav)
        be_bp_per_dollar = prem_bp / turnover if turnover > 0 else float("nan")

        pov_10m_pct = (
            (tr_df["perp_notional_nav"].to_numpy(dtype=float) / base_nav * 10e6)
            / np.maximum(tr_df["qvol"].to_numpy(dtype=float), 1.0)
            * 100.0
        )
        p90_pov_10m = float(np.percentile(pov_10m_pct, 90)) if len(pov_10m_pct) else 0.0

        # Primary `$10M Hist 1h Y=0.7 Spot0` post-impact daily NAV for paired bootstrap vs Passive & vs Exit_0
        net10_nav = _post_impact_close_nav(nav_both, benchmark.index, tr_df, books, 10e6, y_coeff=0.7, spot_extra_bp=0.0)
        net10_vs_pass_ci_lo, net10_vs_pass_ci_hi = _paired_interval(net10_nav, benchmark, block=5)
        if exit0_pre_nav is None:
            exit0_pre_nav = close_nav.copy()
            exit0_net10_nav = net10_nav.copy()
            diff_exit0_pre_bp, diff_exit0_pre_lo, diff_exit0_pre_hi = 0.0, 0.0, 0.0
            diff_exit0_net10_bp, diff_exit0_net10_lo, diff_exit0_net10_hi = 0.0, 0.0, 0.0
        else:
            e0_pre_ret = float(exit0_pre_nav.iloc[-1] / exit0_pre_nav.iloc[0] - 1.0)
            diff_exit0_pre_bp = float((close_nav.iloc[-1] / base_nav - 1.0 - e0_pre_ret) * 10_000.0)
            diff_exit0_pre_lo, diff_exit0_pre_hi = _paired_interval(close_nav, exit0_pre_nav, block=5)
            e0_n10_ret = float(exit0_net10_nav.iloc[-1] / exit0_net10_nav.iloc[0] - 1.0)
            diff_exit0_net10_bp = float((net10_nav.iloc[-1] / float(net10_nav.iloc[0]) - 1.0 - e0_n10_ret) * 10_000.0)
            diff_exit0_net10_lo, diff_exit0_net10_hi = _paired_interval(net10_nav, exit0_net10_nav, block=5)

        eval_models = [
            ("Hist_1h_Sqrt_Y07_Spot0", "hist_1h", 0.7, 0.0),
            ("Hist_1h_Sqrt_Y07_Spot1bp", "hist_1h", 0.7, 1.0),
            ("Hist_1h_Sqrt_Y05_Spot0", "hist_1h", 0.5, 0.0),
            ("Recent_NovDec_1h_Sqrt_Y07_Spot0", "recent_1h", 0.7, 0.0),
            ("Live_L2_OffHours_Sweep_Spot0", "l2_sweep", 0.0, 0.0),
            ("Live_L2_OffHours_Sweep_Spot1bp", "l2_sweep", 0.0, 1.0),
        ]
        m_out: dict[str, dict] = {}
        for mlabel, mkind, yc, sp_bp in eval_models:
            ev10 = _evaluate_aum(tr_df, base_nav, 10e6, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            ev5 = _evaluate_aum(tr_df, base_nav, 5e6, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            be_aum = _solve_target_aum(tr_df, base_nav, prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            m_out[mlabel] = {"ev10": ev10, "ev5": ev5, "be_musd": be_aum / 1e6}
            cap_rows.append(
                {
                    "design": variant,
                    "model": mlabel,
                    "turnover_both_legs_nav": turnover,
                    "premium_over_passive_bp": prem_bp,
                    "extra_cost_10m_bp": ev10["extra_cost_bp_start_nav"],
                    "net_premium_5m_bp": prem_bp - ev5["extra_cost_bp_start_nav"],
                    "net_premium_10m_bp": prem_bp - ev10["extra_cost_bp_start_nav"],
                    "breakeven_aum_musd": be_aum / 1e6,
                    "max_1h_pov_10m_pct": ev10["max_1h_pov_pct"],
                    "orders_gt_10pct_pov_10m": ev10["orders_above_10pct_1h_pov"],
                    "top_cost_symbol_10m": ev10["top_cost_symbol"],
                    "top_cost_share_10m_pct": ev10["top_cost_share_pct"],
                }
            )

        # Verify exact consistency between cumulative per-order impact and `_evaluate_aum`
        np.testing.assert_allclose(
            float((net10_nav.iloc[-1] / float(net10_nav.iloc[0]) - 1.0 - passive_return) * 10_000.0),
            prem_bp - m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
            rtol=0.0,
            atol=1e-8,
        )

        summary_rows.append(
            {
                "design": variant,
                "zero_yield_ret_pct": zero_yield_ret_pct,
                "both_yield_ret_pct": both_ret_pct,
                "oes_2h_25bp_ret_pct": oes_ret_pct,
                "premium_over_passive_bp": prem_bp,
                "pre_ci95_low_pp": ci_lo,
                "pre_ci95_high_pp": ci_hi,
                "diff_vs_exit0_pre_bp": diff_exit0_pre_bp,
                "diff_vs_exit0_pre_ci95_lo_pp": diff_exit0_pre_lo,
                "diff_vs_exit0_pre_ci95_hi_pp": diff_exit0_pre_hi,
                "hist_y07_extra_10m_bp": m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "hist_y07_net_10m_bp": prem_bp - m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "net10_vs_passive_ci95_lo_pp": net10_vs_pass_ci_lo,
                "net10_vs_passive_ci95_hi_pp": net10_vs_pass_ci_hi,
                "diff_vs_exit0_net10_bp": diff_exit0_net10_bp,
                "diff_vs_exit0_net10_ci95_lo_pp": diff_exit0_net10_lo,
                "diff_vs_exit0_net10_ci95_hi_pp": diff_exit0_net10_hi,
                "hist_y07_be_musd": m_out["Hist_1h_Sqrt_Y07_Spot0"]["be_musd"],
                "hist_y07_spot1_net_10m_bp": prem_bp - m_out["Hist_1h_Sqrt_Y07_Spot1bp"]["ev10"]["extra_cost_bp_start_nav"],
                "hist_y05_net_10m_bp": prem_bp - m_out["Hist_1h_Sqrt_Y05_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "hist_y05_be_musd": m_out["Hist_1h_Sqrt_Y05_Spot0"]["be_musd"],
                "recent_y07_net_10m_bp": prem_bp - m_out["Recent_NovDec_1h_Sqrt_Y07_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "recent_y07_be_musd": m_out["Recent_NovDec_1h_Sqrt_Y07_Spot0"]["be_musd"],
                "l2_sweep_net_10m_bp": prem_bp - m_out["Live_L2_OffHours_Sweep_Spot0"]["ev10"]["extra_cost_bp_start_nav"],
                "l2_sweep_be_musd": m_out["Live_L2_OffHours_Sweep_Spot0"]["be_musd"],
                "l2_sweep_spot1_net_10m_bp": prem_bp - m_out["Live_L2_OffHours_Sweep_Spot1bp"]["ev10"]["extra_cost_bp_start_nav"],
                "l2_sweep_spot1_be_musd": m_out["Live_L2_OffHours_Sweep_Spot1bp"]["be_musd"],
                "gross_neg_funding_paid_bp": fdiag["gross_neg_funding_paid_bp"],
                "port_net_neg_funding_bp": fdiag["port_net_neg_funding_bp"],
                "net_funding_bp": fdiag["net_funding_bp"],
                "basis_residual_bp": basis_residual_bp,
                "window_fees_bp": win_fees_bp,
                "idle_interest_bp": idle_int_bp,
                "margin_interest_bp": margin_int_bp,
                "worst_neg_spell_sessions": fdiag["worst_neg_spell_sessions"],
                "worst_neg_spell_bp": fdiag["worst_neg_spell_bp"],
                "close_mdd_pct": _mdd(close_nav),
                "net10_close_mdd_pct": _mdd(net10_nav),
                "liquidations": int(diag["liquidations"]),
                "oes_liquidations": oes_liqs,
                "oes_min_port_mmr_cushion_pct": oes_min_port_mmr_cushion_pct,
                "oes_margin_shortfall_bp": oes_shortfall_bp,
                "mean_total_deployed_pct": total_dep_pct,
                "mean_token_pct": float(diag["mean_token_pct"]),
                "missed_entry_signals": fdiag["missed_entry_signals"],
                "window_fills": int(len(tr_df)),
                "enter_exit_turn": enter_exit_turn,
                "resize_turn": resize_turn,
                "terminal_turn": terminal_turn,
                "turnover_both_legs_nav": turnover,
                "breakeven_bp_per_dollar": be_bp_per_dollar,
                "p90_1h_pov_10m_pct": p90_pov_10m,
                "max_1h_pov_10m_pct": m_out["Hist_1h_Sqrt_Y07_Spot0"]["ev10"]["max_1h_pov_pct"],
            }
        )

    sum_df = pd.DataFrame(summary_rows)
    cap_df = pd.DataFrame(cap_rows)
    sum_df.to_csv(directory / f"{pfx}summary.csv", index=False)
    cap_df.to_csv(directory / f"{pfx}capacity.csv", index=False)
    return sum_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--cap-raw", type=Path, default=CAP_RAW)
    parser.add_argument("--eval-start", type=str, default=None)
    parser.add_argument("--end-ts", type=str, default=None)
    parser.add_argument("--output-prefix", type=str, default=None)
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
                "enter_exit_turn",
                "gross_neg_funding_paid_bp",
                "port_net_neg_funding_bp",
                "net_funding_bp",
                "hist_y07_extra_10m_bp",
                "hist_y07_net_10m_bp",
                "diff_vs_exit0_net10_bp",
                "hist_y07_be_musd",
                "recent_y07_be_musd",
                "l2_sweep_net_10m_bp",
                "l2_sweep_be_musd",
                "oes_liquidations",
                "max_1h_pov_10m_pct",
            ]
        ].to_string(index=False)
    )
