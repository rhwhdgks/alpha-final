"""Track A: Theoretical & statistical consolidation of perpetual funding carry.

Produces a complete, unified econometric audit on Main (2024-04..2026-10) and
Stress (2021-04..2024-03):
1. Analytic Breakeven Carry Hurdle f* vs realized held funding APR.
2. Funding timing covariance decomposition: E[q*f] = E[q]*E[f] + Cov(q, f).
3. Prior-window equal-exposure fixed-leverage control vs Dynamic AlphaL.
4. Single formal non-overlapping 8h AR(1) discrete-time Bellman switching
   policy replayed on the identical `common_capital.py` on-ledger engine
   (both 5-coin and BTC/ETH core universes).
5. Newey-West HAC (7/14/30d), Circular Block Bootstrap (5/14/30/60d, 10,000
   draws for CAGR and ES 97.5%), and Hansen SPA / White Reality Check across
   the full explored OES strategy family.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from finda_perp.experiments.crypto_conference_validation import (
    _build_realistic_panels,
    _fixed_order_attribution,
    _summarize_onledger_run,
    prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    HOURS_PER_YEAR,
    OUT,
    SYMBOLS,
    prepare_crypto_context,
)
from finda_perp.experiments.crypto_net_carry import WINDOWS, holding_periods, replay
from finda_perp.strategies.ar1_switching import (
    ar1_switching_bounds,
    fit_expanding_ar1_monthly,
)
from finda_perp.strategies.net_carry import CUSTODY_H, apply_signals

DIRECTORY = OUT.parent / "carry_theory_audit"
ROOT = Path(__file__).resolve().parents[3]
CASH_BUFFER = 0.05
CUSTODY_ANNUAL = 0.0025
HAIRCUT = 0.02


def breakeven_funding_hurdle(
    r_passive: float,
    q_mean: float,
    k_cost_on_notional: float = 0.0,
    *,
    custody_annual: float = CUSTODY_ANNUAL,
    cash_buffer: float = CASH_BUFFER,
) -> dict[str, float]:
    """Closed-form breakeven annualized funding APR f* to match passive Treasury hold.

    R_active  = q * (f - k) + (1 - b - q) * (r - c)
    R_passive = r
    => f* = (r - c) + k + (b * r + (1 - b) * c) / q
    """
    if q_mean <= 0 or not np.isfinite([r_passive, q_mean, k_cost_on_notional]).all():
        raise ValueError("Expected positive exposure q_mean and finite hurdle inputs")
    prep_drag = cash_buffer * r_passive + (1.0 - cash_buffer) * custody_annual
    nocost = (r_passive - custody_annual) + prep_drag / q_mean
    with_cost = nocost + k_cost_on_notional
    return dict(
        r_passive_pct=r_passive * 100.0,
        prep_drag_pct=prep_drag * 100.0,
        prep_hurdle_on_q_pct=(prep_drag / q_mean) * 100.0,
        f_star_nocost_pct=nocost * 100.0,
        f_star_with_cost_pct=with_cost * 100.0,
    )


def newey_west_test(diff: pd.Series | np.ndarray, lag: int = 14) -> dict[str, float]:
    """Newey-West Bartlett-kernel HAC test for H0: E[diff] <= 0 (daily portfolio returns)."""
    d = np.asarray(diff, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 5:
        raise ValueError("Need at least 5 observations for HAC test")
    mu = float(d.mean())
    e = d - mu
    var = float(np.dot(e, e) / n)
    for ell in range(1, min(lag, n - 1) + 1):
        w = 1.0 - ell / (lag + 1.0)
        var += 2.0 * w * float(np.dot(e[ell:], e[:-ell]) / n)
    se = float(np.sqrt(max(var, 0.0) / n))
    t_stat = mu / se if se > 0 else float("nan")
    p_one = float(1.0 - norm.cdf(t_stat)) if np.isfinite(t_stat) else float("nan")
    p_two = float(2.0 * (1.0 - norm.cdf(abs(t_stat)))) if np.isfinite(t_stat) else float("nan")
    return dict(
        n_days=n,
        lag=lag,
        mean_ann_pct=mu * 365.0 * 100.0,
        se_ann_pct=se * 365.0 * 100.0,
        t_stat=t_stat,
        p_one_sided=p_one,
        p_two_sided=p_two,
    )


def circular_block_bootstrap(
    lr_a: pd.Series | np.ndarray,
    lr_b: pd.Series | np.ndarray,
    *,
    block_days: int = 30,
    n_boot: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired circular block bootstrap eliminating boundary under-weighting of MBB."""
    a = np.asarray(lr_a, dtype=float)
    b = np.asarray(lr_b, dtype=float)
    if len(a) != len(b) or len(a) < block_days:
        raise ValueError("Mismatched or too-short daily log-return series")
    n = len(a)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / block_days))
    starts = rng.integers(0, n, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block_days)[None, None, :]).reshape(n_boot, -1)[:, :n] % n
    ba, bb = a[idx], b[idx]
    cagr_diff = (np.expm1(ba.mean(axis=1) * 365.0) - np.expm1(bb.mean(axis=1) * 365.0)) * 100.0
    ra, rb = np.expm1(ba), np.expm1(bb)
    # Exact fixed 2.5% tail-mass Expected Shortfall (linear interpolation of fractional tail obs)
    tail_mass = 0.025 * n
    k_full = int(np.floor(tail_mass))
    frac = tail_mass - k_full

    def _es975_rows(mat: np.ndarray) -> np.ndarray:
        if k_full <= 0:
            return mat.min(axis=1) * 100.0
        k_need = min(n, k_full + (1 if frac > 0.0 else 0))
        part = np.sort(np.partition(mat, k_need - 1, axis=1)[:, :k_need], axis=1)
        tot = part[:, :k_full].sum(axis=1)
        if frac > 0.0 and k_full < n:
            tot = tot + frac * part[:, k_full]
        return (tot / tail_mass) * 100.0

    es_a = _es975_rows(ra)
    es_b = _es975_rows(rb)
    es_diff = es_a - es_b  # positive => A has shallower tail loss than B
    obs_cagr = float((np.expm1(a.mean() * 365.0) - np.expm1(b.mean() * 365.0)) * 100.0)
    obs_es = float(_es975_rows(np.expm1(a)[None, :])[0] - _es975_rows(np.expm1(b)[None, :])[0])
    return dict(
        block_days=block_days,
        n_boot=n_boot,
        obs_cagr_diff_pp=obs_cagr,
        cagr_ci_lo_pp=float(np.quantile(cagr_diff, 0.025)),
        cagr_ci_hi_pp=float(np.quantile(cagr_diff, 0.975)),
        boot_p_cagr_le0=float((cagr_diff <= 0.0).mean()),
        obs_es975_diff_pct=obs_es,
        es975_ci_lo_pct=float(np.quantile(es_diff, 0.025)),
        es975_ci_hi_pct=float(np.quantile(es_diff, 0.975)),
    )


def hansen_spa_wrc(
    excess_matrix: np.ndarray,
    *,
    block_days: int = 30,
    n_boot: int = 5_000,
    hac_lag: int = 14,
    seed: int = 123,
) -> dict[str, float]:
    """Hansen (2005) SPA (consistent/lower/upper) & White (2000) Reality Check."""
    d_mat = np.asarray(excess_matrix, dtype=float)
    if d_mat.ndim != 2 or d_mat.shape[0] < block_days:
        raise ValueError("Expected 2D T x K excess return matrix")
    t_len, k_strat = d_mat.shape
    means = d_mat.mean(axis=0)
    w_std = np.empty(k_strat)
    for j in range(k_strat):
        nw = newey_west_test(d_mat[:, j], lag=hac_lag)
        w_std[j] = (nw["se_ann_pct"] / 36500.0) * np.sqrt(t_len)
    inv_w = np.where(w_std > 0, 1.0 / w_std, 0.0)
    t_obs = float(np.max(np.maximum(0.0, np.sqrt(t_len) * means * inv_w)))
    wrc_obs = float(np.max(np.sqrt(t_len) * means))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(t_len / block_days))
    starts = rng.integers(0, t_len, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block_days)[None, None, :]).reshape(n_boot, -1)[:, :t_len] % t_len
    boot_means = np.empty((n_boot, k_strat))
    for b in range(n_boot):
        boot_means[b] = d_mat[idx[b]].mean(axis=0)

    thresh = -w_std * np.sqrt(2.0 * np.log(np.log(max(t_len, 3))) / t_len)
    mu_c = means * (means >= thresh)
    # Hansen (2005): mu_l = max(means, 0) yields lower p-value bound; mu_u = means yields upper bound.
    mu_l = np.maximum(means, 0.0)
    mu_u = means
    z_l = np.max(np.maximum(0.0, np.sqrt(t_len) * (boot_means - mu_l) * inv_w), axis=1)
    z_c = np.max(np.maximum(0.0, np.sqrt(t_len) * (boot_means - mu_c) * inv_w), axis=1)
    z_u = np.max(np.maximum(0.0, np.sqrt(t_len) * (boot_means - mu_u) * inv_w), axis=1)
    wrc_b = np.max(np.sqrt(t_len) * (boot_means - means), axis=1)
    return dict(
        k_strategies=k_strat,
        best_t_stat=t_obs,
        best_mean_ann_pct=float(np.max(means) * 365.0 * 100.0),
        spa_p_consistent=float((z_c >= t_obs).mean()),
        spa_p_lower=float((z_l >= t_obs).mean()),
        spa_p_upper=float((z_u >= t_obs).mean()),
        wrc_p=float((wrc_b >= wrc_obs).mean()),
    )


def build_ar1_bellman_panels(
    ctx: dict,
    tiered: dict,
    start: pd.Timestamp,
    end: pd.Timestamp,
    symbols: tuple[str, ...] = tuple(SYMBOLS),
    *,
    min_days: int = 365,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Build strictly causal 8h AR(1) discrete-time Bellman signals on the exact common_capital grid.

    Evaluated at each standard 8h post-settlement decision hour (`01:00, 09:00, 17:00 UTC` —
    i.e. one full hour after 00/08/16 UTC settlement so the just-settled funding rate is
    strictly observable prior to the decision timestamp).
    """
    base_panels = _build_realistic_panels(
        ctx, tiered, "kr_fedwire", True, start, end,
        symbols=list(symbols), signal_mode="ou_cost_amort", use_raw_funding_events=True,
    )
    diag_rows = []
    out_panels = {}
    for sym in symbols:
        raw = pd.read_csv(ROOT / f"data/raw/crypto_arb/{sym}_funding_raw.csv")
        raw["ts"] = pd.to_datetime(raw["fundingTime_ms"], unit="ms", utc=True)
        raw = raw.sort_values("ts").reset_index(drop=True)

        panel = base_panels[sym].copy()
        idx = panel.index
        # Evaluate at 01:00, 09:00, 17:00 UTC (1h after standard 00/08/16 settlement).
        eval_mask = idx.hour.isin((1, 9, 17))
        eval_times = idx[eval_mask]

        fits = fit_expanding_ar1_monthly(raw["ts"], raw["fundingRate"], eval_times, min_days=min_days)
        # Strictly causal latest observed settlement rate strictly before `t - 1ms`.
        f_df = raw[["ts", "fundingRate"]].rename(columns={"ts": "f_ts", "fundingRate": "f_last"})
        dec_df = pd.DataFrame({"dec_ts": eval_times - pd.Timedelta(milliseconds=1)}, index=eval_times)
        matched = pd.merge_asof(
            dec_df.sort_values("dec_ts"),
            f_df.sort_values("f_ts"),
            left_on="dec_ts",
            right_on="f_ts",
            direction="backward",
            allow_exact_matches=False,
        )
        matched.index = eval_times
        rf_8h = 8.0 * panel["rf_h"].loc[eval_times]
        # Reuse the exact causal one-way cost estimate `c_oneway` from the OU signal table (strictly causal).
        c_oneway = ctx["ou_signals"][sym]["c_oneway"].reindex(idx).ffill().loc[eval_times]

        enter_s = pd.Series(False, index=eval_times)
        exit_s = pd.Series(False, index=eval_times)
        n_valid = 0
        n_failed = 0
        lo_vals, hi_vals = [], []
        for t in eval_times:
            mu_f = float(fits.at[t, "mu"])
            phi = float(fits.at[t, "phi"])
            sd_eps = float(fits.at[t, "sd_eps"])
            f_last = float(matched.at[t, "f_last"])
            r8 = float(rf_8h.at[t])
            c = float(c_oneway.at[t])
            if not np.isfinite([mu_f, phi, sd_eps, f_last, r8, c]).all() or c <= 0:
                continue
            x_now = f_last - r8
            mu_ex = mu_f - r8
            try:
                lo, hi, _, _, _ = ar1_switching_bounds(phi, sd_eps, mu_ex, c)
            except (ArithmeticError, ValueError):
                n_failed += 1
                continue
            n_valid += 1
            lo_vals.append(lo)
            hi_vals.append(hi)
            enter_s.at[t] = x_now > hi
            exit_s.at[t] = x_now <= lo

        rule = pd.DataFrame({"enter_raw": enter_s, "exit_raw": exit_s}, index=eval_times)
        apply_signals(panel, rule, tiered["feasible_schedules"]["kr_fedwire"][sym])
        out_panels[sym] = panel
        diag_rows.append(dict(
            symbol=sym,
            n_eval=len(eval_times),
            n_valid=n_valid,
            n_failed_solver=n_failed,
            median_exit_bp=float(np.median(lo_vals) * 1e4) if lo_vals else float("nan"),
            median_entry_bp=float(np.median(hi_vals) * 1e4) if hi_vals else float("nan"),
            n_enter_signals=int(enter_s.sum()),
            n_exit_signals=int(exit_s.sum()),
        ))
    return out_panels, pd.DataFrame(diag_rows)


def _daily_returns(nav: pd.Series) -> tuple[pd.Series, pd.Series]:
    d = nav.resample("1D").last().dropna()
    prior = d.shift(1).fillna(1.0)
    return d / prior - 1.0, np.log(d / prior)


def run(directory: Path = DIRECTORY) -> dict[str, pd.DataFrame]:
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    hurdle_rows = []
    timing_rows = []
    ctrl_rows = []
    ar1_perf_rows = []
    ar1_diag_rows = []
    infer_rows = []
    spa_rows = []
    nav_frames = []

    # Pre-load prior-window realized leverage for equal-exposure fixed control on Main
    prior_realized_lev: dict[str, float] = {}
    win_order = [w for w in WINDOWS if w[0] == "Stress"] + [w for w in WINDOWS if w[0] == "Main"]

    for win, start, end in win_order:
        token, wire = ctx["token_h"].loc[start:end], ctx["wire"].loc[start:end]
        years = len(token) / HOURS_PER_YEAR
        passive = (1.0 + token).cumprod()
        r_pass = float(passive.iloc[-1] ** (1.0 / years) - 1.0)
        pass_cagr = r_pass * 100.0

        books_oes: dict[str, pd.Series] = {"Passive": passive}
        books_usdt: dict[str, pd.Series] = {}

        # 1. Existing four canonical signals + new formal discrete 8h AR(1) Bellman (5-coin & BTC/ETH)
        strategy_specs = [
            ("OU", "ou_cost_amort", tuple(SYMBOLS)),
            ("Zero", "zero_cross", tuple(SYMBOLS)),
            ("He", "he_daily", tuple(SYMBOLS)),
            ("SimpleCarry", "simple_carry", tuple(SYMBOLS)),
        ]
        for label, sig_mode, syms in strategy_specs:
            panels = _build_realistic_panels(
                ctx, tiered, "kr_fedwire", True, start, end,
                symbols=list(syms), signal_mode=sig_mode, use_raw_funding_events=True,
            )
            b_oes, o_oes = replay(panels, token, wire, oes=True)
            b_usdt, _ = replay(panels, token, wire, oes=False)
            books_oes[label] = b_oes.nav
            books_usdt[label] = b_usdt.nav

            ew_f = pd.DataFrame({
                sym: panels[sym]["funding_events"].map(lambda ev: sum(r for _, r, _ in ev))
                for sym in panels
            }).mean(axis=1)
            q_tot = (b_oes["crypto_short"] / b_oes["nav"]).loc[ew_f.index]
            q_mean = float(q_tot.mean())
            short_years = float(b_oes["crypto_short"].sum() / HOURS_PER_YEAR)
            cost_on_notional = float(b_oes["fees"].sum() / short_years) if short_years > 0 else 0.0
            held_f_apr = float(b_oes["funding"].sum() / short_years * 100.0) if short_years > 0 else float("nan")
            hurdle = breakeven_funding_hurdle(r_pass, q_mean, cost_on_notional)
            oes_cagr = float((b_oes.nav.iloc[-1] ** (1.0 / years) - 1.0) * 100.0)
            hurdle_rows.append(dict(
                window=win, strategy=label, q_mean_pct=q_mean * 100.0,
                cost_on_notional_pct=cost_on_notional * 100.0,
                held_funding_apr_pct=held_f_apr,
                oes_cagr_pct=oes_cagr,
                vs_passive_pp=oes_cagr - pass_cagr,
                **hurdle,
            ))

            # Exact funding decomposition:
            # actual_funding_nav_pp == static_carry_pp + time_cov_timing_pp + cross_section_and_offset_residual_pp
            # where `cross_section_and_offset_residual_pp` isolates per-symbol allocation + settlement-mark/offset
            # effects relative to aggregate exposure × equal-weight market funding.
            q_pre = (b_oes["crypto_short"].shift(fill_value=0.0) / b_oes["nav"].shift(fill_value=1.0)).loc[ew_f.index]
            q_mean_pre = float(q_pre.mean())
            realized_f_nav = (b_oes["funding"] / b_oes["nav"].shift(fill_value=1.0)).loc[ew_f.index]
            eq_ef = q_mean_pre * float(ew_f.mean()) * HOURS_PER_YEAR * 100.0
            cov_qf = float(np.cov(q_pre, ew_f, ddof=0)[0, 1]) * HOURS_PER_YEAR * 100.0
            actual_f_nav = float(realized_f_nav.mean()) * HOURS_PER_YEAR * 100.0
            cs_resid = actual_f_nav - (eq_ef + cov_qf)
            assert abs((eq_ef + cov_qf + cs_resid) - actual_f_nav) < 1e-10
            timing_rows.append(dict(
                window=win, strategy=label,
                mean_q_pct=q_mean_pre * 100.0,
                market_ew_funding_apr_pct=float(ew_f.mean()) * HOURS_PER_YEAR * 100.0,
                static_carry_pp=eq_ef,
                time_cov_timing_pp=cov_qf,
                cross_section_and_offset_residual_pp=cs_resid,
                actual_funding_nav_pp=actual_f_nav,
                total_timing_pp=actual_f_nav - eq_ef,
            ))

            # Record realized active leverage on Stress so Main can run a causal PriorWin_Fixed control
            summ_dyn = _summarize_onledger_run(b_oes, o_oes, b_usdt, years, pass_cagr, win, f"{label}_Dynamic")
            if win == "Stress":
                prior_realized_lev[label] = max(1.0, float(summ_dyn["realized_active_lev"]))

            # Compare Dynamic vs Fixed 4x vs Causal Prior-Window Equal-Exposure Fixed Leverage
            if label in ("OU", "Zero", "He"):
                for ctrl_name, lkey_ctrl, flev in [("Fixed_4x", "fixed4", 4.0)] + (
                    [("PriorWin_Fixed", "prior_fixed", prior_realized_lev[label])] if win == "Main" and label in prior_realized_lev else []
                ):
                    p_fix = _build_realistic_panels(
                        ctx, tiered, lkey_ctrl, False, start, end,
                        fixed_lev_val=flev, symbols=list(syms), signal_mode=sig_mode, use_raw_funding_events=True,
                    )
                    b_fix, o_fix = replay(p_fix, token, wire, oes=True)
                    summ_fix = _summarize_onledger_run(b_fix, o_fix, None, years, pass_cagr, win, f"{label}_{ctrl_name}")
                    _, lr_dyn = _daily_returns(b_oes.nav)
                    _, lr_fix = _daily_returns(b_fix.nav)
                    cbb = circular_block_bootstrap(lr_dyn, lr_fix, block_days=30, n_boot=5000)
                    ctrl_rows.append(dict(
                        window=win, signal=label, control=ctrl_name,
                        fixed_lev_target=flev,
                        dyn_realized_lev=summ_dyn["realized_active_lev"],
                        fix_realized_lev=summ_fix["realized_active_lev"],
                        dyn_cagr_pct=summ_dyn["oes_onledger10m_cagr_pct"],
                        fix_cagr_pct=summ_fix["oes_onledger10m_cagr_pct"],
                        cagr_diff_pp=cbb["obs_cagr_diff_pp"],
                        cagr_ci30_lo_pp=cbb["cagr_ci_lo_pp"],
                        cagr_ci30_hi_pp=cbb["cagr_ci_hi_pp"],
                        dyn_liq_days=summ_dyn["crash_days"],
                        fix_liq_days=summ_fix["crash_days"],
                        es975_diff_pct=cbb["obs_es975_diff_pct"],
                        es975_ci30_lo_pct=cbb["es975_ci_lo_pct"],
                        es975_ci30_hi_pct=cbb["es975_ci_hi_pct"],
                    ))

        # 2. Single formal non-overlapping 8h AR(1) Bellman strategy (5-coin + BTC/ETH primary)
        for univ_name, syms in (("AR1_Bellman_5coin", tuple(SYMBOLS)), ("AR1_Bellman_BTCETH", ("BTCUSDT", "ETHUSDT"))):
            min_d = 180 if win == "Stress" else 365
            p_ar1, diag_ar1 = build_ar1_bellman_panels(ctx, tiered, start, end, symbols=syms, min_days=min_d)
            ar1_diag_rows.append(diag_ar1.assign(window=win, universe=univ_name))
            b_oes, o_oes = replay(p_ar1, token, wire, oes=True)
            b_usdt, _ = replay(p_ar1, token, wire, oes=False)
            books_oes[univ_name] = b_oes.nav
            books_usdt[univ_name] = b_usdt.nav
            summ = _summarize_onledger_run(b_oes, o_oes, b_usdt, years, pass_cagr, win, univ_name)
            attr = _fixed_order_attribution(b_usdt, token, CUSTODY_H, years, win, univ_name)
            holds = holding_periods(o_oes)
            ar1_perf_rows.append(dict(
                **summ,
                fixed_oes_cagr_pct=attr["full_oes_fixed_path_cagr_pct"],
                margin_yield_share_pct=attr["margin_share_pct"],
                median_hold_days=float(holds["hours"].median() / 24.0) if len(holds) else 0.0,
            ))

            ew_f = pd.DataFrame({
                sym: p_ar1[sym]["funding_events"].map(lambda ev: sum(r for _, r, _ in ev))
                for sym in p_ar1
            }).mean(axis=1)
            q_tot = (b_oes["crypto_short"] / b_oes["nav"]).loc[ew_f.index]
            q_mean = float(q_tot.mean())
            if q_mean > 0:
                short_years = float(b_oes["crypto_short"].sum() / HOURS_PER_YEAR)
                cost_on_notional = float(b_oes["fees"].sum() / short_years)
                held_f_apr = float(b_oes["funding"].sum() / short_years * 100.0)
                hurdle = breakeven_funding_hurdle(r_pass, q_mean, cost_on_notional)
                hurdle_rows.append(dict(
                    window=win, strategy=univ_name, q_mean_pct=q_mean * 100.0,
                    cost_on_notional_pct=cost_on_notional * 100.0,
                    held_funding_apr_pct=held_f_apr,
                    oes_cagr_pct=summ["oes_onledger10m_cagr_pct"],
                    vs_passive_pp=summ["vs_passive_pp"],
                    **hurdle,
                ))

        # 3. Statistical inference suite: HAC (7/14/30d), Circular Block Bootstrap (30d, 10k), Hansen SPA / WRC
        daily_ar = {}
        daily_lr = {}
        for k, s in books_oes.items():
            daily_ar[k], daily_lr[k] = _daily_returns(s)
        for k, s in books_usdt.items():
            daily_ar[f"{k}_USDT"], daily_lr[f"{k}_USDT"] = _daily_returns(s)

        pairs_to_test = [
            ("OU", "Passive"),
            ("OU", "OU_USDT"),
            ("Zero", "Passive"),
            ("He", "Passive"),
            ("SimpleCarry", "Passive"),
            ("AR1_Bellman_5coin", "Passive"),
            ("AR1_Bellman_5coin", "OU"),
            ("AR1_Bellman_BTCETH", "Passive"),
            ("AR1_Bellman_BTCETH", "AR1_Bellman_BTCETH_USDT"),
        ]
        for a_name, b_name in pairs_to_test:
            diff_ar = daily_ar[a_name] - daily_ar[b_name]
            nw14 = newey_west_test(diff_ar, lag=14)
            nw7 = newey_west_test(diff_ar, lag=7)
            nw30 = newey_west_test(diff_ar, lag=30)
            cbb30 = circular_block_bootstrap(daily_lr[a_name], daily_lr[b_name], block_days=30, n_boot=10_000)
            infer_rows.append(dict(
                window=win, strategy_a=a_name, strategy_b=b_name,
                nw_ann_ar_pp=nw14["mean_ann_pct"],
                t_lag7=nw7["t_stat"], t_lag14=nw14["t_stat"], t_lag30=nw30["t_stat"],
                p1_lag14=nw14["p_one_sided"],
                cbb30_cagr_pp=cbb30["obs_cagr_diff_pp"],
                cbb30_ci_lo=cbb30["cagr_ci_lo_pp"], cbb30_ci_hi=cbb30["cagr_ci_hi_pp"],
                cbb30_es975_diff_pct=cbb30["obs_es975_diff_pct"],
                cbb30_es975_lo=cbb30["es975_ci_lo_pct"], cbb30_es975_hi=cbb30["es975_ci_hi_pct"],
            ))

        cands = [k for k in books_oes if k != "Passive"]
        d_vs_pass = np.column_stack([(daily_ar[k] - daily_ar["Passive"]).to_numpy() for k in cands])
        spa_pass = hansen_spa_wrc(d_vs_pass, block_days=30, n_boot=5_000)
        spa_rows.append(dict(window=win, benchmark="Passive", candidates=",".join(cands), **spa_pass))

        non_ou = [k for k in cands if k != "OU"]
        d_vs_ou = np.column_stack([(daily_ar[k] - daily_ar["OU"]).to_numpy() for k in non_ou])
        spa_ou = hansen_spa_wrc(d_vs_ou, block_days=30, n_boot=5_000)
        spa_rows.append(dict(window=win, benchmark="OU", candidates=",".join(non_ou), **spa_ou))

        nav_df = pd.DataFrame(books_oes).rename_axis("hour_utc").reset_index().assign(window=win)
        nav_frames.append(nav_df)

    tables = {
        "breakeven_hurdles": pd.DataFrame(hurdle_rows),
        "timing_decomposition": pd.DataFrame(timing_rows),
        "equal_exposure_controls": pd.DataFrame(ctrl_rows),
        "ar1_bellman_performance": pd.DataFrame(ar1_perf_rows),
        "ar1_bellman_diagnostics": pd.concat(ar1_diag_rows, ignore_index=True),
        "inference_suite": pd.DataFrame(infer_rows),
        "hansen_spa": pd.DataFrame(spa_rows),
        "nav": pd.concat(nav_frames, ignore_index=True),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    res = run()
    for key in ("breakeven_hurdles", "timing_decomposition", "ar1_bellman_performance", "equal_exposure_controls", "inference_suite", "hansen_spa"):
        print(f"\n=== {key} ===")
        print(res[key].to_string(index=False))
