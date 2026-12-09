"""Principled economic switching bands for common-capital equity perpetual carry.

Implements two strictly causal, zero-free-threshold switching models grounded in:
  - Breakeven opportunity cost under OES BUIDL margin collateral: f* = r_BUIDL
    (excess funding x_{i,t} = f_{i,t} - r_BUIDL_t)
  - Causal expanding-window pooled Ornstein-Uhlenbeck (OU) estimation on strictly
    post-2026-05-16 (Orderbook EWMA regime) non-overlapping 5-session Regular
    excess-funding blocks (common kappa, common mu, pooled sigma; L-BFGS-B bounds)
  - Strictly causal one-way switching costs c_in(W), c_out(W) at target AUM W = $10M:
      c_in  = 3.8bp (2bp spot + 1.8bp perp) + Y * vol_1h_causal * sqrt(Q(W) / qvol_1h_causal)
      c_out = c_in + r_BUIDL_t * (exact DTCC T+1 calendar days / 365)
    using raw completed-bar Parkinson vol (NO full-file median imputation, NO L2 snapshot leakage).

Apples-to-apples comparison on the simplified primary baseline (`Fixed4 + Uniform15 + DB20`
by default, with optional `use_vol_cap` / `use_liquidity_cap` ablations; all policies starting flat
with 2% cash / 98% BUIDL at the NYSE close immediately preceding the first post-warmup
decision date `2026-06-16`, i.e. flat anchor `2026-06-15 20:00 UTC` through `2026-11-20 21:00 UTC`,
crypto leg fixed identically at `He et al.` symmetric `±c_in` built on the full panel prior to slicing):
  1. `Exit_0_SymCrypto`:  Fixed +3%/yr enter, <= 0%/yr exit (equity benchmark, crypto `±c_in`)
  2. `Exit_SymBand`:      Fixed +3%/yr enter, <= -3%/yr exit (daily heuristic)
  3. `Exit_SymBand_5d`:   Fixed +3%/yr enter, <= -3%/yr exit on matched 5-session cadence (Bellman control)
  4. `Theory_CostAmort`:  1st-order cost-amortization band `x > +kappa*c_in` / `x <= -kappa*c_out`
  5. `Theory_Bellman_5d`: Discrete-time Dixit-Zervos Bellman optimal switching on matched
                          5-session cadence & matched 5-session state `x_5s`, actual elapsed `dt_next`,
                          exact Gaussian CDF transitions with tail mass, neutral prior `mu = 0`,
                          exact integrated OU reward `g(x) = x*(1 - exp(-kappa*dt))/kappa`
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

from finda_perp.data_sources.binance_tradfi import build_nyse_trading_dates_2026, us_market_close_utc
from finda_perp.experiments.common_capital_capacity_audit import (
    CAP_RAW,
    EQ_HOURLY_DIR,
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
    buidl_hourly_return,
    load_crypto_inputs,
    load_equity_inputs,
)
from finda_perp.experiments.common_capital_execution_audit import _mdd, _paired_interval
from finda_perp.experiments.common_capital_exit_hysteresis import (
    _funding_and_entry_diagnostics,
    _post_impact_close_nav,
)
from finda_perp.experiments.common_capital_liquidity_cap import (
    _equity_closes,
    build_causal_liquidity_caps,
)
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols
from finda_perp.strategies.arb_replication import FEE_TIERS, KAPPA_ANN, compute_rho
from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask
from finda_perp.strategies.common_capital import simulate_common_capital
from finda_perp.strategies.equity_carry_sim import (
    EquityCarryConfig,
    load_equity_carry_panel,
    next_equity_settlement_time,
)

EWMA_REGIME_START = pd.Timestamp("2026-05-16T00:00:00Z")
EXPLICIT_ONE_WAY_FEE = 0.0002 + 0.00018  # 3.8bp (2bp institutional equity + 1.8bp Binance TradFi VIP)
IMPACT_Y = 0.7


def build_causal_buidl_7d_ann(clock: pd.DatetimeIndex) -> pd.Series:
    """Strictly causal trailing 7-day (168h) annualized BUIDL yield from lagged hourly returns."""
    rates = buidl_hourly_return(clock)
    log_cum = np.log1p(rates).rolling(168, min_periods=168).sum()
    return np.expm1(log_cum * (HOURS_PER_YEAR / 168.0))


def load_raw_causal_equity_perp_bars(eq_syms: set[str]) -> dict[str, pd.DataFrame]:
    """Load raw hourly equity perp `qvol` and raw Parkinson `vol_1h` with ZERO full-file imputation."""
    raw_bars: dict[str, pd.DataFrame] = {}
    for sym in sorted(eq_syms):
        psym = f"{sym}USDT"
        df = pd.read_csv(
            EQ_HOURLY_DIR / f"{psym}_hourly.csv.gz",
            usecols=["open_time_ms", "high", "low", "quote_volume"],
        )
        df["time"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True).dt.floor("h")
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        valid_hl = high.gt(0.0) & low.gt(0.0) & high.ge(low)
        vol = pd.Series(np.nan, index=df.index, dtype=float)
        vol.loc[valid_hl] = np.log(high.loc[valid_hl] / low.loc[valid_hl]) / np.sqrt(4.0 * np.log(2.0))
        df["qvol"] = df["quote_volume"].astype(float)
        df["vol_1h"] = vol
        raw_bars[psym] = df[["time", "qvol", "vol_1h"]].drop_duplicates("time", keep="last").set_index("time")
    return raw_bars


def equity_t_plus_1_calendar_days(fill_ts: pd.Timestamp) -> int:
    """Exact DTCC regular-way T+1 settlement calendar days using NY local date difference (DST-safe)."""
    fill_ny_date = pd.Timestamp(fill_ts).tz_convert("America/New_York").date()
    settle_ny_date = next_equity_settlement_time(fill_ts).tz_convert("America/New_York").date()
    return int((settle_ny_date - fill_ny_date).days)


def build_causal_equity_cost_series(
    panels: dict[str, pd.DataFrame],
    eq_syms: set[str],
    raw_eq_bars: dict[str, pd.DataFrame],
    caps: dict[str, pd.Series],
    r_buidl_7d: pd.Series,
    target_aum_usd: float = 10e6,
    lookback_sessions: int = 20,
    y_coeff: float = IMPACT_Y,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Strictly causal one-way entry/exit cost per dollar of short notional (zero L2/full-file leakage).

    At each NYSE close decision timestamp `t = close_ts - 1h`:
      - `qvol_1h` and raw Parkinson `vol_1h` are trailing `lookback_sessions` (20) completed NYSE
        close-hour medians strictly `< t` (`avail = close_open + 1h <= t - 1ms`). No `.dropna()`
        before `merge_asof`, so any broken 20-session window yields `NaN` rather than stale medians.
      - `Q_{i,t}(W) = cap_{i,t}(W) * W * (L_{i,t} / (L_{i,t} + 1))`.
      - `c_in  = 3.8bp + y_coeff * vol_1h_causal * sqrt(Q / qvol_1h_causal)`.
      - `c_out = c_in + r_buidl_7d_t * (DTCC T+1 calendar days / 365)`.
    """
    c_in_map: dict[str, pd.Series] = {}
    c_out_map: dict[str, pd.Series] = {}
    for sym in sorted(eq_syms):
        panel = panels[sym]
        idx = panel.index
        psym = f"{sym}USDT"
        bs = raw_eq_bars[psym]
        close_opens = idx[panel["is_us_close"]]
        avail_ts = close_opens + HOUR
        bs_c = bs.reindex(close_opens)
        qvol_med = bs_c["qvol"].rolling(lookback_sessions, min_periods=lookback_sessions).median()
        vol_med = bs_c["vol_1h"].rolling(lookback_sessions, min_periods=lookback_sessions).median()

        # Keep NaNs intact in `causal_df` so a broken rolling window never silently reuses stale values
        causal_df = pd.DataFrame(
            {"avail": avail_ts, "qvol": qvol_med.to_numpy(dtype=float), "vol": vol_med.to_numpy(dtype=float)}
        ).sort_values("avail")
        grid = pd.DataFrame({"ts": idx - pd.Timedelta(milliseconds=1)})
        merged = pd.merge_asof(grid, causal_df, left_on="ts", right_on="avail", direction="backward")
        qvol_c = pd.Series(merged["qvol"].to_numpy(dtype=float), index=idx)
        vol_c = pd.Series(merged["vol"].to_numpy(dtype=float), index=idx)

        cap_s = caps[sym].reindex(idx).astype(float)
        lev_s = panel["leverage"].astype(float)
        q_usd = cap_s * target_aum_usd * (lev_s / (lev_s + 1.0))
        valid_cost = qvol_c.gt(0.0) & vol_c.ge(0.0) & cap_s.notna() & lev_s.gt(0.0)
        imp = y_coeff * vol_c * np.sqrt(np.maximum(q_usd, 0.0) / np.maximum(qvol_c, 1.0))
        c_in = (EXPLICIT_ONE_WAY_FEE + imp).where(valid_cost)

        # Compute exact DTCC T+1 settlement days only on US close rows (`fill_ts = decision_ts + 1h`)
        t1_days = pd.Series(np.nan, index=idx, dtype=float)
        for ts in close_opens:
            t1_days.loc[ts] = float(equity_t_plus_1_calendar_days(ts + HOUR))
        rb = r_buidl_7d.reindex(idx).astype(float)
        c_out = (c_in + rb * (t1_days / 365.0)).where(valid_cost & rb.notna() & t1_days.notna())

        c_in_map[sym] = c_in
        c_out_map[sym] = c_out
    return c_in_map, c_out_map


def fit_pooled_ou_5session(pairs_df: pd.DataFrame, zero_mean: bool = False) -> tuple[float, float, float]:
    """Exact Gaussian MLE for irregular-interval pooled OU with explicit L-BFGS-B bounds & convergence check."""
    x0 = pairs_df["x0"].to_numpy(dtype=float)
    x1 = pairs_df["x1"].to_numpy(dtype=float)
    dt = pairs_df["dt"].to_numpy(dtype=float)
    if len(x0) == 0 or not (np.all(np.isfinite(x0)) and np.all(np.isfinite(x1)) and np.all(dt > 0.0)):
        raise ValueError("Invalid OU estimation input pairs")

    if zero_mean:
        def nll(theta: np.ndarray) -> float:
            k = float(np.exp(theta[0]))
            sig = float(np.exp(theta[1]))
            phi = np.exp(-k * dt)
            m = phi * x0
            v = (sig**2 / (2.0 * k)) * np.maximum(1.0 - phi**2, 1e-12)
            return float(0.5 * np.sum(np.log(v) + (x1 - m) ** 2 / v))

        res = minimize(nll, [np.log(40.0), np.log(0.6)], method="L-BFGS-B", bounds=[(-2.0, 7.0), (-5.0, 3.0)])
        if not res.success or not np.all(np.isfinite(res.x)):
            raise RuntimeError(f"Pooled OU MLE (mu=0) failed to converge: {res.message}")
        return float(np.exp(res.x[0])), float(np.exp(res.x[1])), 0.0

    def nll_free(theta: np.ndarray) -> float:
        k = float(np.exp(theta[0]))
        sig = float(np.exp(theta[1]))
        mu = float(theta[2])
        phi = np.exp(-k * dt)
        m = mu + phi * (x0 - mu)
        v = (sig**2 / (2.0 * k)) * np.maximum(1.0 - phi**2, 1e-12)
        return float(0.5 * np.sum(np.log(v) + (x1 - m) ** 2 / v))

    res = minimize(
        nll_free,
        [np.log(40.0), np.log(0.6), float(np.mean(x1))],
        method="L-BFGS-B",
        bounds=[(-2.0, 7.0), (-5.0, 3.0), (-2.0, 2.0)],
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        raise RuntimeError(f"Pooled OU MLE failed to converge: {res.message}")
    return float(np.exp(res.x[0])), float(np.exp(res.x[1])), float(res.x[2])


def build_causal_ou_estimates(
    eq_raw: dict[str, pd.DataFrame],
    eq_syms: set[str],
    r_buidl_7d: pd.Series,
    decision_closes: pd.DatetimeIndex,
    regime_start: pd.Timestamp = EWMA_REGIME_START,
    min_pairs: int = 30,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, dict[str, pd.Series]]:
    """Build strictly causal expanding-window pooled 5-session OU estimates & matched 5-session state `x_5s`.

    Restricts `block_closes` strictly to `decision_closes` within `[regime_start, r_buidl_7d.index.max()]`,
    uses only strictly contiguous completed blocks with strictly `< decision_ts` Regular funding `[t0, t1 - 1h]`,
    and fits both unconstrained `kappa` (for `Theory_CostAmort`) and `mu=0`-consistent `(kappa0, sigma0)`
    (for `Theory_Bellman_5d`).
    """
    max_rate_ts = r_buidl_7d.index.max()
    post_closes = decision_closes[(decision_closes >= regime_start) & (decision_closes <= max_rate_ts)]
    block_closes = post_closes[::5]

    all_pairs: list[dict] = []
    block_state_map: dict[str, pd.Series] = {}
    for sym in sorted(eq_syms):
        df = eq_raw[sym]
        state_vals: dict[pd.Timestamp, float] = {}
        prev_block_idx: int | None = None
        prev_x: float | None = None
        for k in range(1, len(block_closes)):
            t0, t1 = block_closes[k - 1], block_closes[k]
            if t1 not in r_buidl_7d.index:
                prev_block_idx = None
                prev_x = None
                continue
            rb = float(r_buidl_7d.loc[t1])
            if not np.isfinite(rb):
                prev_block_idx = None
                prev_x = None
                continue
            dt_yr = float((t1 - t0) / pd.Timedelta(days=365.0))
            expected_hours = int((t1 - t0) / HOUR)
            sub_fr = df.loc[t0 : t1 - HOUR, "fr_regular"]
            if len(sub_fr) != expected_hours or sub_fr.isna().any():
                prev_block_idx = None
                prev_x = None
                continue
            x_cur = float(sub_fr.sum()) / dt_yr - rb
            state_vals[t1] = x_cur
            # Connect ONLY strictly contiguous completed blocks (`prev_block_idx == k - 1`)
            if prev_block_idx == k - 1 and prev_x is not None:
                all_pairs.append(
                    {
                        "sym": sym,
                        "avail_ts": t1,
                        "x0": prev_x,
                        "x1": x_cur,
                        "dt": dt_yr,
                    }
                )
            prev_block_idx = k
            prev_x = x_cur
        block_state_map[sym] = pd.Series(state_vals, dtype=float)

    if all_pairs:
        pairs_df = pd.DataFrame(all_pairs)
    else:
        pairs_df = pd.DataFrame(columns=["sym", "avail_ts", "x0", "x1", "dt"])

    cache: dict[int, tuple[float, float, float, float, float]] = {}
    records: list[dict] = []
    for dt_ts in decision_closes:
        sub = pairs_df.loc[pairs_df["avail_ts"] <= dt_ts]
        n = len(sub)
        if n < min_pairs:
            records.append(
                {"ts": dt_ts, "n_pairs": n, "kappa": np.nan, "sigma": np.nan, "mu": np.nan, "kappa0": np.nan, "sigma0": np.nan}
            )
            continue
        if n not in cache:
            k, sig, mu = fit_pooled_ou_5session(sub, zero_mean=False)
            k0, sig0, _ = fit_pooled_ou_5session(sub, zero_mean=True)
            cache[n] = (k, sig, mu, k0, sig0)
        k, sig, mu, k0, sig0 = cache[n]
        records.append(
            {"ts": dt_ts, "n_pairs": n, "kappa": k, "sigma": sig, "mu": mu, "kappa0": k0, "sigma0": sig0}
        )

    ou_df = pd.DataFrame(records).set_index("ts")
    return ou_df, block_closes, block_state_map


def solve_bellman_5session(
    kappa: float,
    sigma: float,
    c_in: float,
    c_out: float,
    r_disc: float,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Discrete-time Dixit-Zervos Bellman optimal switching on matched 5-session cadence (mu = 0).

    Uses exact Gaussian CDF interval probabilities with full tail mass on `[-1.0, +1.0]` (`0.2%` step),
    exact integrated OU excess carry `g(x) = x * (1 - exp(-kappa * dt)) / kappa`, and asserts convergence.
    Returns `(x_grid, G, x_in_interp, x_out_interp)`.
    """
    beta = float(np.exp(-max(r_disc, 0.0) * dt))
    phi = float(np.exp(-kappa * dt))
    sd = float(sigma * np.sqrt(max(1.0 - phi**2, 1e-12) / (2.0 * kappa)))
    x_grid = np.linspace(-1.0, 1.0, 1001)  # 0.2% grid spacing
    mids = 0.5 * (x_grid[:-1] + x_grid[1:])
    edges = np.concatenate(([-np.inf], mids, [np.inf]))

    means = phi * x_grid  # neutral prior mu = 0
    # Exact bin transition probabilities including both tail bins (row sums = 1.0 identically)
    cdf_vals = norm.cdf((edges[None, :] - means[:, None]) / max(sd, 1e-9))
    P = np.diff(cdf_vals, axis=1)

    g_vec = x_grid * ((1.0 - phi) / kappa)
    D = np.zeros_like(x_grid)
    converged = False
    for _ in range(3000):
        G = g_vec + beta * (P @ D)
        D_new = np.clip(G, -c_out, c_in)
        if float(np.max(np.abs(D_new - D))) < 1e-9:
            D = D_new
            converged = True
            break
        D = D_new
    if not converged:
        raise RuntimeError(f"Bellman value iteration did not converge (max_diff={float(np.max(np.abs(D_new - D))):.2e})")

    G = g_vec + beta * (P @ D)
    # Linearly interpolate exact threshold crossings (G is strictly increasing in x)
    x_in = float(np.interp(c_in, G, x_grid)) if (G[0] < c_in < G[-1]) else float("nan")
    x_out = float(np.interp(-c_out, G, x_grid)) if (G[0] < -c_out < G[-1]) else float("nan")
    return x_grid, G, x_in, x_out


def build_policy_panels(
    base_capped_full: dict[str, pd.DataFrame],
    eq_raw: dict[str, pd.DataFrame],
    eq_syms: set[str],
    r_buidl_7d: pd.Series,
    c_in_map: dict[str, pd.Series],
    c_out_map: dict[str, pd.Series],
    ou_df: pd.DataFrame,
    block_closes: pd.DatetimeIndex,
    block_state_map: dict[str, pd.Series],
    eval_start_utc: pd.Timestamp,
    policy: str,
) -> tuple[dict[str, pd.DataFrame], dict[str, float]]:
    """Construct causal `enter` / `exit` signals on the FULL panel, then slice at `eval_start_utc`.

    All policies share identical `He et al.` symmetric crypto `±c_in` (built before slicing).
    """
    cfg = EquityCarryConfig(leverage=4.0, use_vol_cap=True)
    spot_fee, perp_fee = FEE_TIERS["low"]
    crypto_thresh = KAPPA_ANN * 2.0 * (spot_fee + perp_fee)

    # Precompute scheduled actual elapsed `dt_next` (years) between consecutive 5-session block closes
    # using the official NYSE calendar so the last block never depends on sample end date.
    nyse_2026 = build_nyse_trading_dates_2026("2026-01-01", "2026-12-31")
    nyse_close_opens = [us_market_close_utc(d) - HOUR for d in nyse_2026]
    close_pos = {ts: i for i, ts in enumerate(nyse_close_opens)}
    block_dt_next: dict[pd.Timestamp, float] = {}
    for k in range(len(block_closes)):
        if k + 1 < len(block_closes):
            block_dt_next[block_closes[k]] = float((block_closes[k + 1] - block_closes[k]) / pd.Timedelta(days=365.0))
        else:
            idx_cur = close_pos.get(block_closes[k])
            if idx_cur is not None and idx_cur + 5 < len(nyse_close_opens):
                next_blk = nyse_close_opens[idx_cur + 5]
                block_dt_next[block_closes[k]] = float((next_blk - block_closes[k]) / pd.Timedelta(days=365.0))
            else:
                block_dt_next[block_closes[k]] = 7.0 / 365.0
    block_set = set(block_closes)

    out: dict[str, pd.DataFrame] = {}
    in_thresholds: list[float] = []
    out_thresholds: list[float] = []

    for sym, full_panel in base_capped_full.items():
        if sym not in eq_syms:
            # Build crypto signal on FULL panel before slicing so bar 0 after slice is strictly continuous
            rho = compute_rho(
                full_panel["spot_value"], full_panel["perp_value"], full_panel["rf_h"] * HOURS_PER_YEAR
            ).shift(1)
            p_full = full_panel.assign(exit=rho.le(-crypto_thresh).fillna(False))
            out[sym] = p_full.loc[eval_start_utc:].copy()
            continue

        panel = full_panel.loc[eval_start_utc:].copy()
        sig_fr = eq_raw[sym]["ann_fr_7d_lag"].reindex(panel.index)
        rb = r_buidl_7d.reindex(panel.index)
        excess_7d = sig_fr - rb
        is_c = panel["is_us_close"]

        if policy == "Exit_0_SymCrypto":
            ent = is_c & sig_fr.gt(cfg.enter_ann_fr)
            ex = is_c & sig_fr.le(0.0)
            out[sym] = panel.assign(enter=ent.fillna(False), exit=ex.fillna(False))
            continue

        if policy == "Exit_SymBand":
            ent = is_c & sig_fr.gt(cfg.enter_ann_fr)
            ex = is_c & sig_fr.le(-cfg.enter_ann_fr)
            out[sym] = panel.assign(enter=ent.fillna(False), exit=ex.fillna(False))
            continue

        if policy == "Exit_SymBand_5d":
            on_blk = panel.index.isin(block_set)
            ent = is_c & on_blk & sig_fr.gt(cfg.enter_ann_fr)
            ex = is_c & on_blk & sig_fr.le(-cfg.enter_ann_fr)
            out[sym] = panel.assign(enter=ent.fillna(False), exit=ex.fillna(False))
            continue

        c_in = c_in_map[sym].reindex(panel.index)
        c_out = c_out_map[sym].reindex(panel.index)

        if policy == "Theory_CostAmort":
            kap = ou_df["kappa"].reindex(panel.index)
            th_in = kap * c_in
            th_out = -kap * c_out
            # Assert no post-warmup missing inputs on US close decision rows
            close_idx = panel.index[is_c]
            missing = excess_7d.loc[close_idx].isna() | th_in.loc[close_idx].isna() | th_out.loc[close_idx].isna()
            if missing.any():
                bad_ts = close_idx[missing][0]
                raise ValueError(f"Missing post-warmup Theory_CostAmort input for {sym} at {bad_ts}")
            ent = is_c & excess_7d.gt(th_in)
            ex = is_c & excess_7d.le(th_out)
            in_thresholds.extend((th_in.loc[close_idx] * 100.0).tolist())
            out_thresholds.extend((th_out.loc[close_idx] * 100.0).tolist())
            out[sym] = panel.assign(enter=ent.fillna(False), exit=ex.fillna(False))
            continue

        if policy == "Theory_Bellman_5d":
            # Evaluate Bellman G(x_5s) strictly on matched 5-session closes using matched 5-session state `x_5s`
            # and `mu=0`-consistent `(kappa0, sigma0)` with actual elapsed calendar `dt_next`
            ent_arr = np.zeros(len(panel), dtype=bool)
            ex_arr = np.zeros(len(panel), dtype=bool)
            idx = panel.index
            x5_series = block_state_map[sym]
            for pos_i, ts in enumerate(idx):
                if not bool(is_c.iloc[pos_i]) or ts not in block_set:
                    continue
                if ts not in ou_df.index or ts not in x5_series.index:
                    raise ValueError(f"Missing post-warmup Bellman 5-session state for {sym} at {ts}")
                kap0 = float(ou_df.loc[ts, "kappa0"])
                sig0 = float(ou_df.loc[ts, "sigma0"])
                ci = float(c_in.iloc[pos_i])
                co = float(c_out.iloc[pos_i])
                r_d = float(rb.iloc[pos_i])
                x5_val = float(x5_series.loc[ts])
                dt_next = block_dt_next[ts]
                if not all(np.isfinite([kap0, sig0, ci, co, r_d, x5_val, dt_next])):
                    raise ValueError(f"Non-finite Bellman input for {sym} at {ts}")
                x_grid, G, x_in, x_out = solve_bellman_5session(kap0, sig0, ci, co, r_d, dt=dt_next)
                g_val = float(np.interp(x5_val, x_grid, G))
                if np.isfinite(x_in):
                    in_thresholds.append(x_in * 100.0)
                if np.isfinite(x_out):
                    out_thresholds.append(x_out * 100.0)
                ent_arr[pos_i] = g_val > ci
                ex_arr[pos_i] = g_val < -co
            out[sym] = panel.assign(enter=ent_arr, exit=ex_arr)
            continue

        raise ValueError(f"Unknown policy: {policy}")

    diag = {
        "med_x_in_pct": float(np.median(in_thresholds)) if in_thresholds else float("nan"),
        "med_x_out_pct": float(np.median(out_thresholds)) if out_thresholds else float("nan"),
    }
    return out, diag


def _prepare_switching_context(
    directory: Path = OUT,
    cap_raw: Path = CAP_RAW,
) -> dict:
    """Load shared inputs and post-run capacity audit artifacts once for fast reuse."""
    crypto = load_crypto_inputs(END)
    equities = load_equity_inputs(END)
    panels_vol = {**crypto, **equities}
    panels_f4 = {s: p.assign(leverage=4.0) for s, p in panels_vol.items()}
    eq_syms = set(invested_equity_symbols())
    all_perp_syms = sorted(f"{s}USDT" if s in eq_syms else s for s in panels_vol)
    eq_perp_syms = {f"{s}USDT" for s in eq_syms}

    # Strictly causal raw equity bars (zero full-file vol imputation, zero L2 snapshot dependency)
    raw_eq_bars = load_raw_causal_equity_perp_bars(eq_syms)
    bar_stats = _load_perp_bar_stats(all_perp_syms, eq_perp_syms)
    eq_raw = {s: load_equity_carry_panel(s).set_index("time") for s in eq_syms}
    full_clock = next(iter(panels_vol.values())).index
    r_buidl_7d = build_causal_buidl_7d_ann(full_clock)
    all_eq_closes = _equity_closes({s: panels_vol[s] for s in eq_syms})
    ou_df, block_closes, block_state_map = build_causal_ou_estimates(
        eq_raw, eq_syms, r_buidl_7d, all_eq_closes, regime_start=EWMA_REGIME_START, min_pairs=30
    )

    # Load post-run evaluation artifacts ONLY here (strictly outside signal/cap/cost construction)
    _, books = _load_l2_snapshot(cap_raw / "l2_depth_snapshot.json")
    share5_map = pd.read_csv(cap_raw / "close_hour_5m_share.csv").set_index("symbol")["med_5m_share"].to_dict()
    sym_liq = pd.read_csv(directory / "capacity_symbol_liquidity.csv")
    recent_scale_map = {
        r.perp_symbol: (
            float(r.recent_20d_1h_med_musd / r.hist_1h_qvol_med_musd)
            if np.isfinite(r.recent_20d_1h_med_musd) and r.hist_1h_qvol_med_musd > 0
            else 1.0
        )
        for r in sym_liq.itertuples(index=False)
    }

    return {
        "panels_vol": panels_vol,
        "panels_f4": panels_f4,
        "eq_syms": eq_syms,
        "raw_eq_bars": raw_eq_bars,
        "bar_stats": bar_stats,
        "eq_raw": eq_raw,
        "full_clock": full_clock,
        "r_buidl_7d": r_buidl_7d,
        "all_eq_closes": all_eq_closes,
        "ou_df": ou_df,
        "block_closes": block_closes,
        "block_state_map": block_state_map,
        "books": books,
        "share5_map": share5_map,
        "recent_scale_map": recent_scale_map,
    }


def _resolve_eval_window(
    all_eq_closes: pd.DatetimeIndex,
    ou_df: pd.DataFrame,
    r_buidl_7d: pd.Series,
    c_in_map: dict[str, pd.Series],
    c_out_map: dict[str, pd.Series],
    eq_syms: set[str],
) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return `(first_valid_decision, eval_start_utc, end_close_utc)` strictly post-warmup."""
    valid_dates = []
    for ts in all_eq_closes:
        if ts < EWMA_REGIME_START:
            continue
        if np.isfinite(ou_df.loc[ts, "kappa"]) and np.isfinite(ou_df.loc[ts, "kappa0"]) and np.isfinite(r_buidl_7d.loc[ts]):
            if all(np.isfinite(c_in_map[s].loc[ts]) and np.isfinite(c_out_map[s].loc[ts]) for s in eq_syms):
                valid_dates.append(ts)
    if not valid_dates:
        raise ValueError("No valid post-warmup decision dates found")
    first_valid_decision = valid_dates[0]
    pos_idx = all_eq_closes.get_loc(first_valid_decision)
    if not isinstance(pos_idx, (int, np.integer)) or pos_idx < 1:
        raise ValueError(f"Invalid first post-warmup index for {first_valid_decision}")
    eval_start_utc = all_eq_closes[pos_idx - 1] + HOUR  # flat anchor: 2026-06-15 20:00 UTC
    end_close_utc = all_eq_closes[-1] + HOUR            # terminal close: 2026-11-20 21:00 UTC
    return first_valid_decision, eval_start_utc, end_close_utc


def run_theory_switching_comparison(
    directory: Path = OUT,
    cap_raw: Path = CAP_RAW,
    write_outputs: bool = True,
    use_vol_cap: bool = False,
    use_liquidity_cap: bool = False,
    rebalance_deadband: float = 0.20,
    ctx: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run apples-to-apples 5-policy comparison from first post-warmup NYSE close.

    Defaults to the parsimonious primary baseline (`Fixed4 + Uniform15 + DB20`), where
    `Theory_CostAmort` already prices per-symbol market impact without stacking `VolOnly` or `LiqCap15`.
    """
    ctx = _prepare_switching_context(directory, cap_raw) if ctx is None else ctx
    panels = ctx["panels_vol"] if use_vol_cap else ctx["panels_f4"]
    eq_syms = ctx["eq_syms"]
    raw_eq_bars = ctx["raw_eq_bars"]
    bar_stats = ctx["bar_stats"]
    eq_raw = ctx["eq_raw"]
    full_clock = ctx["full_clock"]
    r_buidl_7d = ctx["r_buidl_7d"]
    all_eq_closes = ctx["all_eq_closes"]
    ou_df = ctx["ou_df"]
    block_closes = ctx["block_closes"]
    block_state_map = ctx["block_state_map"]
    books = ctx["books"]
    share5_map = ctx["share5_map"]
    recent_scale_map = ctx["recent_scale_map"]

    if use_liquidity_cap:
        caps_map = build_causal_liquidity_caps(panels, eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)
    else:
        caps_map = {s: pd.Series(0.15, index=full_clock) for s in panels}
    base_capped_full = {s: p.assign(capital_cap=caps_map[s]) for s, p in panels.items()}

    c_in_map, c_out_map = build_causal_equity_cost_series(
        base_capped_full, eq_syms, raw_eq_bars, caps_map, r_buidl_7d, target_aum_usd=10e6
    )
    first_valid_decision, eval_start_utc, end_close_utc = _resolve_eval_window(
        all_eq_closes, ou_df, r_buidl_7d, c_in_map, c_out_map, eq_syms
    )

    sliced_clock = full_clock[full_clock >= eval_start_utc]
    token = buidl_hourly_return(sliced_clock)
    no_yield = pd.Series(0.0, index=sliced_clock)
    wire = pd.Series(build_fedwire_hourly_mask(pd.Series(sliced_clock)), index=sliced_clock)
    closes = _equity_closes({s: base_capped_full[s].loc[eval_start_utc:] for s in eq_syms})
    assert (closes[-1] + HOUR) == end_close_utc, "Terminal close mismatch"
    token_nav = (1.0 + token).cumprod()
    token_nav.index = sliced_clock + HOUR
    benchmark = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([eval_start_utc])), token_nav.loc[closes + HOUR]])
    start_ts, end_ts = benchmark.index[[0, -1]]
    passive_return = float(benchmark.iloc[-1] / benchmark.iloc[0] - 1.0)
    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))

    policies = ["Exit_0_SymCrypto", "Exit_SymBand", "Exit_SymBand_5d", "Theory_CostAmort", "Theory_Bellman_5d"]
    acct_cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]
    summary_rows: list[dict] = []
    cap_rows: list[dict] = []
    exit0_net10_nav: pd.Series | None = None

    for pol in policies:
        inp, th_diag = build_policy_panels(
            base_capped_full,
            eq_raw,
            eq_syms,
            r_buidl_7d,
            c_in_map,
            c_out_map,
            ou_df,
            block_closes,
            block_state_map,
            eval_start_utc,
            pol,
        )
        bk_usdt, ords_usdt = simulate_common_capital(
            inp, eq_syms, no_yield, wire, buffer=0.02, cap=0.15, rebalance_deadband=rebalance_deadband
        )
        np.testing.assert_allclose(bk_usdt[acct_cols].sum(axis=1), bk_usdt.nav, rtol=0.0, atol=1e-10)
        assert (bk_usdt.index[-1] + HOUR) == end_ts, "Ledger terminal hour mismatch"
        hourly_win = bk_usdt.loc[start_ts : end_ts - HOUR].copy()
        usdt_ret_pct = float((hourly_win.nav.iloc[-1] - 1.0) * 100.0)
        rates_win = buidl_hourly_return(hourly_win.index)
        idle_inc = hourly_win.idle_accrual_base * rates_win
        margin_inc = hourly_win.margin_accrual_base * rates_win
        nav_both_bars = hourly_win.nav + (idle_inc + margin_inc).cumsum()
        nav_both_bars.index = hourly_win.index + HOUR
        nav_both = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([start_ts])), nav_both_bars])
        close_nav = nav_both.loc[benchmark.index]
        base_nav = 1.0
        both_ret_pct = float((close_nav.iloc[-1] / base_nav - 1.0) * 100.0)
        prem_bp = float((close_nav.iloc[-1] / base_nav - 1.0 - passive_return) * 10_000.0)
        fdiag = _funding_and_entry_diagnostics(
            bk_usdt, ords_usdt, inp, eq_syms, benchmark.index, start_ts, end_ts, base_nav, prospective_mode=True
        )
        total_dep_pct = float(
            ((hourly_win.spot_value + hourly_win.margin + hourly_win.haircut_lock) / hourly_win.nav).mean() * 100.0
        )

        # On-ledger OES (2% haircut, 25bp/yr custody)
        bk_oes, _ = simulate_common_capital(
            inp,
            eq_syms,
            token,
            wire,
            buffer=0.02,
            cap=0.15,
            margin_haircut=0.02,
            margin_yield_on=True,
            margin_yield_equities=True,
            custody_fee_hourly=custody_25bp_h,
            rebalance_deadband=rebalance_deadband,
        )
        np.testing.assert_allclose(bk_oes[acct_cols].sum(axis=1), bk_oes.nav, rtol=0.0, atol=1e-10)
        oes_win = bk_oes.loc[start_ts : end_ts - HOUR]
        oes_ret_pct = float((oes_win.nav.iloc[-1] - 1.0) * 100.0)
        oes_liqs = int(oes_win["liquidations"].sum())
        oes_shortfall_hours = int((oes_win["margin_shortfall"] > 1e-12).sum())
        oes_shortfall_cum_bp = float(oes_win["margin_shortfall"].sum() * 10_000.0)

        tr_df = _attach_bars(_window_orders(ords_usdt, start_ts, end_ts), bar_stats)
        both_leg = tr_df["spot_notional_nav"] + tr_df["perp_notional_nav"]
        turnover = float(both_leg.sum() / base_nav)
        ee_turn = float(both_leg[tr_df["kind"].isin(["enter", "exit"])].sum() / base_nav)
        pov_10m = (
            (tr_df["perp_notional_nav"].to_numpy(dtype=float) / base_nav * 10e6)
            / np.maximum(tr_df["qvol"].to_numpy(dtype=float), 1.0)
            * 100.0
        )
        p90_pov = float(np.percentile(pov_10m, 90)) if len(pov_10m) else 0.0
        max_pov = float(np.max(pov_10m)) if len(pov_10m) else 0.0

        net10_nav = _post_impact_close_nav(nav_both, benchmark.index, tr_df, books, 10e6, y_coeff=0.7, spot_extra_bp=0.0)
        ev10_y07 = _evaluate_aum(tr_df, base_nav, 10e6, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7)
        # Strict accounting parity between daily post-impact NAV and aggregate `_evaluate_aum`
        np.testing.assert_allclose(
            (float(net10_nav.iloc[-1] / net10_nav.iloc[0] - 1.0) - passive_return) * 10_000.0,
            prem_bp - ev10_y07["extra_cost_bp_start_nav"],
            rtol=0.0,
            atol=1e-8,
        )

        net10_ci_lo, net10_ci_hi = _paired_interval(net10_nav, benchmark, block=5)
        if exit0_net10_nav is None:
            exit0_net10_nav = net10_nav.copy()
            diff_bp, diff_lo, diff_hi = 0.0, 0.0, 0.0
        else:
            e0_r = float(exit0_net10_nav.iloc[-1] / exit0_net10_nav.iloc[0] - 1.0)
            diff_bp = float((net10_nav.iloc[-1] / net10_nav.iloc[0] - 1.0 - e0_r) * 10_000.0)
            diff_lo, diff_hi = _paired_interval(net10_nav, exit0_net10_nav, block=5)

        be_y07 = _solve_target_aum(tr_df, base_nav, prem_bp, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7) / 1e6
        ev10_l2 = _evaluate_aum(tr_df, base_nav, 10e6, "l2_sweep", books, share5_map, recent_scale_map, 0.0, 0.0)
        be_l2 = _solve_target_aum(tr_df, base_nav, prem_bp, "l2_sweep", books, share5_map, recent_scale_map, 0.0, 0.0) / 1e6

        n_pos_6 = 0
        for mlabel, mkind, yc, sp_bp in [
            ("Hist_1h_Sqrt_Y07_Spot0", "hist_1h", 0.7, 0.0),
            ("Hist_1h_Sqrt_Y07_Spot1bp", "hist_1h", 0.7, 1.0),
            ("Hist_1h_Sqrt_Y05_Spot0", "hist_1h", 0.5, 0.0),
            ("Recent_NovDec_1h_Sqrt_Y07_Spot0", "recent_1h", 0.7, 0.0),
            ("Live_L2_OffHours_Sweep_Spot0", "l2_sweep", 0.0, 0.0),
            ("Live_L2_OffHours_Sweep_Spot1bp", "l2_sweep", 0.0, 1.0),
        ]:
            ev = _evaluate_aum(tr_df, base_nav, 10e6, mkind, books, share5_map, recent_scale_map, sp_bp, yc)
            be = _solve_target_aum(tr_df, base_nav, prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, yc) / 1e6
            net_10 = prem_bp - ev["extra_cost_bp_start_nav"]
            if net_10 > 0:
                n_pos_6 += 1
            cap_rows.append(
                {
                    "policy": pol,
                    "model": mlabel,
                    "extra_cost_10m_bp": ev["extra_cost_bp_start_nav"],
                    "net_10m_bp": net_10,
                    "breakeven_musd": be,
                }
            )

        summary_rows.append(
            {
                "policy": pol,
                "use_vol_cap": use_vol_cap,
                "use_liquidity_cap": use_liquidity_cap,
                "rebalance_deadband": rebalance_deadband,
                "flat_anchor_utc": start_ts.isoformat(),
                "first_decision_utc": first_valid_decision.isoformat(),
                "end_utc": end_ts.isoformat(),
                "sessions": len(benchmark) - 1,
                "passive_pct": round(passive_return * 100.0, 4),
                "usdt_pct": round(usdt_ret_pct, 4),
                "buidl_pct": round(both_ret_pct, 4),
                "oes_pct": round(oes_ret_pct, 4),
                "pre_excess_bp": round(prem_bp, 2),
                "extra_10m_y07_bp": round(ev10_y07["extra_cost_bp_start_nav"], 2),
                "net_10m_y07_bp": round(prem_bp - ev10_y07["extra_cost_bp_start_nav"], 2),
                "net_10m_ci_lo_pp": round(net10_ci_lo, 3),
                "net_10m_ci_hi_pp": round(net10_ci_hi, 3),
                "diff_exit0_10m_bp": round(diff_bp, 2),
                "diff_exit0_ci_lo_pp": round(diff_lo, 3),
                "diff_exit0_ci_hi_pp": round(diff_hi, 3),
                "be_y07_musd": round(be_y07, 2),
                "net_10m_l2_bp": round(prem_bp - ev10_l2["extra_cost_bp_start_nav"], 2),
                "be_l2_musd": round(be_l2, 2),
                "n_pos_6models": n_pos_6,
                "turnover_x": round(turnover, 2),
                "enter_exit_x": round(ee_turn, 2),
                "gross_neg_fr_bp": round(fdiag["gross_neg_funding_paid_bp"], 2),
                "mdd_10m_pct": round(_mdd(net10_nav), 3),
                "deployed_pct": round(total_dep_pct, 1),
                "idle_int_bp": round(float(idle_inc.sum() * 10_000.0), 2),
                "margin_int_bp": round(float(margin_inc.sum() * 10_000.0), 2),
                "p90_pov_10m_pct": round(p90_pov, 1),
                "max_pov_10m_pct": round(max_pov, 1),
                "oes_liqs": oes_liqs,
                "oes_shortfall_hours": oes_shortfall_hours,
                "oes_shortfall_cum_bp": round(oes_shortfall_cum_bp, 1),
                "med_x_in_pct": round(th_diag["med_x_in_pct"], 2),
                "med_x_out_pct": round(th_diag["med_x_out_pct"], 2),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    cap_df = pd.DataFrame(cap_rows)
    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(directory / "theory_switching_summary.csv", index=False)
        cap_df.to_csv(directory / "theory_switching_capacity.csv", index=False)
    return summary_df, cap_df


def run_parsimony_ablation(
    directory: Path = OUT,
    cap_raw: Path = CAP_RAW,
    write_outputs: bool = True,
    ctx: dict | None = None,
) -> pd.DataFrame:
    """Drop-one / parsimony ablation separating core controls (`DB20`, `Theory_CostAmort`) from optional guards (`VolOnly`, `LiqCap15`)."""
    ctx = _prepare_switching_context(directory, cap_raw) if ctx is None else ctx
    eq_syms = ctx["eq_syms"]
    raw_eq_bars = ctx["raw_eq_bars"]
    bar_stats = ctx["bar_stats"]
    eq_raw = ctx["eq_raw"]
    full_clock = ctx["full_clock"]
    r_buidl_7d = ctx["r_buidl_7d"]
    all_eq_closes = ctx["all_eq_closes"]
    ou_df = ctx["ou_df"]
    block_closes = ctx["block_closes"]
    block_state_map = ctx["block_state_map"]
    books = ctx["books"]
    share5_map = ctx["share5_map"]
    recent_scale_map = ctx["recent_scale_map"]

    uniform_caps = {s: pd.Series(0.15, index=full_clock) for s in ctx["panels_f4"]}
    caps_f4 = build_causal_liquidity_caps(ctx["panels_f4"], eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)
    caps_vol = build_causal_liquidity_caps(ctx["panels_vol"], eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)

    # Common evaluation window anchored by primary baseline
    base_ref = {s: p.assign(capital_cap=uniform_caps[s]) for s, p in ctx["panels_f4"].items()}
    cin_ref, cout_ref = build_causal_equity_cost_series(base_ref, eq_syms, raw_eq_bars, uniform_caps, r_buidl_7d, target_aum_usd=10e6)
    _, eval_start_utc, _ = _resolve_eval_window(all_eq_closes, ou_df, r_buidl_7d, cin_ref, cout_ref, eq_syms)

    sliced_clock = full_clock[full_clock >= eval_start_utc]
    token = buidl_hourly_return(sliced_clock)
    no_yield = pd.Series(0.0, index=sliced_clock)
    wire = pd.Series(build_fedwire_hourly_mask(pd.Series(sliced_clock)), index=sliced_clock)
    closes = _equity_closes({s: base_ref[s].loc[eval_start_utc:] for s in eq_syms})
    token_nav = (1.0 + token).cumprod()
    token_nav.index = sliced_clock + HOUR
    benchmark = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([eval_start_utc])), token_nav.loc[closes + HOUR]])
    start_ts, end_ts = benchmark.index[[0, -1]]
    passive_return = float(benchmark.iloc[-1] - 1.0)
    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))

    specs = [
        ("Primary_Simple (Fixed4 + Unif15 + DB20 + Theory)", ctx["panels_f4"], uniform_caps, 0.20, "Theory_CostAmort"),
        ("Opt_LiqCap (Fixed4 + LiqCap15 + DB20 + Theory)", ctx["panels_f4"], caps_f4, 0.20, "Theory_CostAmort"),
        ("Opt_VolOnly (VolOnly + Unif15 + DB20 + Theory)", ctx["panels_vol"], uniform_caps, 0.20, "Theory_CostAmort"),
        ("Full_4Knob (VolOnly + LiqCap15 + DB20 + Theory)", ctx["panels_vol"], caps_vol, 0.20, "Theory_CostAmort"),
        ("Drop_DB20 (Fixed4 + Unif15 + DB0 + Theory)", ctx["panels_f4"], uniform_caps, 0.00, "Theory_CostAmort"),
        ("Drop_Theory (Fixed4 + Unif15 + DB20 + Exit0)", ctx["panels_f4"], uniform_caps, 0.20, "Exit_0_SymCrypto"),
        ("Bare (Fixed4 + Unif15 + DB0 + Exit0)", ctx["panels_f4"], uniform_caps, 0.00, "Exit_0_SymCrypto"),
    ]
    rows: list[dict] = []
    for label, pmap, cmap, db, pol in specs:
        bmap = {s: p.assign(capital_cap=cmap[s]) for s, p in pmap.items()}
        cim, com = build_causal_equity_cost_series(bmap, eq_syms, raw_eq_bars, cmap, r_buidl_7d, target_aum_usd=10e6)
        inp, _ = build_policy_panels(bmap, eq_raw, eq_syms, r_buidl_7d, cim, com, ou_df, block_closes, block_state_map, eval_start_utc, pol)
        bk0, ords0 = simulate_common_capital(inp, eq_syms, no_yield, wire, buffer=0.02, cap=0.15, rebalance_deadband=db)
        hw = bk0.loc[start_ts : end_ts - HOUR]
        rw = buidl_hourly_return(hw.index)
        nb = hw.nav + (hw.idle_accrual_base * rw + hw.margin_accrual_base * rw).cumsum()
        nb.index = hw.index + HOUR
        cn = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([start_ts])), nb]).loc[benchmark.index]
        buidl_r = float((cn.iloc[-1] - 1.0) * 100.0)
        prem_bp = float((cn.iloc[-1] - 1.0 - passive_return) * 10_000.0)
        tr = _attach_bars(_window_orders(ords0, start_ts, end_ts), bar_stats)
        ev10 = _evaluate_aum(tr, 1.0, 10e6, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7)
        ev_l2 = _evaluate_aum(tr, 1.0, 10e6, "l2_sweep", books, share5_map, recent_scale_map, 0.0, 0.0)
        be = _solve_target_aum(tr, 1.0, prem_bp, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7) / 1e6
        bk_o, _ = simulate_common_capital(
            inp, eq_syms, token, wire, buffer=0.02, cap=0.15,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=custody_25bp_h, rebalance_deadband=db,
        )
        hwo = bk_o.loc[start_ts : end_ts - HOUR]
        rows.append(
            {
                "config": label,
                "buidl_pct": round(buidl_r, 4),
                "oes_pct": round(float((hwo.nav.iloc[-1] - 1.0) * 100.0), 4),
                "orders": len(tr),
                "turnover_x": round(float((tr["spot_notional_nav"] + tr["perp_notional_nav"]).sum()), 2),
                "extra_10m_y07_bp": round(ev10["extra_cost_bp_start_nav"], 2),
                "net_10m_y07_bp": round(prem_bp - ev10["extra_cost_bp_start_nav"], 2),
                "be_y07_musd": round(be, 2),
                "net_10m_l2_bp": round(prem_bp - ev_l2["extra_cost_bp_start_nav"], 2),
                "max_pov_10m_pct": round(ev10["max_1h_pov_pct"], 1),
                "oes_shortfall_hours": int((hwo["margin_shortfall"] > 1e-12).sum()),
                "oes_shortfall_cum_bp": round(float(hwo["margin_shortfall"].sum() * 10_000.0), 1),
                "oes_liqs": int(hwo["liquidations"].sum()),
            }
        )
    df = pd.DataFrame(rows)
    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        df.to_csv(directory / "theory_switching_parsimony.csv", index=False)
    return df


def run_collateral_ladder(
    directory: Path = OUT,
    cap_raw: Path = CAP_RAW,
    write_outputs: bool = True,
    use_vol_cap: bool = False,
    use_liquidity_cap: bool = False,
    rebalance_deadband: float = 0.20,
    ctx: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return `(ladder_df, buffer_df, oes_df)` for `Theory_CostAmort` on the specified baseline."""
    ctx = _prepare_switching_context(directory, cap_raw) if ctx is None else ctx
    panels = ctx["panels_vol"] if use_vol_cap else ctx["panels_f4"]
    eq_syms = ctx["eq_syms"]
    raw_eq_bars = ctx["raw_eq_bars"]
    bar_stats = ctx["bar_stats"]
    eq_raw = ctx["eq_raw"]
    full_clock = ctx["full_clock"]
    r_buidl_7d = ctx["r_buidl_7d"]
    all_eq_closes = ctx["all_eq_closes"]
    ou_df = ctx["ou_df"]
    block_closes = ctx["block_closes"]
    block_state_map = ctx["block_state_map"]
    books = ctx["books"]
    share5_map = ctx["share5_map"]
    recent_scale_map = ctx["recent_scale_map"]

    caps_map = (
        build_causal_liquidity_caps(panels, eq_syms, bar_stats, target_aum_usd=10e6, pov_limit=0.15, max_cap=0.15)
        if use_liquidity_cap
        else {s: pd.Series(0.15, index=full_clock) for s in panels}
    )
    base_capped_full = {s: p.assign(capital_cap=caps_map[s]) for s, p in panels.items()}
    c_in_map, c_out_map = build_causal_equity_cost_series(
        base_capped_full, eq_syms, raw_eq_bars, caps_map, r_buidl_7d, target_aum_usd=10e6
    )
    _, eval_start_utc, _ = _resolve_eval_window(all_eq_closes, ou_df, r_buidl_7d, c_in_map, c_out_map, eq_syms)

    sliced_clock = full_clock[full_clock >= eval_start_utc]
    token = buidl_hourly_return(sliced_clock)
    no_yield = pd.Series(0.0, index=sliced_clock)
    wire = pd.Series(build_fedwire_hourly_mask(pd.Series(sliced_clock)), index=sliced_clock)
    closes = _equity_closes({s: base_capped_full[s].loc[eval_start_utc:] for s in eq_syms})
    token_nav = (1.0 + token).cumprod()
    token_nav.index = sliced_clock + HOUR
    benchmark = pd.concat([pd.Series([1.0], index=pd.DatetimeIndex([eval_start_utc])), token_nav.loc[closes + HOUR]])
    start_ts, end_ts = benchmark.index[[0, -1]]
    passive_pct = float((benchmark.iloc[-1] - 1.0) * 100.0)
    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))

    inp, _ = build_policy_panels(
        base_capped_full, eq_raw, eq_syms, r_buidl_7d, c_in_map, c_out_map, ou_df,
        block_closes, block_state_map, eval_start_utc, "Theory_CostAmort",
    )
    bk0, ords0 = simulate_common_capital(inp, eq_syms, no_yield, wire, buffer=0.02, cap=0.15, rebalance_deadband=rebalance_deadband)
    hw = bk0.loc[start_ts : end_ts - HOUR]
    rw = buidl_hourly_return(hw.index)
    idle_i = hw.idle_accrual_base * rw
    marg_i = hw.margin_accrual_base * rw
    usdt_pre = float((hw.nav.iloc[-1] - 1.0) * 100.0)
    idle_pre = float(((hw.nav + idle_i.cumsum()).iloc[-1] - 1.0) * 100.0)
    both_pre = float(((hw.nav + (idle_i + marg_i).cumsum()).iloc[-1] - 1.0) * 100.0)
    tr = _attach_bars(_window_orders(ords0, start_ts, end_ts), bar_stats)

    bk_oes, ords_oes = simulate_common_capital(
        inp, eq_syms, token, wire, buffer=0.02, cap=0.15,
        margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
        custody_fee_hourly=custody_25bp_h, rebalance_deadband=rebalance_deadband,
    )
    hwo = bk_oes.loc[start_ts : end_ts - HOUR]
    oes_pre = float((hwo.nav.iloc[-1] - 1.0) * 100.0)
    tr_oes = _attach_bars(_window_orders(ords_oes, start_ts, end_ts), bar_stats)

    # Unconstrained 24/7 USDT cash ledger (zero yield, zero Fedwire lock, buffer=0 -> only equity T+1 remains)
    wire_247 = pd.Series(True, index=sliced_clock)
    bk_usdt247, ords_usdt247 = simulate_common_capital(
        inp, eq_syms, no_yield, wire_247, buffer=0.0, cap=0.15, rebalance_deadband=rebalance_deadband
    )
    hw_u247 = bk_usdt247.loc[start_ts : end_ts - HOUR]
    usdt247_pre = float((hw_u247.nav.iloc[-1] - 1.0) * 100.0)
    tr_u247 = _attach_bars(_window_orders(ords_usdt247, start_ts, end_ts), bar_stats)

    # 1) Collateral ladder (fixed-path counterfactual + unconstrained 24/7 USDT + on-ledger OES)
    ladder_rows = [
        {
            "tier": "Passive_BUIDL",
            "pre_ret_pct": round(passive_pct, 4),
            "extra_10m_y07_pp": 0.0,
            "net_10m_pct": round(passive_pct, 4),
            "vs_passive_pp": 0.0,
            "be_y07_musd": np.nan,
            "liqs": 0,
        }
    ]
    usdt_net10 = None
    for tier, pre, tdf, liqs in [
        ("USDT_Only_SamePath", usdt_pre, tr, int(hw["liquidations"].sum())),
        ("USDT_24x7_NoWire", usdt247_pre, tr_u247, int(hw_u247["liquidations"].sum())),
        ("BUIDL_Idle_Only", idle_pre, tr, int(hw["liquidations"].sum())),
        ("BUIDL_Idle_And_Margin", both_pre, tr, int(hw["liquidations"].sum())),
        ("BUIDL_OES_2pct_25bp", oes_pre, tr_oes, int(hwo["liquidations"].sum())),
    ]:
        c10_pp = _evaluate_aum(tdf, 1.0, 10e6, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7)["extra_cost_bp_start_nav"] / 100.0
        net10 = pre - c10_pp
        if tier == "USDT_Only_SamePath":
            usdt_net10 = net10
        be = _solve_target_aum(tdf, 1.0, (pre - passive_pct) * 100.0, "hist_1h", books, share5_map, recent_scale_map, 0.0, 0.7) / 1e6
        ladder_rows.append(
            {
                "tier": tier,
                "pre_ret_pct": round(pre, 4),
                "extra_10m_y07_pp": round(c10_pp, 4),
                "net_10m_pct": round(net10, 4),
                "vs_passive_pp": round(net10 - passive_pct, 4),
                "be_y07_musd": round(be, 2),
                "liqs": liqs,
            }
        )
    ladder_df = pd.DataFrame(ladder_rows)
    vs_u = (ladder_df["net_10m_pct"] - usdt_net10).round(4)
    ladder_df["vs_usdt_pp"] = vs_u.where(vs_u.abs() > 1e-9, 0.0)

    # 2) Buffer 0/2/5% sweep on OES ledger
    buf_rows = []
    for b in [0.0, 0.02, 0.05]:
        bkb, _ = simulate_common_capital(
            inp, eq_syms, token, wire, buffer=b, cap=0.15,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=custody_25bp_h, rebalance_deadband=rebalance_deadband,
        )
        wb = bkb.loc[start_ts : end_ts - HOUR]
        buf_rows.append(
            {
                "buffer_pct": int(round(b * 100)),
                "oes_ret_pct": round(float((wb.nav.iloc[-1] - 1.0) * 100.0), 4),
                "shortfall_hours": int((wb["margin_shortfall"] > 1e-12).sum()),
                "shortfall_cum_bp": round(float(wb["margin_shortfall"].sum() * 10_000.0), 1),
                "liqs": int(wb["liquidations"].sum()),
            }
        )
    buffer_df = pd.DataFrame(buf_rows)

    # 3) OES friction & equity eligibility sensitivity (2% buffer)
    oes_rows = []
    for lbl, hc, cf, eq_el in [
        ("Frictionless_OnLedger", 0.0, 0.0, True),
        ("OES_2pct_25bp", 0.02, custody_25bp_h, True),
        ("Equity_Ineligible", 0.02, custody_25bp_h, False),
    ]:
        bke, _ = simulate_common_capital(
            inp, eq_syms, token, wire, buffer=0.02, cap=0.15,
            margin_haircut=hc, margin_yield_on=True, margin_yield_equities=eq_el,
            custody_fee_hourly=cf, rebalance_deadband=rebalance_deadband,
        )
        we = bke.loc[start_ts : end_ts - HOUR]
        r_e = float((we.nav.iloc[-1] - 1.0) * 100.0)
        oes_rows.append(
            {
                "scenario": lbl,
                "ret_pct": round(r_e, 4),
                "vs_passive_pp": round(r_e - passive_pct, 4),
                "liqs": int(we["liquidations"].sum()),
            }
        )
    oes_df = pd.DataFrame(oes_rows)

    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        ladder_df.to_csv(directory / "theory_switching_collateral_ladder.csv", index=False)
    return ladder_df, buffer_df, oes_df


if __name__ == "__main__":
    shared_ctx = _prepare_switching_context()
    summary_df, cap_df = run_theory_switching_comparison(ctx=shared_ctx)
    parsimony_df = run_parsimony_ablation(ctx=shared_ctx)
    ladder_df, buffer_df, oes_df = run_collateral_ladder(ctx=shared_ctx)
    print("=== Simplified Primary Baseline (Fixed4 + Uniform15 + DB20, 111 sessions) ===")
    cols = [
        "policy", "sessions", "usdt_pct", "buidl_pct", "oes_pct", "pre_excess_bp", "extra_10m_y07_bp",
        "net_10m_y07_bp", "diff_exit0_10m_bp", "be_y07_musd", "net_10m_l2_bp", "be_l2_musd",
        "n_pos_6models", "turnover_x", "oes_shortfall_hours", "oes_liqs", "med_x_in_pct", "med_x_out_pct",
    ]
    print(summary_df[cols].to_string(index=False))
    print("\n=== Parsimony / Drop-One Ablation ===")
    print(parsimony_df.to_string(index=False))
    print("\n=== 4-Tier USDT vs BUIDL Collateral Ladder ===")
    print(ladder_df.to_string(index=False))
    print("\n=== Buffer 0/2/5% (OES) ===")
    print(buffer_df.to_string(index=False))
    print("\n=== OES Eligibility Sensitivity ===")
    print(oes_df.to_string(index=False))
