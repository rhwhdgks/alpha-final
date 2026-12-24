"""Krestenko et al. (2026) dynamic collateral control adapted to 5.6-year crypto carry.

Applies Krestenko, Butov, Berezovskiy & Bolotin (2026, arXiv:2605.05089) exact published
parameters (180-day causal hourly volatility, 1.5x volatility stress, Variant 2 liquidation
budget `eps=0.001`, lower solvency trigger `h_liq=3h, eps_liq=1e-4`, zero post-hoc tuning)
extended to 5-coin common capital (`BTC, ETH, SOL, XRP, DOGE`) with:
  - Dynamic Fedwire settlement horizon `h_t = max(24h, hours_to_next_fedwire_open)`
  - 24/7 lower-bound emergency solvency intervention (`top_up` first, then self-funding
    spot+perp deleverage when Fedwire is closed and cash buffer is exhausted)
  - Conservative emergency 5-minute impact penalty on `emergency_deleverage` orders at $10M
  - Transparent 3-era institutional timeline:
      * Pre-BUIDL proxy (2021-04-01 ~ 2024-03-31): lagged DTB3 - 20bp
      * Post-BUIDL / Pre-Binance-OES (2024-04-01 ~ 2025-11-13): retrospective OES scenario
      * Post-Binance-OES live (2025-11-14 ~ 2026-10-31): post-announcement OES era
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import erfc

from finda_perp.collateral.calendar import build_fedwire_open_dates
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.common_capital_theory_switching import fit_pooled_ou_5session
from finda_perp.experiments.crypto_carry_overlay import SYMBOLS
from finda_perp.strategies.arb_replication import FEE_TIERS, HOURS_PER_YEAR, KAPPA_ANN, compute_rho
from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask, compute_vol_only_leverage_schedule
from finda_perp.strategies.common_capital import simulate_common_capital

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "runs" / "crypto_dynamic_collateral"
START = pd.Timestamp("2021-04-01 00:00:00+00:00")  # Full 180d causal warmup after SOL 2020-10-01
END = pd.Timestamp("2026-10-31 23:00:00+00:00")
HOUR = pd.Timedelta("1h")
ACCT_COLS = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]


def krestenko_pi_liq(alpha: float, sigma_ann: float, h_yr: float, theta_f: float = 0.005) -> float:
    """First-passage liquidation probability under driftless GBM (Krestenko et al. 2026, Eq. 16-17)."""
    alpha_liq = theta_f / (1.0 + theta_f)
    if alpha <= alpha_liq + 1e-12:
        return 1.0
    if alpha >= 1.0 - 1e-12:
        return 0.0
    z = 1.0 / ((1.0 + theta_f) * (1.0 - alpha))
    if z <= 1.0:
        return 1.0
    ln_z = float(np.log(z))
    sig_sq_h = max(float(sigma_ann) * float(np.sqrt(max(h_yr, 1e-12))), 1e-12)
    nu = -0.5  # conservative driftless prior (mu = 0)
    a1 = ln_z / (np.sqrt(2.0) * sig_sq_h) - (nu * sig_sq_h) / np.sqrt(2.0)
    a2 = ln_z / (np.sqrt(2.0) * sig_sq_h) + (nu * sig_sq_h) / np.sqrt(2.0)
    return float(0.5 * erfc(a1) + 0.5 * (z ** (2.0 * nu)) * erfc(a2))


def krestenko_alpha_star(
    sigma_ann: float,
    h_hours: float,
    theta_f: float = 0.005,
    eps: float = 0.001,
    stress: float = 1.5,
) -> float:
    """Solve Variant 2 risk-constrained collateral share `Pi_liq(alpha; h) = eps` (Eq. 25-26)."""
    sig = max(float(sigma_ann) * float(stress), 0.05)
    h_yr = float(h_hours) / HOURS_PER_YEAR
    lo = theta_f / (1.0 + theta_f) + 1e-6
    hi = 0.99
    if krestenko_pi_liq(lo, sig, h_yr, theta_f) <= eps:
        return lo
    if krestenko_pi_liq(hi, sig, h_yr, theta_f) >= eps:
        return hi
    return float(brentq(lambda a: krestenko_pi_liq(a, sig, h_yr, theta_f) - eps, lo, hi, xtol=1e-6))


def fedwire_horizon_hours(
    clock: pd.DatetimeIndex, min_hours: float = 24.0, mode: str = "closed_only"
) -> pd.Series:
    """Strictly calendar-known Fedwire collateral risk horizon in hours.

    Modes:
    - `closed_only`: hours from bar `t` until the next Fedwire-open bar, floored at `min_hours`
      (always `min_hours` whenever Fedwire is currently open; measures off-wire wait only).
    - `next_rebal_open`: `min{u >= min_hours : FedwireOpen(t + u) == True}` — exact hours until
      the first Fedwire-open bar at or after the `min_hours` (24h) rebalance cadence
      (e.g. Friday 15:00 UTC -> Monday 01:00 UTC = 58h; Monday US holiday -> 82h).
    """
    if mode not in ("closed_only", "next_rebal_open"):
        raise ValueError(f"Unsupported fedwire_horizon_hours mode: {mode}")
    min_step = int(round(float(min_hours)))
    # Extend 14 days past end so terminal bars always see the exact next official Fedwire opening.
    ext_clock = pd.date_range(clock[0], clock[-1] + pd.Timedelta(days=14), freq="h")
    wire_ext = np.asarray(build_fedwire_hourly_mask(pd.Series(ext_clock)), dtype=bool)
    n_ext = len(ext_clock)
    next_open = np.full(n_ext, n_ext, dtype=int)
    nxt = n_ext
    for idx in range(n_ext - 1, -1, -1):
        if wire_ext[idx]:
            nxt = idx
        next_open[idx] = nxt
    base_idx = np.arange(len(clock))
    if mode == "closed_only":
        wait_h = np.maximum(float(min_hours), (next_open[: len(clock)] - base_idx).astype(float))
    else:
        wait_h = (next_open[base_idx + min_step] - base_idx).astype(float)
    return pd.Series(wait_h, index=clock, dtype=float)


def build_fed_board_open_dates(start_date: str, end_date: str) -> pd.DatetimeIndex:
    """Official Federal Reserve Board (K.8 / H.15 publication) business days.

    Unlike Fedwire (which stays open on Friday when a fixed holiday falls on Saturday),
    the Federal Reserve Board observes Saturday fixed holidays on the preceding Friday
    (e.g., Saturday 2026-07-04 -> Friday 2026-07-03 Board holiday, no H.15 release).
    """
    import datetime as dt

    def nth_weekday(yr: int, mo: int, wd: int, n: int) -> dt.date:
        d = dt.date(yr, mo, 1)
        return d + dt.timedelta(days=(wd - d.weekday()) % 7 + 7 * (n - 1))

    def last_weekday(yr: int, mo: int, wd: int) -> dt.date:
        d = dt.date(yr, 12, 31) if mo == 12 else dt.date(yr, mo + 1, 1) - dt.timedelta(days=1)
        return d - dt.timedelta(days=(d.weekday() - wd) % 7)

    y0 = pd.Timestamp(start_date).year - 1
    y1 = pd.Timestamp(end_date).year + 1
    holidays: set[dt.date] = set()
    for yr in range(y0, y1 + 1):
        fixed_list = [(1, 1), (7, 4), (11, 11), (12, 25)]
        if yr >= 2022:
            fixed_list.append((6, 19))
        for mo, dy in fixed_list:
            d = dt.date(yr, mo, dy)
            if d.weekday() == 6:  # Sunday -> observed Monday
                holidays.add(d + dt.timedelta(days=1))
            elif d.weekday() == 5:  # Saturday -> Federal Reserve Board observes preceding Friday
                holidays.add(d - dt.timedelta(days=1))
            else:
                holidays.add(d)
        holidays.add(nth_weekday(yr, 1, 0, 3))    # MLK Jr. Day
        holidays.add(nth_weekday(yr, 2, 0, 3))    # Washington's Birthday
        holidays.add(last_weekday(yr, 5, 0))      # Memorial Day
        holidays.add(nth_weekday(yr, 9, 0, 1))    # Labor Day
        holidays.add(nth_weekday(yr, 10, 0, 2))   # Columbus Day
        holidays.add(nth_weekday(yr, 11, 3, 4))   # Thanksgiving Day

    # Official Federal Reserve Board ad-hoc H.15 publication closures (verified against federalreserve.gov):
    # 2020-12-24: Executive Order federal closure (H.15 delayed to 2020-12-28)
    # 2021-06-18: first federal observance of Juneteenth (H.15 delayed to 2021-06-21)
    # 2024-12-24: Executive Order federal closure (H.15 delayed to 2024-12-26)
    # 2025-01-09: National Day of Mourning for President Jimmy Carter (H.15 delayed to 2025-01-10)
    # 2025-12-24, 2025-12-26: Executive Order federal closures (H.15 delayed to 2025-12-29)
    for adhoc in (
        dt.date(2020, 12, 24),
        dt.date(2021, 6, 18),
        dt.date(2024, 12, 24),
        dt.date(2025, 1, 9),
        dt.date(2025, 12, 24),
        dt.date(2025, 12, 26),
    ):
        holidays.add(adhoc)

    all_bd = pd.bdate_range(start=start_date, end=end_date, freq="B")
    return all_bd[~all_bd.isin(pd.DatetimeIndex(sorted(holidays)))]


def load_strict_causal_dtb3_hourly(
    clock: pd.DatetimeIndex,
    dtb3_csv: Path = Path(__file__).resolve().parents[3] / "data" / "raw" / "crypto_arb" / "fred_dtb3.csv",
) -> pd.Series:
    """Load FRED DTB3 (3-month T-bill discount basis proxy) with strict Federal Reserve H.15 publication lag.

    Federal Reserve H.15 publishes observation date `d` on the next Federal Reserve Board (K.8)
    business day at 16:15 America/New_York (observing Friday holidays for Saturday fixed dates,
    such as Friday 2026-07-03). Aligning `available_at <= decision_ts (bar_open - 1ms)` eliminates
    both 00:00 UTC vs 16:15 ET and Fedwire-vs-Board holiday look-ahead.
    """
    tb = pd.read_csv(dtb3_csv)
    tb["obs_date"] = pd.to_datetime(tb["date"], utc=True).dt.date
    tb["dtb3"] = tb["dtb3"].astype(float)
    tb = tb.sort_values("obs_date").drop_duplicates("obs_date", keep="last").dropna(subset=["dtb3"])
    open_dates = set(
        build_fed_board_open_dates(
            str(min(tb["obs_date"])),
            str(max(tb["obs_date"]) + pd.Timedelta(days=14)),
        ).date
    )
    pub_ts = []
    for d in tb["obs_date"]:
        pub_d = d + pd.Timedelta(days=1)
        while pub_d not in open_dates:
            pub_d = pub_d + pd.Timedelta(days=1)
        et_ts = pd.Timestamp(pub_d.year, pub_d.month, pub_d.day, 16, 15, tz="America/New_York")
        pub_ts.append(et_ts.tz_convert("UTC"))
    tb["available_at"] = pd.DatetimeIndex(pub_ts)
    # When multiple observation dates share a postponed publication timestamp, explicitly retain the latest obs_date.
    tb_pub = (
        tb[["obs_date", "available_at", "dtb3"]]
        .sort_values(["available_at", "obs_date"])
        .drop_duplicates("available_at", keep="last")
    )
    dec_df = pd.DataFrame({"decision_ts": clock.as_unit("ns") - pd.Timedelta(milliseconds=1)})
    tb_pub["available_at"] = tb_pub["available_at"].astype("datetime64[ns, UTC]")
    aligned = pd.merge_asof(
        dec_df,
        tb_pub[["available_at", "dtb3"]],
        left_on="decision_ts",
        right_on="available_at",
        direction="backward",
    )
    if aligned["dtb3"].isna().any():
        raise RuntimeError("NaN in strictly causal H.15 DTB3 alignment")
    return pd.Series(aligned["dtb3"].to_numpy(dtype=float), index=clock, dtype=float)


def _solve_alpha_grid(sig_series: pd.Series, h_series: pd.Series, eps: float, stress: float, theta_f: float) -> pd.Series:
    """Fast exact evaluation on daily (sig, h) rounded cache to avoid redundant brentq calls."""
    cache: dict[tuple[int, int], float] = {}
    out = np.empty(len(sig_series), dtype=float)
    s_vals = sig_series.to_numpy(dtype=float)
    h_vals = h_series.to_numpy(dtype=float)
    for k in range(len(s_vals)):
        sv = s_vals[k]
        hv = h_vals[k]
        if not np.isfinite(sv):
            # Missing volatility is treated as infeasible (alpha=0.99 > 0.50), never allowed as 1x entry
            out[k] = 0.99
            continue
        key = (int(round(sv * 1000.0)), int(round(hv)))
        val = cache.get(key)
        if val is None:
            val = krestenko_alpha_star(key[0] / 1000.0, float(key[1]), theta_f=theta_f, eps=eps, stress=stress)
            cache[key] = val
        out[k] = val
    return pd.Series(out, index=sig_series.index, dtype=float)


def _load_funding_events_for_clock(
    sym: str,
    clock: pd.DatetimeIndex,
    funding_px: pd.Series,
    expected_rates: pd.Series,
    raw_dir: Path = Path(__file__).resolve().parents[3] / "data" / "raw" / "crypto_arb",
    *, events: pd.DataFrame | None = None,
) -> pd.Series:
    """Load exact Binance millisecond funding timestamps into per-bar `(offset_ms, rate, price)` event lists."""
    fpath = raw_dir / f"{sym}_funding_raw.csv"
    raw = pd.read_csv(fpath) if events is None else events.copy()
    raw["bt"] = pd.to_datetime(raw["bar_time"], utc=True)
    raw = raw.loc[raw["bt"].between(clock[0], clock[-1])].sort_values("bt").copy()
    # One settlement per funded hour in these five panels. The event path replaces
    # hourly funding entirely, so an incomplete feed must never silently zero it.
    if not pd.DatetimeIndex(raw["bt"]).as_unit("ns").equals(expected_rates.index.as_unit("ns")):
        raise ValueError(f"[{sym}] Raw funding hours differ from hourly panel")
    if not np.isfinite(raw["fundingRate"]).all() or not np.allclose(
        raw["fundingRate"], expected_rates, rtol=0.0, atol=1e-14
    ):
        raise ValueError(f"[{sym}] Raw funding rates differ from hourly panel")
    bt_ms = raw["bt"].astype("datetime64[ns, UTC]").astype("int64") // 10**6
    raw["offset_ms"] = (raw["fundingTime_ms"].astype("int64") - bt_ms).astype(int)
    if not raw["offset_ms"].between(0, 3_599_999).all():
        raise ValueError(f"[{sym}] Funding timestamp outside its recorded hour")
    grouped: dict[pd.Timestamp, list[tuple[int, float, float]]] = {}
    for r in raw.itertuples(index=False):
        bt = pd.Timestamp(r.bt)
        panel_px = float(funding_px.loc[bt])
        px = float(r.funding_mark_price) if pd.notna(r.funding_mark_price) else panel_px
        if not np.isfinite(px) or px <= 0.0 or not np.isclose(px, panel_px, rtol=1e-12, atol=0):
            raise ValueError(f"[{sym}] Invalid funding settlement price at {bt}")
        grouped.setdefault(bt, []).append((int(r.offset_ms), float(r.fundingRate), px))
    return pd.Series([tuple(grouped.get(ts, ())) for ts in clock], index=clock, dtype=object)


def _he_daily_signal(rho: pd.Series, threshold: float) -> pd.DataFrame:
    """Use only the daily decision slot. Missing raw prices imply no signal."""
    daily = rho.index.hour == 15
    return pd.DataFrame({
        "rho": rho,
        "enter_raw": daily & rho.gt(threshold).fillna(False),
        "exit_raw": daily & rho.le(0.0).fillna(False),
    })


def prepare_crypto_context(
    start: pd.Timestamp = START, end: pd.Timestamp = END, *,
    histories: dict[str, pd.DataFrame] | None = None,
    raw_events: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """Build 5-coin hourly panels, Fedwire horizons, Krestenko schedules and three signals."""
    if histories is None:
        histories = load_asset_panels()
    clock = pd.date_range(start, end, freq="h", name="time")
    spot_fee, perp_fee = FEE_TIERS["low"]
    wire_s = pd.Series(build_fedwire_hourly_mask(pd.Series(clock)), index=clock)
    h_fedwire = fedwire_horizon_hours(clock, min_hours=24.0, mode="closed_only")
    h_fedwire_next_open = fedwire_horizon_hours(clock, min_hours=24.0, mode="next_rebal_open")
    h_const_24 = pd.Series(24.0, index=clock, dtype=float)
    h_const_3 = pd.Series(3.0, index=clock, dtype=float)
    dtb3_strict = load_strict_causal_dtb3_hourly(clock)

    # Full-history strictly causal H.15 DTB3 for non-overlapping 7-day OU Cost-Amortization blocks
    min_hist_ts = min(pd.DatetimeIndex(histories[s]["time"]).min() for s in SYMBOLS)
    full_clock = pd.date_range(min_hist_ts, end, freq="h", name="time")
    dtb3_full = load_strict_causal_dtb3_hourly(full_clock)

    base_panels: dict[str, pd.DataFrame] = {}
    lev_schedules: dict[str, dict[str, pd.Series]] = {
        k: {} for k in ("fixed4", "volcap4", "kr_1d", "kr_fedwire", "kr_fedwire_next_open")
    }
    feasible_schedules: dict[str, dict[str, pd.Series]] = {
        k: {} for k in ("kr_1d", "kr_fedwire", "kr_fedwire_next_open")
    }
    alpha_l_map: dict[str, pd.Series] = {}
    bar_stats: dict[str, pd.DataFrame] = {}
    mark_missing_map: dict[str, pd.Series] = {}
    raw_tradable_map: dict[str, pd.Series] = {}
    he_signals: dict[str, pd.DataFrame] = {}
    ou_signals: dict[str, pd.DataFrame] = {}
    funding_events_map: dict[str, pd.Series] = {}
    ex_fr_map: dict[str, pd.Series] = {}
    ou_pairs: list[dict] = []

    for sym in SYMBOLS:
        h = histories[sym].set_index("time").copy()
        if not h.index.is_unique or not h.index.is_monotonic_increasing:
            raise ValueError(f"[{sym}] Non-unique or unsorted timestamps in raw history panel")
        if len(h) > 1 and not (h.index.to_series().diff().iloc[1:] == HOUR).all():
            raise ValueError(f"[{sym}] Non-contiguous hourly grid in raw history panel")
        raw_has_f = h["has_funding"].fillna(False).astype(bool)
        if h.loc[raw_has_f, "fr"].isna().any():
            raise ValueError(f"[{sym}] NaN funding rate on settled funding event bar")
        # Preserve raw spot/perp closes BEFORE contemporaneous valuation repair (P1: He rho & terminal close validity)
        s_close_raw = h["S_close"].astype(float).copy()
        f_close_raw = h["F_close"].astype(float).copy()
        raw_prev_close_valid = (s_close_raw.shift(1).notna() & f_close_raw.shift(1).notna()).reindex(
            clock, fill_value=False
        ).astype(bool)
        raw_close_valid = (s_close_raw.notna() & f_close_raw.notna()).reindex(clock, fill_value=False).astype(bool)
        mark_missing_map[sym] = (h["M_open"].isna() | h["M_high"].isna() | h["M_close"].isna()).reindex(clock, fill_value=False).astype(bool)
        # P0-3: Separate valuation repair from tradability so missing raw S_open/F_open bars never execute at M_open
        raw_tradable = (h["S_open"].notna() & h["F_open"].notna()).reindex(clock, fill_value=False).astype(bool)
        raw_tradable_map[sym] = raw_tradable

        # Contemporaneous cross-feed price repair for valuation only (zero stale ffill across live trading days)
        h["M_open"] = h["M_open"].fillna(h["F_open"])
        h["M_high"] = h["M_high"].fillna(h["F_high"])
        h["M_low"] = h["M_low"].fillna(h["F_low"])
        h["M_close"] = h["M_close"].fillna(h["F_close"])
        h["F_open"] = h["F_open"].fillna(h["M_open"])
        h["F_high"] = h["F_high"].fillna(h["M_high"])
        h["F_low"] = h["F_low"].fillna(h["M_low"])
        h["F_close"] = h["F_close"].fillna(h["M_close"])
        h["S_open"] = h["S_open"].fillna(h["M_open"])
        h["S_close"] = h["S_close"].fillna(h["M_close"])
        for col in ["dtb3", "F_qvol"]:
            h[col] = h[col].ffill()

        # Verify zero residual NaNs in live price columns over [start, end]
        price_cols = ["S_open", "S_close", "F_open", "F_high", "F_low", "F_close", "M_open", "M_high", "M_low", "M_close"]
        if h.loc[start:end, price_cols].isna().any().any():
            raise ValueError(f"[{sym}] Residual NaN in price columns after contemporaneous repair")

        # Strictly causal 180-day (4320h) realized hourly mark log-return vol (Krestenko et al. §VI-VII), lagged 1 bar
        log_ret = np.log(h["M_close"] / h["M_close"].shift(1))
        sig_180d = (log_ret.rolling(4320, min_periods=4320).std(ddof=1) * np.sqrt(HOURS_PER_YEAR)).shift(1).loc[clock]
        # Strictly causal daily sampling at 00:00 UTC (never pulls later-in-day obs backwards if 00:00Z is NaN)
        sig_daily = sig_180d.where(sig_180d.index.hour == 0).ffill()

        a_1d = _solve_alpha_grid(sig_daily, h_const_24, eps=0.001, stress=1.5, theta_f=0.005)
        a_fw = _solve_alpha_grid(sig_daily, h_fedwire, eps=0.001, stress=1.5, theta_f=0.005)
        a_fw_next = _solve_alpha_grid(sig_daily, h_fedwire_next_open, eps=0.001, stress=1.5, theta_f=0.005)
        a_l_raw = _solve_alpha_grid(sig_daily, h_const_3, eps=1e-4, stress=1.5, theta_f=0.005)

        # Enforce Krestenko risk-budget feasibility on entry: never open when even 1x (alpha=0.50) breaches eps=0.001
        feasible_schedules["kr_1d"][sym] = (a_1d <= 0.50).astype(bool)
        feasible_schedules["kr_fedwire"][sym] = (a_fw <= 0.50).astype(bool)
        feasible_schedules["kr_fedwire_next_open"][sym] = (a_fw_next <= 0.50).astype(bool)

        lev_1d = ((1.0 - a_1d) / a_1d).clip(lower=1.0, upper=4.0)
        lev_fw = ((1.0 - a_fw) / a_fw).clip(lower=1.0, upper=4.0)
        lev_fw_next = ((1.0 - a_fw_next) / a_fw_next).clip(lower=1.0, upper=4.0)
        lev_v4 = (
            pd.Series(compute_vol_only_leverage_schedule(h.reset_index(), k_sigma=5.0, l_max=4.0), index=h.index)
            .shift(1)
            .loc[clock]
            .fillna(1.0)
        )
        # Ensure strict ordering alpha_liq < alpha_L < alpha_target (at least 1.5%p below target)
        a_target_fw = 1.0 / (1.0 + lev_fw)
        alpha_l = np.minimum(a_l_raw, np.maximum(0.005 / 1.005 + 0.01, a_target_fw - 0.015))
        alpha_l_map[sym] = pd.Series(alpha_l, index=clock, dtype=float)

        lev_schedules["fixed4"][sym] = pd.Series(4.0, index=clock, dtype=float)
        lev_schedules["volcap4"][sym] = lev_v4
        lev_schedules["kr_1d"][sym] = lev_1d
        lev_schedules["kr_fedwire"][sym] = lev_fw
        lev_schedules["kr_fedwire_next_open"][sym] = lev_fw_next

        w = h.loc[start:end]
        # Repair missing 2021-2023 funding_mark using contemporaneous M_open -> F_open so zero real funding events are dropped
        has_f = w["has_funding"].fillna(False)
        funding_px = w["funding_mark"].fillna(w["M_open"]).fillna(w["F_open"])
        if funding_px.loc[has_f].isna().any():
            raise ValueError(f"[{sym}] Residual NaN in funding settlement price on funded bars")
        fund_cash = (funding_px.loc[has_f] * w.loc[has_f, "fr"]).reindex(clock, fill_value=0.0)
        event_args = {} if raw_events is None else {"events": raw_events[sym]}
        funding_events_map[sym] = _load_funding_events_for_clock(
            sym, clock, funding_px, w.loc[has_f, "fr"], **event_args
        )

        # Strictly causal 7-day rolling annualized funding vs H.15 16:15 ET published DTB3 (discount-basis proxy)
        # Zero-crossing sign rule (zero free thresholds): enter when 7d excess funding > 0, exit when <= 0.
        fr_full = h["fr"].where(raw_has_f, 0.0)
        if fr_full.isna().any():
            raise ValueError(f"[{sym}] Residual NaN in hourly funding series before 168h warmup")
        ann_fr_7d_full = (fr_full.rolling(168, min_periods=168).sum() * (HOURS_PER_YEAR / 168.0)).shift(1)
        ann_fr_7d = ann_fr_7d_full.loc[clock]
        if ann_fr_7d.isna().any():
            raise ValueError(f"[{sym}] Incomplete 168h continuous funding warmup inside evaluation window")
        rf_7d = dtb3_strict
        ex_fr = ann_fr_7d - rf_7d
        if ex_fr.isna().any():
            raise ValueError(f"[{sym}] NaN in excess funding signal")
        ex_fr_map[sym] = ex_fr
        is_15 = pd.Series(clock.hour == 15, index=clock, dtype=bool)
        enter_raw = (is_15 & ex_fr.gt(0.0)).astype(bool)
        exit_raw = (is_15 & ex_fr.le(0.0)).astype(bool)

        # Collect strictly non-overlapping 7-day (168h) completed funding blocks at weekly 15:00 UTC for OU MLE
        daily_15_full = h.index[(h.index.hour == 15) & (h.index <= end)]
        weekly_15 = daily_15_full[::7]
        prev_wk_x: float | None = None
        prev_wk_ts: pd.Timestamp | None = None
        for ts_wk in weekly_15:
            val_7d = float(ann_fr_7d_full.loc[ts_wk]) if ts_wk in ann_fr_7d_full.index else float("nan")
            if not np.isfinite(val_7d) or ts_wk not in dtb3_full.index:
                prev_wk_x = None
                prev_wk_ts = None
                continue
            x_wk = val_7d - float(dtb3_full.loc[ts_wk])
            if prev_wk_x is not None and prev_wk_ts is not None and (ts_wk - prev_wk_ts) == pd.Timedelta(days=7):
                ou_pairs.append({
                    "sym": sym, "avail_ts": ts_wk - pd.Timedelta(milliseconds=1),
                    "x0": prev_wk_x, "x1": x_wk, "dt": 7.0 / 365.0,
                })
            prev_wk_x = x_wk
            prev_wk_ts = ts_wk

        # Literature-grounded robustness signal: He et al. (2026) daily 15:00 UTC long-spot/short-perp variant
        # Strictly causal: prior-bar RAW S_close/F_close (NaN if missing) + H.15 16:15 ET DTB3; c_rt = 2*(spot_fee + perp_fee).
        s_prev_raw = s_close_raw.shift(1).reindex(clock)
        f_prev_raw = f_close_raw.shift(1).reindex(clock)
        rho_causal = compute_rho(s_prev_raw, f_prev_raw, dtb3_strict).where(raw_prev_close_valid, np.nan)
        he_thresh = KAPPA_ANN * 2.0 * (spot_fee + perp_fee)
        he_signals[sym] = _he_daily_signal(rho_causal, he_thresh)

        hi, lo = h.F_high.astype(float), h.F_low.astype(float)
        v1h_full = pd.Series(0.005, index=h.index, dtype=float)
        ok = (hi > 0) & (lo > 0) & (hi >= lo)
        v1h_full.loc[ok] = np.log(hi.loc[ok] / lo.loc[ok]) / np.sqrt(4.0 * np.log(2.0))
        qvol_full = h.F_qvol.astype(float).replace(0.0, np.nan).ffill().fillna(1e7).clip(lower=1e5)
        bar_stats[sym] = pd.DataFrame(
            {
                "qvol": qvol_full.loc[clock],
                "qvol_prev": qvol_full.shift(1).loc[clock].fillna(1e7),
                "vol_1h": v1h_full.loc[clock].fillna(0.005),
                "vol_1h_prev": v1h_full.shift(1).loc[clock].fillna(0.005),
            },
            index=clock,
        )

        base_panels[sym] = pd.DataFrame(
            {
                "decision_ts": clock - pd.Timedelta(milliseconds=1),
                "fill_ts": clock,
                "decision_spot": h.S_close.shift(1).loc[clock],
                "decision_perp": h.F_close.shift(1).loc[clock],
                "decision_mark": h.M_close.shift(1).loc[clock],
                "spot": w.S_open,
                "perp": w.F_open,
                "mark": w.M_close,
                "mark_open": w.M_open,
                "mark_high": w.M_high,
                "spot_value": w.S_close,
                "perp_value": w.F_close,
                "funding_cash_per_short_unit": fund_cash,
                "dividend_per_unit": 0.0,
                "enter_raw": enter_raw,
                "exit_raw": exit_raw,
                "enter": enter_raw,
                "exit": exit_raw,
                "trade": raw_tradable,
                "terminal_close_valid": raw_close_valid,
                "rebalance": True,
                "fill_at_close": False,
                "leverage": lev_fw,
                "spot_fee": spot_fee,
                "perp_fee": perp_fee,
                "mmr": 0.005,
                "rf_h": dtb3_strict / HOURS_PER_YEAR,
            },
            index=clock,
        )

    # Strictly causal expanding-window pooled 7-day OU Cost-Amortization Band (zero free thresholds):
    # Q_ref = $10M / 5 = $2M common across all policies; c_oneway = 2.43bp + 1bp + 1.05 * vol_1h_prev * sqrt($2M / qvol_prev).
    pairs_df = pd.DataFrame(ou_pairs)
    if pairs_df.empty:
        raise RuntimeError("No completed non-overlapping 7-day funding blocks available for OU MLE")
    is_15_clk = clock.hour == 15
    decision_15 = clock[is_15_clk]
    # Evaluate strictly causally at clock[0] and every 15:00 UTC bar (zero .bfill() anywhere)
    eval_ts = pd.DatetimeIndex([clock[0]]).union(decision_15)
    ou_cache: dict[int, tuple[float, float, float]] = {}
    ou_estimates = np.empty((len(eval_ts), 3))
    for idx_d, dt_ts in enumerate(eval_ts):
        decision_ts = dt_ts - pd.Timedelta(milliseconds=1)
        sub_p = pairs_df.loc[pairs_df["avail_ts"] <= decision_ts]
        n_p = len(sub_p)
        if n_p < 30:
            raise RuntimeError(f"Insufficient pre-sample non-overlapping 7d OU pairs ({n_p} < 30) at {dt_ts}")
        if n_p not in ou_cache:
            ou_cache[n_p] = fit_pooled_ou_5session(sub_p, zero_mean=False)
        ou_estimates[idx_d] = ou_cache[n_p]
    ou_fits = pd.DataFrame(ou_estimates, index=eval_ts, columns=["kappa", "sigma", "mu"])
    kappa_hourly = ou_fits.kappa.reindex(clock).ffill()
    q_ref_usd = 10e6 / float(len(SYMBOLS))
    is_15_s = pd.Series(is_15_clk, index=clock, dtype=bool)
    for sym in SYMBOLS:
        bs_s = bar_stats[sym]
        c_oneway = (
            float(spot_fee + perp_fee)
            + 0.0001
            + 1.5 * 0.7 * bs_s["vol_1h_prev"] * np.sqrt(q_ref_usd / np.maximum(bs_s["qvol_prev"], 1.0))
        )
        band = kappa_hourly * c_oneway
        if band.loc[is_15_clk].isna().any() or (band.loc[is_15_clk] <= 0.0).any():
            raise ValueError(f"[{sym}] Non-positive or NaN OU Cost-Amortization band")
        ex_s = ex_fr_map[sym]
        ou_signals[sym] = pd.DataFrame(
            {
                "kappa": kappa_hourly,
                "c_oneway": c_oneway,
                "band": band,
                "enter_raw": (is_15_s & ex_s.gt(band)).astype(bool),
                "exit_raw": (is_15_s & ex_s.le(-band)).astype(bool),
            },
            index=clock,
        )

    # Strictly causal H.15 16:15 ET published DTB3 (discount-basis proxy) - 20bp BUIDL management fee proxy
    token_h = pd.Series(np.expm1(np.log1p((dtb3_strict - 0.0020).clip(lower=0.0)) / HOURS_PER_YEAR), index=clock)
    return {
        "clock": clock,
        "wire": wire_s,
        "h_fedwire": h_fedwire,
        "h_fedwire_next_open": h_fedwire_next_open,
        "token_h": token_h,
        "no_yield": pd.Series(0.0, index=clock),
        "base_panels": base_panels,
        "lev_schedules": lev_schedules,
        "feasible_schedules": feasible_schedules,
        "alpha_l_map": alpha_l_map,
        "bar_stats": bar_stats,
        "mark_missing_map": mark_missing_map,
        "raw_tradable_map": raw_tradable_map,
        "he_signals": he_signals,
        "ou_signals": ou_signals,
        "ou_fits": ou_fits,
        "ou_pairs": pairs_df,
        "excess_funding": ex_fr_map,
        "funding_events_map": funding_events_map,
    }


def _evaluate_crypto_impact_10m(
    ords: pd.DataFrame,
    nav_s: pd.Series,
    bar_stats: dict[str, pd.DataFrame],
    aum_usd: float = 10e6,
    y_coeff: float = 0.7,
) -> dict[str, float]:
    """Post-run initial-$10M square-root TCA with conservative 5-minute impact penalty on emergency deleverages.

    Uses initial-capital scaling (`q_usd = qty * px * aum_usd`, since ledger `nav(0) = 1.0`),
    pre-bar NAV (`nav_s.shift(1)` filled with `1.0` at bar 0) for fractional NAV cost,
    aggregates simultaneous same-bar order costs additively before compounding across bars,
    and maps terminal/liquidation close timestamps to the exact in-window bar.
    """
    if len(ords) == 0:
        mdd0 = float((nav_s / nav_s.cummax() - 1.0).min() * 100.0) if len(nav_s) else 0.0
        return {
            "net_mult_factor": 1.0,
            "nav_net10": nav_s.copy(),
            "mdd_net10_pct": mdd0,
            "total_cost_pp": 0.0,
            "emerg_cost_pp": 0.0,
            "p90_pov_pct": 0.0,
            "n_emerg": 0,
        }
    nav_prev = nav_s.shift(1).fillna(1.0)
    total_cost = 0.0
    emerg_cost = 0.0
    bar_costs: dict[pd.Timestamp, float] = {}
    povs: list[float] = []
    n_emerg = 0
    for r in ords.itertuples(index=False):
        if r.kind in ("rejected", "liquidation"):
            continue
        if not np.isfinite(r.qty) or r.qty <= 0:
            continue
        px = float(r.perp_price) if np.isfinite(r.perp_price) else float(r.spot_price)
        if not np.isfinite(px) or px <= 0:
            continue
        ts_raw = pd.Timestamp(r.fill_ts)
        # Terminal close-outs and end-of-bar unwinds stamp `end = bar + 1h`; map to exact in-window bar.
        ts = (ts_raw - pd.Timedelta(nanoseconds=1)).floor("h") if ts_raw > nav_s.index[-1] else ts_raw.floor("h")
        bs = bar_stats[r.symbol]
        if ts not in nav_s.index or ts not in bs.index:
            raise KeyError(f"Order timestamp {r.fill_ts} ({r.kind}, {r.symbol}) mapped to {ts} outside window")
        # Initial-$10M compounded AUM: ledger starts at nav=1.0 -> actual notional USD = qty * px * aum_usd
        notional_ledger = abs(float(r.qty) * px)
        q_usd = notional_ledger * aum_usd
        # Fractional cost relative to pre-bar NAV (strictly before bar close)
        q_nav = notional_ledger / max(float(nav_prev.loc[ts]), 1e-9)
        # Strictly causal prior-bar liquidity & volatility for bar-open orders (zero contemporaneous bar look-ahead)
        qvol = float(bs.at[ts, "qvol_prev"])
        v1h = float(bs.at[ts, "vol_1h_prev"])
        povs.append(q_usd / qvol * 100.0)
        if r.kind == "emergency_deleverage":
            n_emerg += 1
            q_eff = qvol / 12.0
            imp = 0.0002 + y_coeff * v1h * np.sqrt(q_usd / max(q_eff, 1.0)) * 1.5
            c = q_nav * imp
            emerg_cost += c
            total_cost += c
            bar_costs[ts] = bar_costs.get(ts, 0.0) + c
        elif r.kind == "unwind":
            q_eff = qvol / 12.0
            imp = 0.0001 + y_coeff * v1h * np.sqrt(q_usd / max(q_eff, 1.0)) * 0.5
            c = q_nav * imp
            total_cost += c
            bar_costs[ts] = bar_costs.get(ts, 0.0) + c
        else:
            # Standard 1h execution: 0.5bp half-spread + sqrt impact on perp + 0.5x on spot
            imp = 0.0001 + y_coeff * v1h * np.sqrt(q_usd / qvol) * 1.5
            c = q_nav * imp
            total_cost += c
            bar_costs[ts] = bar_costs.get(ts, 0.0) + c
    mult = 1.0
    cost_s = pd.Series(0.0, index=nav_s.index, dtype=float)
    for ts_k in sorted(bar_costs):
        c_bar = bar_costs[ts_k]
        cost_s.loc[ts_k] = c_bar
        mult *= max(0.0, 1.0 - c_bar)
    nav_net10 = nav_s * (1.0 - cost_s).clip(lower=0.0).cumprod()
    mdd_net10_pct = float((nav_net10 / nav_net10.cummax() - 1.0).min() * 100.0)
    return {
        "net_mult_factor": mult,
        "nav_net10": nav_net10,
        "mdd_net10_pct": mdd_net10_pct,
        "total_cost_pp": total_cost * 100.0,
        "emerg_cost_pp": emerg_cost * 100.0,
        "p90_pov_pct": float(np.percentile(povs, 90)) if povs else 0.0,
        "n_emerg": n_emerg,
    }


def _paired_block_bootstrap(
    nav_a: pd.Series,
    nav_b: pd.Series,
    ords_a: pd.DataFrame,
    ords_b: pd.DataFrame,
    block_days: int = 5,
    n_boot: int = 5000,
    seed: int = 42,
    cagr_decimals: int = 2,
) -> dict[str, float]:
    """Paired calendar blocks of post-impact daily log returns and UTC liquidation days."""
    d_a = nav_a.resample("1D").last().dropna()
    d_b = nav_b.resample("1D").last().dropna()
    if not d_a.index.equals(d_b.index) or d_a.empty or not (d_a.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all():
        raise ValueError("Paired paths require matching, consecutive daily NAV observations")
    idx = d_a.index
    lr_a = np.log(d_a.loc[idx] / d_a.loc[idx].shift(1).fillna(1.0)).to_numpy(dtype=float)
    lr_b = np.log(d_b.loc[idx] / d_b.loc[idx].shift(1).fillna(1.0)).to_numpy(dtype=float)
    n_days = len(idx)
    day_index = pd.DatetimeIndex(idx)

    def liq_day_indicator(ords: pd.DataFrame) -> np.ndarray:
        ind = np.zeros(n_days, dtype=float)
        liqs = ords[ords["kind"] == "liquidation"]
        if len(liqs) > 0:
            # Intrabar liquidations stamp HH:59:59.999Z and open liquidations stamp HH:00:00Z,
            # so floor('D') always aligns exactly with the UTC day where NAV loss is booked.
            ldays = pd.to_datetime(liqs["fill_ts"], utc=True).dt.floor("D").unique()
            ind[day_index.isin(ldays)] = 1.0
        return ind

    la = liq_day_indicator(ords_a)
    lb = liq_day_indicator(ords_b)
    obs_cagr_diff = float((np.expm1(lr_a.mean() * 365.0) - np.expm1(lr_b.mean() * 365.0)) * 100.0)
    obs_liq_diff = float(la.sum() - lb.sum())

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block_days))
    max_start = max(1, n_days - block_days + 1)
    cagr_diffs = np.empty(n_boot, dtype=float)
    liq_diffs = np.empty(n_boot, dtype=float)
    offsets = np.arange(block_days)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        sample_idx = (starts[:, None] + offsets[None, :]).ravel()[:n_days]
        c_a = np.expm1(lr_a[sample_idx].mean() * 365.0) * 100.0
        c_b = np.expm1(lr_b[sample_idx].mean() * 365.0) * 100.0
        cagr_diffs[b] = c_a - c_b
        liq_diffs[b] = la[sample_idx].sum() - lb[sample_idx].sum()
    return {
        "obs_cagr_diff_pp": round(obs_cagr_diff, cagr_decimals),
        "cagr_ci_lo_pp": round(float(np.percentile(cagr_diffs, 2.5)), cagr_decimals),
        "cagr_ci_hi_pp": round(float(np.percentile(cagr_diffs, 97.5)), cagr_decimals),
        "obs_liq_days_diff": round(obs_liq_diff, 1),
        "liq_days_ci_lo": round(float(np.percentile(liq_diffs, 2.5)), 1),
        "liq_days_ci_hi": round(float(np.percentile(liq_diffs, 97.5)), 1),
    }


def _liquidation_episodes(ords: pd.DataFrame) -> tuple[int, int]:
    """Return `(total_liqs, distinct_crash_days)` grouping multi-coin crashes on the same UTC date."""
    liqs = ords[ords["kind"] == "liquidation"]
    if len(liqs) == 0:
        return 0, 0
    days = pd.to_datetime(liqs["fill_ts"], utc=True).dt.floor("D").nunique()
    return int(len(liqs)), int(days)


def run_crypto_dynamic_collateral(
    directory: Path = OUT,
    write_outputs: bool = True,
    ctx: dict | None = None,
) -> dict[str, pd.DataFrame]:
    """Run chronological Pre-BUIDL Design (2021-04~2024-03) vs Post-BUIDL OOS (2024-04~2026-10) study.

    Uses `max(DTB3 - 20bp, 0)` tokenized-treasury proxy across all windows, zero-tuning Krestenko et al. (2026)
    published risk budgets, pre-sample 5% crypto liquidity buffer (with full {0, 2, 5, 7.5, 10}% grid),
    mechanism decomposition (`TopUpOnly`, `+1h` lag, `0bp` vs `25bp` custody), and 5-day paired block bootstrap.
    """
    ctx = prepare_crypto_context() if ctx is None else ctx
    wire = ctx["wire"]
    token_h = ctx["token_h"]
    no_yield = ctx["no_yield"]
    base_panels = ctx["base_panels"]
    lev_schedules = ctx["lev_schedules"]
    feasible_schedules = ctx["feasible_schedules"]
    alpha_l_map = ctx["alpha_l_map"]
    bar_stats = ctx["bar_stats"]
    mark_missing_map = ctx["mark_missing_map"]
    cust_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))

    def build_panels(
        lev_key: str,
        use_alpha_l: bool,
        s_ts: pd.Timestamp,
        e_ts: pd.Timestamp,
        fixed_lev_val: float | None = None,
    ) -> tuple[dict[str, pd.DataFrame], int]:
        out = {}
        gated_entries = 0
        for sym in SYMBOLS:
            p = base_panels[sym].loc[s_ts:e_ts].copy()
            if lev_key in ("equal_fixed", "prior_fixed"):
                assert fixed_lev_val is not None
                p["leverage"] = float(fixed_lev_val)
            else:
                p["leverage"] = lev_schedules[lev_key][sym].loc[s_ts:e_ts]
            if lev_key in feasible_schedules:
                feas = feasible_schedules[lev_key][sym].loc[s_ts:e_ts]
                gated_entries += int((p["enter_raw"] & ~feas).sum())
                p["enter"] = p["enter_raw"] & feas
                # Also causally exit existing positions if even 1x unlevered breaches Krestenko eps=0.001
                p["exit"] = p["exit_raw"] | (~feas)
            else:
                p["enter"] = p["enter_raw"]
                p["exit"] = p["exit_raw"]
            if use_alpha_l:
                al = alpha_l_map[sym].loc[s_ts:e_ts]
                at = 1.0 / (1.0 + p["leverage"])
                p["alpha_lower"] = np.minimum(al, np.maximum(0.005 / 1.005 + 0.01, at - 0.015))
            out[sym] = p
        return out, gated_entries

    def eval_run(
        w_name: str,
        buf: float,
        label: str,
        pmap: dict[str, pd.DataFrame],
        n_gated: int,
        sub_t: pd.Series,
        sub_0: pd.Series,
        sub_w: pd.Series,
        *,
        custody_h: float = cust_25bp_h,
        lag_bars: int = 0,
        emerg_on: bool = True,
    ) -> tuple[dict, pd.Series, pd.DataFrame]:
        nyrs = len(sub_t) / HOURS_PER_YEAR
        pass_cagr = float(((1.0 + sub_t).prod() ** (1.0 / nyrs) - 1.0) * 100.0)
        bk0, ords0 = simulate_common_capital(
            pmap, set(), sub_0, sub_w, buffer=buf, cap=0.25,
            rebalance_deadband=0.20, crypto_fill_lag_bars=lag_bars,
            emergency_deleverage_on=emerg_on,
        )
        np.testing.assert_allclose(bk0[ACCT_COLS].sum(axis=1), bk0.nav, rtol=0.0, atol=1e-9)
        bk_o, ords_o = simulate_common_capital(
            pmap, set(), sub_t, sub_w, buffer=buf, cap=0.25,
            margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
            custody_fee_hourly=custody_h, rebalance_deadband=0.20,
            crypto_fill_lag_bars=lag_bars, emergency_deleverage_on=emerg_on,
        )
        np.testing.assert_allclose(bk_o[ACCT_COLS].sum(axis=1), bk_o.nav, rtol=0.0, atol=1e-9)

        idle_i = bk0.idle_accrual_base * sub_t
        marg_i = bk0.margin_accrual_base * sub_t
        usdt_c = float((bk0.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        idle_c = float(((bk0.nav + idle_i.cumsum()).iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        both_c = float(((bk0.nav + (idle_i + marg_i).cumsum()).iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        oes_c = float((bk_o.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)

        imp_o = _evaluate_crypto_impact_10m(ords_o, bk_o.nav, bar_stats, 10e6, 0.7)
        imp_0 = _evaluate_crypto_impact_10m(ords0, bk0.nav, bar_stats, 10e6, 0.7)
        oes_net10_c = float((imp_o["nav_net10"].iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        usdt_net10_c = float((imp_0["nav_net10"].iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        c10_o_yr = oes_c - oes_net10_c
        n_liqs, n_days = _liquidation_episodes(ords_o)
        liqs_df = ords_o[ords_o["kind"] == "liquidation"]
        liqs_on_rep = 0
        for lr in liqs_df.itertuples(index=False):
            ts_raw = pd.Timestamp(lr.fill_ts)
            lts_hi = ts_raw.floor("h")
            lts_lo = (ts_raw - pd.Timedelta(nanoseconds=1)).floor("h")
            hit = False
            for cand in (lts_hi, lts_lo):
                if cand in mark_missing_map[lr.symbol].index and bool(mark_missing_map[lr.symbol].loc[cand]):
                    hit = True
            if hit:
                liqs_on_rep += 1
        mdd_pre = float((bk_o.nav / bk_o.nav.cummax() - 1.0).min() * 100.0)
        avg_lev = float(np.mean([pmap[s]["leverage"].mean() for s in SYMBOLS]))
        avg_short_nav = float((bk_o["crypto_short"] / bk_o["nav"]).mean() * 100.0)
        act_o = bk_o["crypto_short"] > 1e-12
        real_lev = (
            float((bk_o.loc[act_o, "crypto_short"] / np.maximum(bk_o.loc[act_o, "margin"], 1e-12)).mean())
            if act_o.any()
            else 0.0
        )
        avg_dep = float(((bk0.spot_value + bk0.margin) / bk0.nav).mean() * 100.0)
        m_shr = float(marg_i.sum() / max(idle_i.sum() + marg_i.sum(), 1e-12) * 100.0)
        cash_drag_bp = float(((bk_o["cash"] / bk_o["nav"]) * sub_t).sum() / nyrs * 10000.0)
        row = {
            "window": w_name,
            "buffer_pct": round(buf * 100.0, 1),
            "years": round(nyrs, 2),
            "policy": label,
            "avg_target_lev": round(avg_lev, 2),
            "realized_active_lev": round(real_lev, 2),
            "avg_short_nav_pct": round(avg_short_nav, 1),
            "gated_entries": n_gated,
            "passive_cagr_pct": round(pass_cagr, 2),
            "usdt_pre_cagr_pct": round(usdt_c, 2),
            "usdt_net10_cagr_pct": round(usdt_net10_c, 2),
            "idle_only_pre_cagr_pct": round(idle_c, 2),
            "both_pre_cagr_pct": round(both_c, 2),
            "oes_pre_cagr_pct": round(oes_c, 2),
            "impact10_cagr_pp": round(c10_o_yr, 2),
            "emerg_impact_cagr_pp": round(imp_o["emerg_cost_pp"] / nyrs, 3),
            "oes_net10_cagr_pct": round(oes_net10_c, 2),
            "vs_passive_net10_pp": round(oes_net10_c - pass_cagr, 2),
            "vs_usdt_net10_pp": round(oes_net10_c - usdt_net10_c, 2),
            "mdd_pre_pct": round(mdd_pre, 2),
            "mdd_net10_pct": round(imp_o["mdd_net10_pct"], 2),
            "liqs": n_liqs,
            "liqs_on_repaired_mark": liqs_on_rep,
            "crash_days": n_days,
            "n_emerg_trades": imp_o["n_emerg"],
            "shortfall_hours": int((bk_o["margin_shortfall"] > 1e-12).sum()),
            "end_underfunded_hours": int((bk_o["end_underfunded_target_margin"] > 1e-12).sum()),
            "cash_drag_bp": round(cash_drag_bp, 1),
            "avg_deployed_pct": round(avg_dep, 1),
            "margin_yield_share_pct": round(m_shr, 1),
            "p90_pov_pct": round(imp_o["p90_pov_pct"], 2),
        }
        return row, imp_o["nav_net10"], ords_o

    # Pre-sample (2021-04 ~ 2024-03) causal fixed-leverage reference for `PriorWin_Fixed` in Post-BUIDL OOS
    pre_s, pre_e = START, pd.Timestamp("2024-03-31 23:00Z")
    pm_pre_ref, _ = build_panels("kr_fedwire", True, pre_s, pre_e)
    bk_pre_ref, _ = simulate_common_capital(
        pm_pre_ref, set(), token_h.loc[pre_s:pre_e], wire.loc[pre_s:pre_e],
        buffer=0.05, cap=0.25, margin_haircut=0.02, margin_yield_on=True,
        margin_yield_equities=True, custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
    )
    act_pre = bk_pre_ref["crypto_short"] > 1e-12
    prior_win_lev = float(
        np.clip(
            (bk_pre_ref.loc[act_pre, "crypto_short"] / np.maximum(bk_pre_ref.loc[act_pre, "margin"], 1e-12)).mean(),
            1.0,
            4.0,
        )
    )

    specs = [
        ("Fixed_4x", "fixed4", False),
        ("PriorWin_Fixed_Causal", "prior_fixed", False),
        ("Equal_Fixed_InWindow", "equal_fixed", False),
        ("VolCap_4x", "volcap4", False),
        ("Krestenko_1d", "kr_1d", False),
        ("Krestenko_1d_AlphaL", "kr_1d", True),
        ("Krestenko_Fedwire", "kr_fedwire", False),
        ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True),
    ]

    windows = [
        ("Main_PostBUIDL_2.6yr_24Apr_26Oct", pd.Timestamp("2024-04-01 00:00Z"), END, [0.05, 0.02]),
        ("Era2_BUIDL_RetroOES_24Apr_25Nov", pd.Timestamp("2024-04-01 00:00Z"), pd.Timestamp("2025-11-13 23:00Z"), [0.05]),
        ("Era3_BinanceOES_Live_25Nov_26Oct", pd.Timestamp("2025-11-14 00:00Z"), END, [0.05]),
        ("Stress_PreBUIDL_3.0yr_21Apr_24Mar", START, pd.Timestamp("2024-03-31 23:00Z"), [0.05, 0.02]),
    ]

    rows: list[dict] = []
    boot_cache: dict[tuple[str, float, str], tuple[pd.Series, pd.DataFrame]] = {}
    for w_name, s_ts, e_ts, bufs in windows:
        sub_t = token_h.loc[s_ts:e_ts]
        sub_0 = no_yield.loc[s_ts:e_ts]
        sub_w = wire.loc[s_ts:e_ts]
        for buf in bufs:
            # In-window ex-post equal realized active leverage reference (matched to Krestenko_1d_AlphaL)
            ref_pmap, _ = build_panels("kr_1d", True, s_ts, e_ts)
            bk_ref, _ = simulate_common_capital(
                ref_pmap, set(), sub_t, sub_w, buffer=buf, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=cust_25bp_h, rebalance_deadband=0.20,
            )
            act_m = bk_ref["crypto_short"] > 1e-12
            eq_lev_win = (
                float(np.clip((bk_ref.loc[act_m, "crypto_short"] / np.maximum(bk_ref.loc[act_m, "margin"], 1e-12)).mean(), 1.0, 4.0))
                if act_m.any()
                else float(np.mean([ref_pmap[s]["leverage"].mean() for s in SYMBOLS]))
            )
            for label, lkey, use_al in specs:
                if lkey == "prior_fixed" and w_name.startswith("Stress_PreBUIDL"):
                    continue  # PriorWin_Fixed is strictly causal out-of-sample for Post-BUIDL windows only
                fval = prior_win_lev if lkey == "prior_fixed" else (eq_lev_win if lkey == "equal_fixed" else None)
                pmap, n_gated = build_panels(lkey, use_al, s_ts, e_ts, fixed_lev_val=fval)
                row, nav_net10, ords_o = eval_run(w_name, buf, label, pmap, n_gated, sub_t, sub_0, sub_w)
                rows.append(row)
                if buf == 0.05 and w_name in ("Main_PostBUIDL_2.6yr_24Apr_26Oct", "Stress_PreBUIDL_3.0yr_21Apr_24Mar"):
                    boot_cache[(w_name, buf, label)] = (nav_net10, ords_o)
    summary_df = pd.DataFrame(rows)

    # Full coarse buffer sweep {0, 2, 5, 7.5, 10}% on Pre-Sample Design & Post-BUIDL OOS
    buf_rows: list[dict] = []
    for w_name, s_ts, e_ts in [
        ("Stress_PreBUIDL_3.0yr_21Apr_24Mar", START, pd.Timestamp("2024-03-31 23:00Z")),
        ("Main_PostBUIDL_2.6yr_24Apr_26Oct", pd.Timestamp("2024-04-01 00:00Z"), END),
    ]:
        sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        for label, lkey, use_al in [
            ("Fixed_4x", "fixed4", False),
            ("Krestenko_1d_AlphaL", "kr_1d", True),
            ("Krestenko_Fedwire_AlphaL", "kr_fedwire", True),
        ]:
            pmap, n_gated = build_panels(lkey, use_al, s_ts, e_ts)
            for b in [0.0, 0.02, 0.05, 0.075, 0.10]:
                row, _, _ = eval_run(w_name, b, label, pmap, n_gated, sub_t, sub_0, sub_w)
                buf_rows.append(row)
    buffer_df = pd.DataFrame(buf_rows)

    # Mechanism & robustness decomposition at 5% buffer: NoAlphaL vs TopUpOnly vs AlphaL_Lag0h vs Lag1h vs Custody 0bp
    mech_rows: list[dict] = []
    for w_name, s_ts, e_ts in [
        ("Main_PostBUIDL_2.6yr_24Apr_26Oct", pd.Timestamp("2024-04-01 00:00Z"), END),
        ("Stress_PreBUIDL_3.0yr_21Apr_24Mar", START, pd.Timestamp("2024-03-31 23:00Z")),
    ]:
        sub_t, sub_0, sub_w = token_h.loc[s_ts:e_ts], no_yield.loc[s_ts:e_ts], wire.loc[s_ts:e_ts]
        for base_lbl, lkey in [("Krestenko_Fedwire", "kr_fedwire"), ("Krestenko_1d", "kr_1d")]:
            for variant, use_al, em_on, lag_b, cust_h in [
                ("NoAlphaL", False, True, 0, cust_25bp_h),
                ("TopUpOnly_NoDelev", True, False, 0, cust_25bp_h),
                ("AlphaL_Lag0h_Cust25bp", True, True, 0, cust_25bp_h),
                ("AlphaL_Lag1h_Cust25bp", True, True, 1, cust_25bp_h),
                ("AlphaL_Lag0h_Cust0bp", True, True, 0, 0.0),
            ]:
                pmap, n_gated = build_panels(lkey, use_al, s_ts, e_ts)
                row, _, _ = eval_run(
                    w_name, 0.05, f"{base_lbl}_{variant}", pmap, n_gated, sub_t, sub_0, sub_w,
                    custody_h=cust_h, lag_bars=lag_b, emerg_on=em_on,
                )
                mech_rows.append(row)
    mechanism_df = pd.DataFrame(mech_rows)

    # 5-day paired calendar-block bootstrap (5,000 reps) at 5% buffer
    boot_rows: list[dict] = []
    for w_name in ("Main_PostBUIDL_2.6yr_24Apr_26Oct", "Stress_PreBUIDL_3.0yr_21Apr_24Mar"):
        pairs = [
            ("Krestenko_Fedwire_AlphaL", "Fixed_4x"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_Fedwire"),
            ("Krestenko_1d_AlphaL", "Fixed_4x"),
            ("Krestenko_1d_AlphaL", "Krestenko_1d"),
            ("Krestenko_Fedwire_AlphaL", "Krestenko_1d_AlphaL"),
        ]
        if w_name == "Main_PostBUIDL_2.6yr_24Apr_26Oct":
            pairs.append(("Krestenko_Fedwire_AlphaL", "PriorWin_Fixed_Causal"))
            pairs.append(("Krestenko_1d_AlphaL", "PriorWin_Fixed_Causal"))
        for pol_a, pol_b in pairs:
            na, oa = boot_cache[(w_name, 0.05, pol_a)]
            nb, ob = boot_cache[(w_name, 0.05, pol_b)]
            res_b = _paired_block_bootstrap(na, nb, oa, ob, block_days=5, n_boot=5000, seed=42)
            boot_rows.append({"window": w_name, "buffer_pct": 5.0, "policy_a": pol_a, "policy_b": pol_b, **res_b})
    bootstrap_df = pd.DataFrame(boot_rows)

    if write_outputs:
        directory.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(directory / "crypto_dynamic_collateral_summary.csv", index=False)
        buffer_df.to_csv(directory / "crypto_dynamic_collateral_buffer.csv", index=False)
        mechanism_df.to_csv(directory / "crypto_dynamic_collateral_mechanism.csv", index=False)
        bootstrap_df.to_csv(directory / "crypto_dynamic_collateral_bootstrap.csv", index=False)
    return {
        "summary": summary_df,
        "buffer": buffer_df,
        "mechanism": mechanism_df,
        "bootstrap": bootstrap_df,
    }


if __name__ == "__main__":
    res = run_crypto_dynamic_collateral()
    cols = [
        "window", "buffer_pct", "policy", "realized_active_lev", "passive_cagr_pct",
        "usdt_net10_cagr_pct", "oes_net10_cagr_pct", "vs_passive_net10_pp", "vs_usdt_net10_pp",
        "mdd_net10_pct", "liqs", "crash_days", "n_emerg_trades", "cash_drag_bp",
    ]
    print("=== Crypto Dynamic Collateral Control (DTB3-20bp Proxy, Zero-Tuning Krestenko) ===")
    print(res["summary"][cols].to_string(index=False))
    print("\n=== Buffer Sweep {0, 2, 5, 7.5, 10}% ===")
    print(res["buffer"][cols].to_string(index=False))
    print("\n=== Mechanism & Robustness Decomposition (5% Buffer) ===")
    print(res["mechanism"][cols].to_string(index=False))
    print("\n=== 5-Day Paired Calendar-Block Bootstrap (5% Buffer, 5000 reps) ===")
    print(res["bootstrap"].to_string(index=False))
