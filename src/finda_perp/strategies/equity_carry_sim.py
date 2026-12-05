"""Fragmented-Venue US Equity/ETF Spot-Perp Carry Simulator (2026 Binance TradFi).

Models the institutional market structure of pairing a TradFi US equity/ETF spot account
(regular US session execution at 16:00 ET close, SEC T+1 spot settlement, dividend receivable
with optional withholding tax) with a 24/7 Binance TradFi equity perpetual short (exact
event-by-event `fundingRate * markPrice` cash flows, explicit `rateType == "Regular"` carry
signal, 1.0% equity MMR, isolated margin forfeiture, and off-hours/weekend EWMA mark risk).

Key structural invariants (zero look-ahead, strict cash conservation):
  - Exact intra-hour chronology on `15:00–16:00 ET` close bars:
      (1) Bar-open (`15:00 ET`) settlement maturities, open-gap mark check, funding settlement,
          and off-hours top-up check.
      (2) Intrabar (`15:00–16:00 ET`) `M_high` liquidation check on EXISTING positions BEFORE
          `16:00 ET` close execution (existing shorts never dodge intrabar liquidation via close
          rebalance/exit, and new `16:00 ET` entries are never tested against pre-entry highs).
      (3) Bar-close (`16:00 ET`) observation of `S_close_obs`, ex-date dividend receivable booking,
          eligible post-liquidation spot unwind, and dollar-targeted close Entry/Exit/Rebalance.
  - Explicit `T+1` spot settlement & dividend receivable ledger:
      - `idle_tt`: external tokenized treasury earning strictly D+1 lagged empirical RWA APY
        (frozen while Fedwire is closed).
      - `exchange_cash`: settled on-exchange USDC earning 0%, available 24/7 for weekend perp top-ups.
      - `unsettled_spot_cash`: US spot sale proceeds earning 0% until maturing at next US business
        day (`T+1`), strictly unavailable for `idle_tt` yield or Binance transfers on Day `T`.
      - `div_receivable`: ex-date net dividend accrual earning 0% until pay date (`T+15d`),
        strictly unavailable as spendable margin cash until paid.
  - Pandas 2.3 & 3.0 timestamp unit safety (`datetime64[ns, UTC]` normalized on every merge/asof).
"""
from __future__ import annotations

import datetime
import pathlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from finda_perp.collateral.buffer import max_safe_leverage_short
from finda_perp.evaluation import excess_sharpe
from finda_perp.strategies.arb_replication import HOURS_PER_YEAR
from finda_perp.strategies.carry_sim import (
    build_dynamic_buffer_schedule,
    build_fedwire_hourly_mask,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
EQUITY_CARRY_DIR = REPO_ROOT / "data" / "raw" / "legacy_ps" / "binance_single_stock_carry"

ETF_SYMBOLS = ("SPY", "QQQ", "EWY", "SOXL")
SINGLE_STOCK_SYMBOLS = ("NVDA", "TSLA", "MU", "GOOGL", "INTC", "COIN", "MSTR")
ALL_EQUITY_SYMBOLS = ETF_SYMBOLS + SINGLE_STOCK_SYMBOLS

# Known US NYSE 13:00 ET early-close dates in 2026 (only used if 15:00 ET bar is genuinely absent)
NYSE_EARLY_CLOSE_DATES_2026 = {"2026-11-27", "2026-12-24"}


@dataclass(frozen=True)
class EquityCarryConfig:
    leverage: float = 3.0
    use_vol_cap: bool = False
    vol_k_sigma: float = 5.0
    vol_l_max: float = 4.0
    vol_window_hours: int = 480
    vol_min_periods: int = 72
    mmr: float = 0.010               # Conservative equity perp MMR (1.0%)
    spot_fee: float = 0.0002         # 2bp institutional equity execution
    perp_fee: float = 0.00018        # 1.8bp Binance TradFi maker/VIP
    taker_spot_liq: float = 0.0005   # 5bp emergency spot unwind cost
    liq_slip: float = 0.0010         # 10bp liquidation slippage
    enter_ann_fr: float = 0.03       # Enter when trailing 7d ann regular funding > 3%/yr
    exit_ann_fr: float = 0.0         # Exit when trailing 7d ann regular funding <= 0%/yr
    always_on: bool = False          # If True, stay deployed across all US sessions
    funding_lookback_hours: int = 168
    dividend_withholding: float = 0.0  # 0.0 gross baseline; 0.30 non-US withholding sensitivity
    exchange_buffer_target: float = 0.0
    dyn_weekend_buffer: Optional[float] = None  # If set (e.g. 0.05), reserve weekend/holiday buffer ahead of closure
    fedwire_delay: bool = True
    t_plus_1_settlement: bool = True   # SEC T+1 equity settlement (spot sales settle next US business day)
    div_pay_delay_days: int = 15       # Dividend receivable matures to cash 15 calendar days after ex-date
    cooldown_hours: float = 24.0
    spot_unwind_mode: str = "next_us_close"  # "next_us_close" (strict) or "barrier_synced" (sensitivity)


def load_equity_carry_panel(
    symbol: str,
    rwa_hourly_fn=None,
    dtb3_csv: Optional[pathlib.Path] = None,
) -> pd.DataFrame:
    """Assemble strictly aligned UTC hourly panel (`datetime64[ns, UTC]`) for one US equity/ETF + perp."""
    sp_path = EQUITY_CARRY_DIR / f"{symbol}_spot_yahoo.csv"
    tr_path = EQUITY_CARRY_DIR / f"{symbol}USDT_trade1h_full.csv"
    mk_path = EQUITY_CARRY_DIR / f"{symbol}USDT_mark1h_full.csv"
    fr_path = EQUITY_CARRY_DIR / f"{symbol}USDT_funding_full.csv"
    for p in (sp_path, tr_path, mk_path, fr_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing cached equity carry file: {p}")

    tr = pd.read_csv(tr_path)
    mk = pd.read_csv(mk_path)
    fr = pd.read_csv(fr_path)
    sp = pd.read_csv(sp_path)

    tr["time"] = pd.to_datetime(tr["open_time"], unit="ms", utc=True).dt.floor("h").astype("datetime64[ns, UTC]")
    mk["time"] = pd.to_datetime(mk["open_time"], unit="ms", utc=True).dt.floor("h").astype("datetime64[ns, UTC]")
    tr = tr.sort_values("time").drop_duplicates("time", keep="last")
    mk = mk.sort_values("time").drop_duplicates("time", keep="last")

    full_t = pd.date_range(tr["time"].iloc[0], tr["time"].iloc[-1], freq="1h", tz="UTC").astype("datetime64[ns, UTC]")
    df = pd.DataFrame({"time": full_t})
    df = df.merge(
        tr[["time", "open", "high", "low", "close"]].rename(
            columns={"open": "F_open", "high": "F_high", "low": "F_low", "close": "F_close"}
        ),
        on="time",
        how="left",
    )
    df = df.merge(
        mk[["time", "open", "high", "low", "close"]].rename(
            columns={"open": "M_open", "high": "M_high", "low": "M_low", "close": "M_close"}
        ),
        on="time",
        how="left",
    )

    # Exact event-by-event funding aggregation:
    #   - `fr`: sum of fundingRate in the hour
    #   - `fr_usd_per_unit`: exact sum of `fundingRate * markPrice` (handles dual-mark ex-date hours like NVDA)
    #   - `fr_regular`: explicit `rateType == "Regular"` sum (falls back to chronological first if column absent)
    fr = fr.sort_values("fundingTime").copy()
    fr["time"] = pd.to_datetime(fr["fundingTime"], unit="ms", utc=True).dt.floor("h").astype("datetime64[ns, UTC]")
    fr["fundingRate"] = pd.to_numeric(fr["fundingRate"], errors="coerce").fillna(0.0)
    fr["markPrice"] = pd.to_numeric(fr["markPrice"], errors="coerce")
    fr["fr_usd_unit"] = fr["fundingRate"] * fr["markPrice"]
    if "rateType" in fr.columns:
        fr["fr_reg_val"] = np.where(fr["rateType"].astype(str) == "Regular", fr["fundingRate"], 0.0)
        fr_agg = (
            fr.groupby("time", as_index=False)
            .agg(
                fr=("fundingRate", "sum"),
                fr_regular=("fr_reg_val", "sum"),
                fr_usd_per_unit=("fr_usd_unit", "sum"),
                funding_mark=("markPrice", "last"),
                n_fund_events=("fundingRate", "size"),
            )
        )
    else:
        fr_agg = (
            fr.groupby("time", as_index=False)
            .agg(
                fr=("fundingRate", "sum"),
                fr_regular=("fundingRate", "first"),
                fr_usd_per_unit=("fr_usd_unit", "sum"),
                funding_mark=("markPrice", "last"),
                n_fund_events=("fundingRate", "size"),
            )
        )
    fr_agg["time"] = fr_agg["time"].astype("datetime64[ns, UTC]")
    df = df.merge(fr_agg, on="time", how="left")
    df["fr"] = df["fr"].fillna(0.0)
    df["fr_regular"] = df["fr_regular"].fillna(0.0)
    df["fr_usd_per_unit"] = df["fr_usd_per_unit"].fillna(0.0)
    df["has_funding"] = df["n_fund_events"].fillna(0).astype(int) > 0

    # Strict US regular-session close mapping:
    # Normal trading day -> 15:00 ET bar (closes 16:00 ET).
    # Known NYSE early close -> 12:00 ET bar (closes 13:00 ET).
    # Never attach an unobserved day's close onto a partial trailing day!
    et = df["time"].dt.tz_convert("America/New_York")
    df["et_date"] = et.dt.strftime("%Y-%m-%d")
    df["et_hour"] = et.dt.hour
    sp_clean = sp[["date", "close", "dividend"]].copy()
    sp_clean["date"] = pd.to_datetime(sp_clean["date"]).dt.strftime("%Y-%m-%d")
    sp_clean = sp_clean.drop_duplicates("date", keep="last")

    us_close_rows: Dict[str, int] = {}
    for d_str, grp in df.groupby("et_date"):
        target_h = 12 if d_str in NYSE_EARLY_CLOSE_DATES_2026 else 15
        bar_c = grp[grp["et_hour"] == target_h]
        if len(bar_c) > 0:
            us_close_rows[d_str] = int(bar_c.index[0])

    df["is_us_close"] = False
    df["S_close_obs"] = np.nan
    df["dividend"] = 0.0
    for _, r in sp_clean.iterrows():
        d_str = r["date"]
        if d_str in us_close_rows:
            idx = us_close_rows[d_str]
            df.loc[idx, "is_us_close"] = True
            df.loc[idx, "S_close_obs"] = float(r["close"])
            df.loc[idx, "dividend"] = float(r["dividend"]) if pd.notna(r["dividend"]) else 0.0

    # Forward-fill last observed US spot close strictly for off-hours MTM valuation (NO bfill!)
    df["S_mtm"] = df["S_close_obs"].ffill()

    # Causal DTB3 (D+1 UTC publication lag, explicit datetime64[ns, UTC] merge_asof)
    if dtb3_csv is None:
        dtb3_csv = REPO_ROOT / "data" / "raw" / "crypto_arb" / "fred_dtb3.csv"
    tb = pd.read_csv(dtb3_csv)
    tb["date"] = pd.to_datetime(tb["date"], utc=True).astype("datetime64[ns, UTC]")
    tb["available_at"] = (tb["date"] + datetime.timedelta(days=1)).astype("datetime64[ns, UTC]")
    tb = tb.sort_values("available_at").drop_duplicates("available_at", keep="last")
    df = df.sort_values("time").reset_index(drop=True)
    df["time"] = df["time"].astype("datetime64[ns, UTC]")
    df = pd.merge_asof(
        df,
        tb[["available_at", "dtb3"]].rename(columns={"available_at": "time"}),
        on="time",
        direction="backward",
    )
    if df["dtb3"].isna().any():
        raise RuntimeError(f"[{symbol}] NaN in causal DTB3 merge")

    if rwa_hourly_fn is not None:
        df["rwa_ann"] = rwa_hourly_fn(df["time"])
    else:
        df["rwa_ann"] = np.maximum(0.0, df["dtb3"] - 0.0015)

    # Strictly causal trailing 7d annualized regular funding rate (sum over previous 168h, shifted by 1h)
    df["ann_fr_7d_lag"] = (
        df["fr_regular"].rolling(168, min_periods=24).sum().shift(1) * (HOURS_PER_YEAR / 168.0)
    )
    df["mark_missing"] = df["M_high"].isna()
    return df.reset_index(drop=True)


def compute_equity_vol_cap_schedule(
    df: pd.DataFrame,
    k_sigma: float = 5.0,
    mmr: float = 0.010,
    vol_window_hours: int = 480,
    min_periods: int = 72,
    l_min: float = 1.0,
    l_max: float = 4.0,
) -> np.ndarray:
    """Strictly causal bar-close short leverage schedule for 24/7 equity perps."""
    f_close = pd.to_numeric(df["F_close"], errors="coerce")
    log_ret = np.log(f_close / f_close.shift(1))
    sigma_d = log_ret.rolling(vol_window_hours, min_periods=min_periods).std(ddof=1) * np.sqrt(24.0)
    sig_arr = sigma_d.to_numpy(dtype=float)
    n = len(df)
    sched = np.full(n, float(l_min), dtype=float)
    for s in range(n):
        sig = sig_arr[s]
        if np.isfinite(sig) and sig > 1e-8:
            l_raw = max_safe_leverage_short(float(k_sigma * sig), mmr)
            sched[s] = float(np.clip(l_raw, l_min, l_max))
    return sched


def simulate_equity_carry(
    df: pd.DataFrame,
    cfg: EquityCarryConfig,
    idle_yield_ann: Optional[np.ndarray] = None,
    initial_wealth: float = 1.0,
    start_ts: Optional[pd.Timestamp] = None,
    end_ts: Optional[pd.Timestamp] = None,
) -> Tuple[dict, pd.DataFrame]:
    """Run fragmented-venue US equity/ETF spot-perp carry simulation on UTC hourly panel.

    Computes causal trailing vol and funding signals on the FULL pre-window history before slicing
    to `[start_ts, end_ts]` so warm-up windows never suffer look-ahead or cold-start artifacts.
    """
    work = df.copy()
    work["time"] = pd.to_datetime(work["time"], utc=True).astype("datetime64[ns, UTC]")
    if not work["time"].is_monotonic_increasing or work["time"].duplicated().any():
        raise ValueError("Input panel timestamps must be strictly increasing and unique")

    if cfg.use_vol_cap:
        vol_sched_full = compute_equity_vol_cap_schedule(
            work,
            k_sigma=cfg.vol_k_sigma,
            mmr=cfg.mmr,
            vol_window_hours=cfg.vol_window_hours,
            min_periods=cfg.vol_min_periods,
            l_min=1.0,
            l_max=cfg.vol_l_max,
        )
    else:
        vol_sched_full = np.full(len(work), float(cfg.leverage), dtype=float)
    work["_vol_sched"] = vol_sched_full

    if "fr_regular" in work.columns:
        lb = int(cfg.funding_lookback_hours)
        work["_sig_fr"] = (
            work["fr_regular"].rolling(lb, min_periods=min(24, lb)).sum().shift(1) * (HOURS_PER_YEAR / float(lb))
        )
    else:
        work["_sig_fr"] = work["ann_fr_7d_lag"]

    if idle_yield_ann is not None:
        if len(idle_yield_ann) != len(work):
            raise ValueError("idle_yield_ann length must match df length")
        work["_idle_ann"] = np.asarray(idle_yield_ann, dtype=float)
    else:
        work["_idle_ann"] = work["rwa_ann"].to_numpy(dtype=float)

    if start_ts is not None:
        work = work[work["time"] >= pd.Timestamp(start_ts)]
    if end_ts is not None:
        work = work[work["time"] <= pd.Timestamp(end_ts)]
    work = work.reset_index(drop=True)
    n = len(work)
    if n < 24:
        raise ValueError("Need at least 24 hourly bars in equity carry window")

    times = work["time"]
    ts_ns = times.astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    hour_ns = 3600 * 1_000_000_000
    day_ns = 24 * hour_ns

    F_open = work["F_open"].to_numpy(dtype=float)
    F_close = work["F_close"].to_numpy(dtype=float)
    M_open = work["M_open"].to_numpy(dtype=float)
    M_high = work["M_high"].to_numpy(dtype=float)
    S_obs = work["S_close_obs"].to_numpy(dtype=float)
    S_mtm_col = work["S_mtm"].to_numpy(dtype=float)
    is_us_close = work["is_us_close"].to_numpy(dtype=bool)
    div_arr = work["dividend"].to_numpy(dtype=float)
    fr_arr = work["fr"].to_numpy(dtype=float)
    has_fr_usd = "fr_usd_per_unit" in work.columns
    fr_usd_arr = work["fr_usd_per_unit"].to_numpy(dtype=float) if has_fr_usd else np.zeros(n, dtype=float)
    has_fund = work["has_funding"].to_numpy(dtype=bool)
    f_mark = work["funding_mark"].to_numpy(dtype=float)
    sig_fr = work["_sig_fr"].to_numpy(dtype=float)
    lev_sched = work["_vol_sched"].to_numpy(dtype=float)
    dtb3 = work["dtb3"].to_numpy(dtype=float)
    r_idle_ann = np.maximum(0.0, np.nan_to_num(work["_idle_ann"].to_numpy(dtype=float), nan=0.0))

    # Precompute next US business day settlement timestamp (strictly calendar-deterministic T+1!)
    us_close_indices = np.where(is_us_close)[0]
    next_us_close_ns = np.full(n, ts_ns[-1] + day_ns, dtype=np.int64)
    for k_idx in range(len(us_close_indices)):
        i_cur = int(us_close_indices[k_idx])
        if k_idx + 1 < len(us_close_indices):
            i_nxt = int(us_close_indices[k_idx + 1])
            next_us_close_ns[i_cur] = int(ts_ns[i_nxt])
        else:
            next_us_close_ns[i_cur] = int(ts_ns[i_cur]) + day_ns

    fed_open = build_fedwire_hourly_mask(times) if cfg.fedwire_delay else np.ones(n, dtype=bool)
    if cfg.dyn_weekend_buffer is not None:
        buf_base = build_dynamic_buffer_schedule(
            times, base_buffer=0.0, weekend_buffer=float(cfg.dyn_weekend_buffer), min_closure_hours=12
        )
        # Calendar-deterministic step-up before both Fedwire >=12h closures AND multi-day NYSE closures (e.g., Jul 3)
        buf_sched = buf_base.copy()
        for k in range(1, 5):
            buf_sched[:-k] = np.maximum(buf_sched[:-k], buf_base[k:])
        for idx_c in us_close_indices:
            if next_us_close_ns[idx_c] - ts_ns[idx_c] > 26 * hour_ns:
                buf_sched[idx_c] = max(buf_sched[idx_c], float(cfg.dyn_weekend_buffer))
    else:
        buf_sched = np.full(n, float(cfg.exchange_buffer_target), dtype=float)

    # Ledger state:
    #   settled cash = idle_tt (RWA yield) + exchange_cash (0% yield, 24/7 available)
    #   in-transit = unsettled_spot_queue (T+1, 0% yield) + div_receivable_queue (T+15d, 0% yield)
    exchange_cash = float(buf_sched[0]) * float(initial_wealth)
    idle_tt = float(initial_wealth) - exchange_cash
    unsettled_spot_queue: List[Tuple[int, float]] = []
    div_receivable_queue: List[Tuple[int, float]] = []
    spot_qty = 0.0
    perp_qty = 0.0
    margin_principal = 0.0
    perp_cash = 0.0
    f_entry = 0.0
    active = False
    pending_spot_unwind = False
    unwind_earliest_ns = -1
    cooldown_until_ns = -1

    n_entries = 0
    n_exits = 0
    n_rebalances = 0
    n_liquidations = 0
    n_buffer_rescues = 0
    n_rebal_delays = 0
    in_rebal_delay = False
    tot_fees = 0.0
    tot_funding = 0.0
    tot_dividends = 0.0
    tot_idle_yield = 0.0
    tot_buffer_injected = 0.0

    nav_arr = np.empty(n, dtype=float)
    ret_arr = np.zeros(n, dtype=float)
    active_arr = np.zeros(n, dtype=bool)
    pending_unwind_arr = np.zeros(n, dtype=bool)
    liq_arr = np.zeros(n, dtype=bool)
    idle_tt_arr = np.zeros(n, dtype=float)
    ex_cash_arr = np.zeros(n, dtype=float)
    unsettled_arr = np.zeros(n, dtype=float)
    div_rec_arr = np.zeros(n, dtype=float)
    deployed_arr = np.zeros(n, dtype=float)
    weekend_buf_need_arr = np.zeros(n, dtype=float)  # Strictly Fedwire-closed weekend/holiday shortfall
    target_lev_arr = np.full(n, np.nan, dtype=float)

    prev_nav = float(initial_wealth)
    current_lev = float(cfg.leverage)
    # Strictly causal initial spot reference (prior observed close; never peeks ahead!)
    last_s = float(S_mtm_col[0]) if np.isfinite(S_mtm_col[0]) else float(F_open[0])
    last_f = float(F_open[0]) if np.isfinite(F_open[0]) else float(F_close[0])
    last_rebal_ns = -1

    def _deposit_spot_proceeds(amount: float, cur_idx: int) -> None:
        nonlocal exchange_cash
        if amount <= 0.0:
            return
        if cfg.t_plus_1_settlement:
            unsettled_spot_queue.append((int(next_us_close_ns[cur_idx]), amount))
        else:
            exchange_cash += amount

    def _liquidate_short(
        bar_idx: int,
        bar_ns: int,
        is_intrabar: bool,
        barrier_p: Optional[float] = None,
    ) -> None:
        nonlocal margin_principal, perp_cash, perp_qty, active, in_rebal_delay
        nonlocal n_liquidations, cooldown_until_ns, spot_qty, pending_spot_unwind, unwind_earliest_ns, tot_fees
        margin_principal = 0.0
        perp_cash = 0.0
        perp_qty = 0.0
        active = False
        in_rebal_delay = False
        n_liquidations += 1
        liq_arr[bar_idx] = True
        cooldown_until_ns = bar_ns + int((cfg.cooldown_hours + 1.0) * hour_ns)
        if cfg.spot_unwind_mode == "barrier_synced" and spot_qty > 0.0 and np.isfinite(last_s) and last_s > 0.0:
            if is_intrabar and barrier_p is not None and np.isfinite(F_open[bar_idx]) and F_open[bar_idx] > 0.0:
                s_est = last_s * (barrier_p / F_open[bar_idx])
            else:
                s_est = last_s  # Strictly prior observed US close (never future 16:00 close!)
            gross_s = spot_qty * s_est
            cost_s = gross_s * (cfg.taker_spot_liq + cfg.liq_slip)
            _deposit_spot_proceeds(gross_s - cost_s, bar_idx)
            tot_fees += cost_s
            spot_qty = 0.0
            pending_spot_unwind = False
            unwind_earliest_ns = -1
        else:
            pending_spot_unwind = True
            # If liquidated at 15:00 ET bar open (open-gap / funding), 50 min remain before NYSE 15:50 MOC cutoff ->
            # eligible to unwind at today's 16:00 ET close (`bar_ns`).
            # If liquidated intrabar during 15:00-16:00 ET, exact sub-hour timing may be after 15:50 MOC cutoff ->
            # strictly wait until next US regular close (`bar_ns + 2h`).
            unwind_earliest_ns = (bar_ns + 2 * hour_ns) if (is_intrabar and is_us_close[bar_idx]) else bar_ns

    for t in range(n):
        cur_ns = int(ts_ns[t])
        b_t = float(buf_sched[t])
        f_o, f_c = F_open[t], F_close[t]
        m_o, m_h = M_open[t], M_high[t]
        s_obs = S_obs[t]
        if np.isfinite(f_o) and f_o > 0.0:
            last_f = f_o

        # =====================================================================
        # PHASE A: BAR OPEN (`t_open`, e.g. 15:00 ET on US close bars)
        # =====================================================================

        # A0. Mature T+1 settled spot proceeds and paid dividends
        if unsettled_spot_queue:
            still_unsettled: List[Tuple[int, float]] = []
            for set_ns, amt in unsettled_spot_queue:
                if set_ns <= cur_ns:
                    exchange_cash += amt
                else:
                    still_unsettled.append((set_ns, amt))
            unsettled_spot_queue = still_unsettled

        if div_receivable_queue:
            still_div: List[Tuple[int, float]] = []
            for pay_ns, amt in div_receivable_queue:
                if pay_ns <= cur_ns:
                    exchange_cash += amt
                else:
                    still_div.append((pay_ns, amt))
            div_receivable_queue = still_div

        # A1. Open-gap mark liquidation check on EXISTING position (uses strictly prior `last_s`)
        if active and np.isfinite(m_o) and m_o > 0.0:
            eff_pre = margin_principal + perp_cash + perp_qty * (f_entry - m_o)
            if eff_pre <= cfg.mmr * perp_qty * m_o:
                _liquidate_short(t, cur_ns, is_intrabar=False)

        # A2. Funding settlement (occurs at bar open: 00:00 / 08:00 / 16:00 UTC) + post-funding liq check
        if active and has_fund[t]:
            if has_fr_usd and np.isfinite(fr_usd_arr[t]) and (abs(fr_usd_arr[t]) > 0.0 or fr_arr[t] == 0.0):
                f_cf = perp_qty * fr_usd_arr[t]
                p_ref = f_mark[t] if (np.isfinite(f_mark[t]) and f_mark[t] > 0.0) else (m_o if (np.isfinite(m_o) and m_o > 0.0) else last_f)
            else:
                p_ref = (
                    f_mark[t]
                    if (np.isfinite(f_mark[t]) and f_mark[t] > 0.0)
                    else (m_o if (np.isfinite(m_o) and m_o > 0.0) else last_f)
                )
                f_cf = perp_qty * p_ref * fr_arr[t]
            perp_cash += f_cf
            tot_funding += f_cf
            p_chk = m_o if (np.isfinite(m_o) and m_o > 0.0) else p_ref
            if margin_principal + perp_cash + perp_qty * (f_entry - p_chk) <= cfg.mmr * perp_qty * p_chk:
                _liquidate_short(t, cur_ns, is_intrabar=False)

        # A3. Off-hours / Weekend 24h Perp Margin Top-Up Check (fragmented venue: ONLY settled cash!)
        p_topup = m_o if (np.isfinite(m_o) and m_o > 0.0) else f_o
        if active and (not is_us_close[t]) and (cur_ns - last_rebal_ns >= int(24.0 * hour_ns)) and np.isfinite(p_topup) and p_topup > 0.0:
            lev_t = float(lev_sched[t - 1]) if t > 0 else float(cfg.leverage)
            eff_perp = margin_principal + perp_cash + perp_qty * (f_entry - p_topup)
            m_req = perp_qty * p_topup / lev_t
            shortfall = max(0.0, m_req - eff_perp)
            if shortfall > 1e-12:
                if fed_open[t]:
                    from_ex = min(exchange_cash, shortfall)
                    exchange_cash -= from_ex
                    rem = shortfall - from_ex
                    from_tt = min(idle_tt, rem)
                    idle_tt -= from_tt
                    rem -= from_tt
                    perp_cash += from_ex + from_tt
                    if rem <= 1e-12:
                        last_rebal_ns = cur_ns
                        in_rebal_delay = False
                    else:
                        if not in_rebal_delay:
                            n_rebal_delays += 1
                            in_rebal_delay = True
                else:
                    # Strictly Fedwire-closed weekend/holiday shortfall
                    weekend_buf_need_arr[t] = shortfall / max(prev_nav, 1e-12)
                    inject = min(exchange_cash, shortfall)
                    if inject > 1e-12:
                        exchange_cash -= inject
                        perp_cash += inject
                        n_buffer_rescues += 1
                        tot_buffer_injected += inject
                    if inject >= shortfall - 1e-12:
                        last_rebal_ns = cur_ns
                        in_rebal_delay = False
                    else:
                        if not in_rebal_delay:
                            n_rebal_delays += 1
                            in_rebal_delay = True

        # =====================================================================
        # PHASE B: INTRABAR `(t_open, t_close)` MARK-ONLY LIQUIDATION CHECK
        # Runs STRICTLY BEFORE 16:00 ET close execution on EXISTING positions!
        # =====================================================================
        if active and np.isfinite(m_h) and m_h > 0.0:
            eff_worst = margin_principal + perp_cash + perp_qty * (f_entry - m_h)
            if eff_worst <= cfg.mmr * perp_qty * m_h:
                barrier_p = (margin_principal + perp_cash + perp_qty * f_entry) / (perp_qty * (1.0 + cfg.mmr))
                _liquidate_short(t, cur_ns, is_intrabar=True, barrier_p=barrier_p)

        # =====================================================================
        # PHASE C: BAR CLOSE (`t_close`, 16:00 ET on regular US close bars)
        # =====================================================================
        if is_us_close[t] and np.isfinite(s_obs) and s_obs > 0.0:
            last_s = s_obs

            # C0. Book ex-date dividend receivable (only if holding spot entering ex-date!)
            if spot_qty > 0.0 and div_arr[t] > 0.0:
                net_div = spot_qty * div_arr[t] * (1.0 - cfg.dividend_withholding)
                if cfg.div_pay_delay_days > 0:
                    div_receivable_queue.append((cur_ns + int(cfg.div_pay_delay_days) * day_ns, net_div))
                else:
                    exchange_cash += net_div
                tot_dividends += net_div

            # C1. Execute eligible post-liquidation spot unwind on regular US close
            unwound_spot_this_bar = False
            if pending_spot_unwind and spot_qty > 0.0 and cur_ns >= unwind_earliest_ns:
                gross_s = spot_qty * s_obs
                cost_s = gross_s * (cfg.taker_spot_liq + cfg.liq_slip)
                _deposit_spot_proceeds(gross_s - cost_s, t)
                tot_fees += cost_s
                spot_qty = 0.0
                pending_spot_unwind = False
                unwind_earliest_ns = -1
                unwound_spot_this_bar = True

            # C2. Cash sweep of SETTLED cash when flat and Fedwire open
            if (not active) and (not pending_spot_unwind) and fed_open[t]:
                tot_settled = idle_tt + exchange_cash
                exchange_cash = b_t * tot_settled
                idle_tt = tot_settled - exchange_cash

            # C3. Regular 16:00 ET US Close Entry / Exit / Rebalance (dollar-targeted MOC/close)
            if t > 0 and (not pending_spot_unwind) and (not unwound_spot_this_bar) and np.isfinite(f_c) and f_c > 0.0:
                lev_t = float(lev_sched[t - 1])
                f_sig = sig_fr[t]  # strictly lagged up to t-1!
                want_in = True if cfg.always_on else (np.isfinite(f_sig) and f_sig > cfg.enter_ann_fr)
                want_out = False if cfg.always_on else (np.isfinite(f_sig) and f_sig <= cfg.exit_ann_fr)

                if active:
                    eff_perp = margin_principal + perp_cash + perp_qty * (f_entry - f_c)
                    if want_out:
                        fee_s = cfg.spot_fee * s_obs * spot_qty
                        fee_f = cfg.perp_fee * f_c * perp_qty
                        _deposit_spot_proceeds(spot_qty * s_obs - fee_s, t)
                        exchange_cash += max(0.0, eff_perp - fee_f)
                        if fed_open[t]:
                            tot_settled = idle_tt + exchange_cash
                            exchange_cash = b_t * tot_settled
                            idle_tt = tot_settled - exchange_cash
                        tot_fees += fee_s + fee_f
                        spot_qty = 0.0
                        perp_qty = 0.0
                        margin_principal = 0.0
                        perp_cash = 0.0
                        active = False
                        in_rebal_delay = False
                        n_exits += 1
                    elif eff_perp > 0.0 and fed_open[t]:
                        v_settled = idle_tt + exchange_cash + spot_qty * s_obs + eff_perp
                        w_deploy = (1.0 - b_t) * v_settled
                        a = s_obs + f_c / lev_t
                        b_fee = cfg.spot_fee * s_obs + cfg.perp_fee * f_c
                        q_old = perp_qty
                        if w_deploy >= a * q_old:
                            q_new = (w_deploy + b_fee * q_old) / (a + b_fee)
                        else:
                            q_new = max(0.0, (w_deploy - b_fee * q_old) / (a - b_fee)) if (a > b_fee) else 0.0
                        if v_settled > 0.0 and q_new > 0.0:
                            dq = abs(q_new - q_old)
                            fee_s_d = cfg.spot_fee * s_obs * dq
                            fee_f_d = cfg.perp_fee * f_c * dq
                            fee = fee_s_d + fee_f_d
                            m_target = q_new * f_c / lev_t
                            spot_delta_cash = (q_old - q_new) * s_obs - fee_s_d
                            perp_delta_cash = eff_perp - m_target - fee_f_d
                            target_buf_amt = b_t * max(0.0, v_settled - fee)

                            if cfg.t_plus_1_settlement and spot_delta_cash > 0.0:
                                # Strict T+1: spot sale proceeds CANNOT wire to Binance or idle_tt on Day T!
                                _deposit_spot_proceeds(spot_delta_cash, t)
                                settled_avail = idle_tt + exchange_cash
                                if perp_delta_cash < 0.0:
                                    need_p = -perp_delta_cash
                                    inject_p = min(settled_avail, need_p)
                                    margin_principal = max(0.0, eff_perp - fee_f_d + inject_p)
                                    settled_rem = max(0.0, settled_avail - inject_p)
                                else:
                                    margin_principal = m_target
                                    settled_rem = settled_avail + perp_delta_cash
                                exchange_cash = min(settled_rem, target_buf_amt)
                                idle_tt = max(0.0, settled_rem - exchange_cash)
                            else:
                                settled_rem = max(0.0, idle_tt + exchange_cash + spot_delta_cash + perp_delta_cash)
                                margin_principal = m_target
                                exchange_cash = min(settled_rem, target_buf_amt)
                                idle_tt = max(0.0, settled_rem - exchange_cash)

                            tot_fees += fee
                            spot_qty = q_new
                            perp_qty = q_new
                            f_entry = f_c
                            perp_cash = 0.0
                            current_lev = lev_t
                            last_rebal_ns = cur_ns + hour_ns  # Exact 16:00 ET close clock!
                            in_rebal_delay = False
                            n_rebalances += 1
                else:
                    tot_settled = idle_tt + exchange_cash
                    if want_in and cur_ns >= cooldown_until_ns and tot_settled > 1e-9 and fed_open[t]:
                        denom = s_obs + f_c / lev_t + cfg.spot_fee * s_obs + cfg.perp_fee * f_c
                        w_deploy = (1.0 - b_t) * tot_settled
                        q_new = w_deploy / denom
                        fee = (cfg.spot_fee * s_obs + cfg.perp_fee * f_c) * q_new
                        m_new = q_new * f_c / lev_t
                        tot_fees += fee
                        spot_qty = q_new
                        perp_qty = q_new
                        f_entry = f_c
                        margin_principal = m_new
                        perp_cash = 0.0
                        leftover = max(0.0, tot_settled - fee - q_new * s_obs - m_new)
                        target_buf_amt = b_t * max(0.0, tot_settled - fee)
                        exchange_cash = min(leftover, target_buf_amt)
                        idle_tt = max(0.0, leftover - exchange_cash)
                        current_lev = lev_t
                        active = True
                        last_rebal_ns = cur_ns + hour_ns  # Exact 16:00 ET close clock!
                        in_rebal_delay = False
                        n_entries += 1
        elif (not active) and (not pending_spot_unwind) and fed_open[t]:
            # Off-hours settled cash sweep when flat and Fedwire open
            tot_settled = idle_tt + exchange_cash
            exchange_cash = b_t * tot_settled
            idle_tt = tot_settled - exchange_cash

        # =====================================================================
        # PHASE D: HOURLY YIELD ACCRUAL & END-OF-BAR MTM NAV
        # =====================================================================
        r_i_h = r_idle_ann[t] / HOURS_PER_YEAR
        if idle_tt > 0.0 and r_i_h > 0.0:
            iy = idle_tt * r_i_h
            idle_tt += iy
            tot_idle_yield += iy

        if np.isfinite(f_c) and f_c > 0.0:
            last_f = f_c

        unsettled_sum = sum(a for _, a in unsettled_spot_queue)
        div_rec_sum = sum(a for _, a in div_receivable_queue)
        if active:
            eff_end = margin_principal + perp_cash + perp_qty * (f_entry - last_f)
            nav_t = idle_tt + exchange_cash + unsettled_sum + div_rec_sum + spot_qty * last_s + max(0.0, eff_end)
            deployed_arr[t] = spot_qty * last_s + max(0.0, eff_end)
        elif pending_spot_unwind and spot_qty > 0.0:
            nav_t = idle_tt + exchange_cash + unsettled_sum + div_rec_sum + spot_qty * last_s
            deployed_arr[t] = spot_qty * last_s
        else:
            nav_t = idle_tt + exchange_cash + unsettled_sum + div_rec_sum
            deployed_arr[t] = 0.0

        nav_t = max(nav_t, 0.0)
        nav_arr[t] = nav_t
        active_arr[t] = active
        pending_unwind_arr[t] = pending_spot_unwind
        idle_tt_arr[t] = idle_tt
        ex_cash_arr[t] = exchange_cash
        unsettled_arr[t] = unsettled_sum
        div_rec_arr[t] = div_rec_sum
        target_lev_arr[t] = current_lev if active else np.nan
        ret_arr[t] = (nav_t / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0
        prev_nav = nav_t

    # Deduct end-of-sample close-out fee strictly at final bar `n - 1` (never retroactively on earlier bars!)
    if active and spot_qty > 0.0:
        end_fee = (cfg.spot_fee * last_s + cfg.perp_fee * last_f) * spot_qty
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        if n >= 2 and nav_arr[-2] > 1e-12:
            ret_arr[-1] = nav_arr[-1] / nav_arr[-2] - 1.0
    elif pending_spot_unwind and spot_qty > 0.0:
        end_fee = spot_qty * last_s * (cfg.taker_spot_liq + cfg.liq_slip)
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        if n >= 2 and nav_arr[-2] > 1e-12:
            ret_arr[-1] = nav_arr[-1] / nav_arr[-2] - 1.0

    out_df = pd.DataFrame({
        "time": times,
        "nav": nav_arr,
        "ret": ret_arr,
        "rf_h": dtb3 / HOURS_PER_YEAR,
        "active": active_arr,
        "pending_unwind": pending_unwind_arr,
        "liquidated": liq_arr,
        "is_us_close": is_us_close,
        "idle_tt": idle_tt_arr,
        "ex_cash": ex_cash_arr,
        "unsettled_cash": unsettled_arr,
        "div_receivable": div_rec_arr,
        "deployed": deployed_arr,
        "weekend_buf_need": weekend_buf_need_arr,
        "target_lev": target_lev_arr,
    })

    # Exact multi-day compounded RF between consecutive US close timestamps
    out_df["rf_cum"] = (1.0 + out_df["rf_h"]).cumprod()
    us_rows = out_df.loc[out_df["is_us_close"], ["time", "nav", "rf_cum", "active"]].copy()
    us_rows["date"] = us_rows["time"].dt.floor("D")
    us_daily = us_rows.groupby("date", as_index=True).last()
    daily_nav_s = us_daily["nav"]
    daily_ret = daily_nav_s.pct_change().dropna()
    rf_on_us = (us_daily["rf_cum"] / us_daily["rf_cum"].shift(1) - 1.0).reindex(daily_ret.index).fillna(0.0)

    elapsed_days = max((ts_ns[-1] - ts_ns[0]) / float(day_ns), 1.0)
    years = elapsed_days / 365.0
    final_nav = float(nav_arr[-1])
    cagr = float(((final_nav / initial_wealth) ** (1.0 / years) - 1.0) * 100.0) if final_nav > 0.0 else -100.0

    nav_us_init = np.concatenate([[initial_wealth], daily_nav_s.to_numpy(dtype=float)])
    mdd_us = float(((nav_us_init / np.maximum.accumulate(nav_us_init)) - 1.0).min() * 100.0)
    sr_us = (
        excess_sharpe(daily_ret.to_numpy(dtype=float), rf_on_us.to_numpy(dtype=float), periods_per_year=252.0)
        if len(daily_ret) >= 15
        else float("nan")
    )

    summary = {
        "AnnRet_pct": round(cagr, 2),
        "ExcessSharpe_US": round(float(sr_us), 2) if np.isfinite(sr_us) else float("nan"),
        "MaxDD_US_pct": round(mdd_us, 2),
        "FinalNAV": round(final_nav, 4),
        "Active_US_pct": round(float(us_daily["active"].mean()) * 100.0, 2) if len(us_daily) else 0.0,
        "AvgDeployed_pct": round(float((deployed_arr / np.maximum(nav_arr, 1e-12)).mean()) * 100.0, 2),
        "AvgExCash_pct": round(float((ex_cash_arr / np.maximum(nav_arr, 1e-12)).mean()) * 100.0, 2),
        "AvgUnsettled_pct": round(float((unsettled_arr / np.maximum(nav_arr, 1e-12)).mean()) * 100.0, 2),
        "AvgActiveLev": round(float(np.nanmean(target_lev_arr)), 2) if active_arr.any() else float(cfg.leverage),
        "Entries": int(n_entries),
        "Exits": int(n_exits),
        "Rebalances": int(n_rebalances),
        "Liquidations": int(n_liquidations),
        "BufferRescues": int(n_buffer_rescues),
        "RebalDelayEp": int(n_rebal_delays),
        "PnL_IdleYield_pct": round(tot_idle_yield / initial_wealth * 100.0, 2),
        "PnL_Funding_pct": round(tot_funding / initial_wealth * 100.0, 2),
        "PnL_Dividends_pct": round(tot_dividends / initial_wealth * 100.0, 2),
        "PnL_Fees_pct": round(tot_fees / initial_wealth * 100.0, 2),
    }
    return summary, out_df
