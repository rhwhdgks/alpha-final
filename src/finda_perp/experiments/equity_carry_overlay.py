"""Carry policies on ten equity/ETF pairs, optionally including the leveraged ETF SOXL."""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_tradfi import (
    TRADFI_RAW_DIR, build_nyse_trading_dates_2026, us_market_close_utc,
)
from finda_perp.collateral.cash_policy import horizon_risk_rates
from finda_perp.experiments.carry_robustness_and_empirical import load_empirical_rwa_hourly
from finda_perp.strategies.carry_overlay import carry_crowding_scales
from finda_perp.strategies.equity_carry_sim import (
    ALL_EQUITY_SYMBOLS, EquityCarryConfig, load_equity_carry_panel, simulate_equity_carry,
)

START = pd.Timestamp("2026-05-16 00:00:00", tz="UTC")
END = pd.Timestamp("2026-10-30 19:00:00", tz="UTC")
POLICIES = ("fixed4", "volonly", "crowding", "fixed_matched", "vol_matched")


def invested_equity_symbols(include_soxl: bool = False) -> tuple[str, ...]:
    """Return the investment universe; crowding is always measured on the archived panel."""
    return tuple(symbol for symbol in ALL_EQUITY_SYMBOLS if include_soxl or symbol != "SOXL")


def weekend_cash_rates(times: pd.Series, close_bars: pd.Series) -> np.ndarray:
    """Reserve 10% at the last scheduled NYSE auction before each weekend."""
    dates = pd.DatetimeIndex(times).tz_convert("America/New_York").tz_localize(None).normalize()
    sessions = build_nyse_trading_dates_2026(
        dates.min().date().isoformat(), (dates.max() + pd.Timedelta(days=8)).date().isoformat(),
    )
    weeks = sessions.to_period("W-SUN")
    last = sessions[:-1][weeks[:-1] != weeks[1:]]
    return np.where(dates.isin(last) & np.asarray(close_bars, dtype=bool), 0.10, 0.0)


@lru_cache(maxsize=1)
def equity_session_crowding(end: pd.Timestamp = END) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use each US session's completed final premium bar and latest available 5m OI.

    Inputs include the pre-window warm-up and all members of the archived active
    snapshot; today's auction cannot use today's score. Missing current-session
    features remain missing rather than carrying forward a stale trigger.
    """
    meta = json.loads((TRADFI_RAW_DIR / "universe_meta.json").read_text())
    dates = build_nyse_trading_dates_2026("2026-01-28", end.date().isoformat())
    closes = pd.DatetimeIndex([us_market_close_utc(d) for d in dates])
    premiums, quantities = {}, {}
    for rec in meta["symbols"]:
        symbol = rec["symbol"]
        h = pd.read_csv(TRADFI_RAW_DIR / "hourly" / f"{symbol}_hourly.csv.gz",
                        usecols=["open_time_ms", "prem_close"])
        h.index = pd.to_datetime(h.open_time_ms, unit="ms", utc=True) + pd.Timedelta(hours=1)
        oi = pd.read_csv(TRADFI_RAW_DIR / "oi_close" / f"{symbol}_oi_close.csv")
        oi.index = pd.to_datetime(oi.decision_ts_utc, utc=True)
        observed = pd.to_datetime(oi.oi_available_at_utc, utc=True)
        lag = oi.index - observed
        onboard = pd.Timestamp(rec["onboard_date_utc"], tz="UTC")
        valid = lag.between(pd.Timedelta(0), pd.Timedelta(minutes=60))
        quantities[symbol] = oi.sum_open_interest.where(valid).reindex(closes).where(closes >= onboard)
        premiums[symbol] = pd.to_numeric(h.prem_close, errors="coerce").astype(float).reindex(closes).where(closes >= onboard)
    _, scale, valid = carry_crowding_scales(pd.DataFrame(premiums), pd.DataFrame(quantities))
    return scale, valid


def run_equity(
    collateral: str = "BUIDL", buffer: float = 0.02, pretrade_sizing_reserve: float = 0.0,
    start: pd.Timestamp = START, end: pd.Timestamp = END, include_soxl: bool = False,
    cash_rule: str | None = None, only_volonly: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Start at NAV=1; a named cash rule replaces the fixed NAV buffer."""
    if collateral not in ("BUIDL", "USDT", "USYC") or not 0 <= buffer < 1:
        raise ValueError("Expected BUIDL, USYC or USDT and a buffer in [0, 1)")
    if cash_rule not in (None, "horizon95", "weekend10", "fixed2_settled"):
        raise ValueError("Expected cash_rule horizon95, weekend10, fixed2_settled or None")
    nav_buffer = buffer if cash_rule is None else 0.0
    if cash_rule == "fixed2_settled":
        nav_buffer = 0.02
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if start.tzinfo is None or end.tzinfo is None or end < start:
        raise ValueError("Expected UTC-aware chronological window bounds")
    start, end = start.tz_convert("UTC"), end.tz_convert("UTC")
    if not only_volonly:
        scale_daily, valid_daily = equity_session_crowding(end)
    routes = {"BUIDL": "BUIDL_eth", "USYC": "USYC_bsc"}
    def annual_yield(t):
        if collateral == "USDT":
            return np.zeros(len(t))
        return load_empirical_rwa_hourly(routes[collateral], t)

    frames, audits = [], []
    invested = invested_equity_symbols(include_soxl)
    for symbol in invested:
        df = load_equity_carry_panel(symbol, rwa_hourly_fn=annual_yield)
        in_window = df.time.between(start, end)
        if not df.loc[in_window, "time"].reset_index(drop=True).equals(
                pd.Series(pd.date_range(start, end, freq="h")).astype("datetime64[ns, UTC]")):
            raise ValueError(f"Incomplete hourly evaluation grid for {symbol}")
        if not np.isfinite(df.loc[in_window, "rwa_ann"]).all():
            raise ValueError(f"Missing in-window collateral yield for {symbol}")
        # Values are indexed by feature availability. Use the actual closing
        # bar OPEN (15:00 ET); its feature timestamp is one hour later.
        sigcol = symbol + "USDT"
        hours = pd.DatetimeIndex(df.time)
        if not only_volonly:
            crowd = scale_daily[sigcol].reindex(hours, method="ffill").fillna(1.0).to_numpy()
            available = valid_daily[sigcol].astype("boolean").reindex(hours, method="ffill").fillna(False).to_numpy(dtype=bool)
        closes = (df.is_us_close & in_window).to_numpy()
        rates = None
        if cash_rule == "horizon95":
            rates = horizon_risk_rates(hours, df.M_close)
        elif cash_rule == "weekend10":
            rates = weekend_cash_rates(df.time, df.is_us_close)
        runs = {}
        for policy in (("volonly",) if only_volonly else POLICIES):
            scale = None
            if policy == "crowding":
                scale = crowd
            elif policy in ("fixed_matched", "vol_matched"):
                base = runs["fixed4" if policy == "fixed_matched" else "volonly"]
                # Per-symbol historical gross one-leg utilization in the two
                # realized, funded ledgers, ending strictly before current bar.
                num = runs["crowding"].short_to_nav.cumsum().shift(1)
                den = base.short_to_nav.cumsum().shift(1)
                hist = num.div(den.where(den > 0)).fillna(1.0).clip(1e-8, 1.0)
                scale = np.ones(len(df))
                scale[in_window] = hist.to_numpy()
            cfg = EquityCarryConfig(leverage=4.0, use_vol_cap=policy in ("volonly", "vol_matched"),
                                    exchange_buffer_target=nav_buffer, pretrade_sizing_reserve=pretrade_sizing_reserve)
            summary, curve = simulate_equity_carry(df, cfg, start_ts=start, end_ts=end, exposure_scale=scale,
                                                 reserve_per_notional=rates,
                                                 protect_nav_buffer_on_sale=cash_rule == "fixed2_settled")
            curve["mark_close"] = df.loc[in_window, "M_close"].to_numpy()
            curve["short_qty"] = curve["perp_qty"]
            curve["idle_bal"] = curve["idle_tt"]
            curve["market"] = "equity"
            curve["symbol"] = symbol
            curve["policy"] = policy
            runs[policy] = curve
            frames.append(curve)
            valid_fills = curve.fill_effective_leverage.dropna()
            audits.append({
                "symbol": symbol, "policy": policy,
                "close_sessions": int(closes.sum()),
                "valid_feature_sessions": None if only_volonly else int((closes & available).sum()),
                "triggered_sessions": None if only_volonly else int((closes & available & (crowd < 1.0)).sum()),
                "cash_rate_missing_sessions": int((closes & ~np.isfinite(rates)).sum()) if rates is not None else 0,
                "mean_cash_target_to_nav": float((curve.cash_target / curve.nav).mean()),
                "mean_unfilled_cash_target_to_nav": float(((curve.cash_target - curve.ex_cash).clip(lower=0) / curve.nav).mean()),
                "plans": int(curve.planned_qty.notna().sum()),
                "rejections": int(curve.order_rejected.sum()),
                "max_fill_leverage": float(valid_fills.max()) if len(valid_fills) else None,
                "mean_short_to_nav": float(curve.short_to_nav.mean()),
                "mean_exchange_cash_to_nav": float((curve.ex_cash / curve.nav).mean()),
                "liquidations": summary["Liquidations"],
            })
    return pd.concat(frames, ignore_index=True), {
        "collateral": collateral,
        "buffer": nav_buffer,
        "cash_rule": cash_rule,
        "pretrade_sizing_reserve": pretrade_sizing_reserve,
        "invested_symbols": list(invested),
        "crowding_measurement_symbols": [] if only_volonly else list(scale_daily.columns),
        "runs": audits,
    }
