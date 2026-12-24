"""Downloader and causal regular-hours panel builder for Binance TradFi Equity Perps (①②④).

Implements zero-lookahead contracts from `docs/data_contracts.md` & `configs/equity_factors.toml`:
  - Universe: ALL active Binance TradFi EQUITY perps onboarded <= `onboard_cutoff` (default 2026-05-31),
    eliminating look-ahead selection on end-of-sample volume.
  - Historical contract-quantity OI (`sum_open_interest`) from Binance Vision `daily/metrics` ZIPs,
    strictly sampled at `create_time <= decision_ts` (`16:00:00 America/New_York` DST-aware).
  - Never fills missing OI with 0.0 (preserves NaN).
  - Regular US hours bars (`10:00..16:00 ET` completed 1h bars, `bar_close <= decision_ts`) for
    ① premium and ② taker buy-sell orderflow imbalance.
  - Holding period runs strictly AFTER `decision_ts`: `fill_ts(D) = 16:00 ET open` to `fill_ts(D_next)`,
    recording exact funding cashflows and intraholding directional mark-price MAE (spanning overnights & weekends).
"""
from __future__ import annotations

import datetime as dt
import io
import json
import pathlib
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
TRADFI_RAW_DIR = REPO_ROOT / "data" / "raw" / "equity_crowding"

FAPI_BASE = "https://fapi.binance.com"
VISION_METRICS_BASE = "https://data.binance.vision/data/futures/um/daily/metrics"
ET = ZoneInfo("America/New_York")
UTC = dt.timezone.utc

# Known ETF symbols among early Binance TradFi EQUITY perps (tagged separately from single stocks)
KNOWN_ETF_SYMBOLS = {
    "EWYUSDT", "EWJUSDT", "QQQUSDT", "SPYUSDT", "SOXLUSDT", "SOXSUSDT", "KORUUSDT",
    "IWMUSDT", "DIAUSDT", "TLTUSDT", "GLDUSDT", "SLVUSDT", "ARKKUSDT", "SMHUSDT",
    "DRAMUSDT",
}

# Verified 2026 NYSE full-day holidays (distinct from Fedwire: Good Friday closed, Columbus/Veterans open)
NYSE_HOLIDAYS_2026 = {
    "2026-01-01",  # New Year's Day
    "2026-01-19",  # MLK Day
    "2026-02-16",  # Washington's Birthday
    "2026-04-03",  # Good Friday
    "2026-05-25",  # Memorial Day
    "2026-06-19",  # Juneteenth
    "2026-07-03",  # Independence Day (Observed)
    "2026-09-07",  # Labor Day
    "2026-11-26",  # Thanksgiving Day
    "2026-12-25",  # Christmas Day
}

# 2026 NYSE early-close (13:00 ET) days: day after Thanksgiving (2026-11-27), Christmas Eve (2026-12-24)
NYSE_EARLY_CLOSE_2026 = {
    "2026-11-27": 13,
    "2026-12-24": 13,
}


def build_nyse_trading_dates_2026(start_date: str = "2026-01-28", end_date: str = "2026-12-03") -> pd.DatetimeIndex:
    """Return exact 2026 NYSE trading dates (Monday-Friday excluding NYSE holidays)."""
    all_b = pd.date_range(start_date, end_date, freq="B")
    return pd.DatetimeIndex([d for d in all_b if d.strftime("%Y-%m-%d") not in NYSE_HOLIDAYS_2026])


def us_market_close_utc(d: pd.Timestamp) -> pd.Timestamp:
    """Return exact UTC timestamp of NYSE regular-session close for trading date `d` (DST & early-close aware)."""
    ds = d.strftime("%Y-%m-%d")
    close_hour = NYSE_EARLY_CLOSE_2026.get(ds, 16)
    local_dt = dt.datetime(d.year, d.month, d.day, close_hour, 0, 0, tzinfo=ET)
    return pd.Timestamp(local_dt.astimezone(UTC))


def _fetch_bytes(url: str, timeout: int = 15, retries: int = 3) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt + 1 == retries:
                raise
            if e.code in (418, 429):
                time.sleep(2.0 * (attempt + 1))
                continue
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"Exhausted retries fetching {url}")


def _paginate_fapi_klines(endpoint: str, symbol: str, start_ms: int, end_ms: int, interval: str = "1h") -> list:
    rows = []
    cur = start_ms
    while cur <= end_ms:
        url = f"{FAPI_BASE}/fapi/v1/{endpoint}?symbol={symbol}&interval={interval}&startTime={cur}&endTime={end_ms}&limit=1500"
        raw = _fetch_bytes(url)
        if raw is None:
            break
        batch = json.loads(raw.decode("utf-8"))
        if not batch:
            break
        rows.extend(batch)
        last_ot = int(batch[-1][0])
        if last_ot <= cur:
            break
        cur = last_ot + 1
        if len(batch) < 1500:
            break
        time.sleep(0.03)
    return rows


def _paginate_fapi_funding(symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    rows = []
    cur = start_ms
    while cur <= end_ms:
        url = f"{FAPI_BASE}/fapi/v1/fundingRate?symbol={symbol}&startTime={cur}&endTime={end_ms}&limit=1000"
        raw = _fetch_bytes(url)
        if raw is None:
            break
        batch = json.loads(raw.decode("utf-8"))
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1]["fundingTime"])
        if last_ts <= cur:
            break
        cur = last_ts + 1
        if len(batch) < 1000:
            break
        time.sleep(0.03)
    if not rows:
        return pd.DataFrame(columns=["funding_time_ms", "funding_rate", "funding_mark"])
    df = pd.DataFrame(rows)
    df["funding_time_ms"] = pd.to_numeric(df["fundingTime"], errors="coerce").astype("int64")
    df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["funding_mark"] = pd.to_numeric(df.get("markPrice", np.nan), errors="coerce")
    return (
        df[["funding_time_ms", "funding_rate", "funding_mark"]]
        .dropna(subset=["funding_time_ms", "funding_rate"])
        .sort_values("funding_time_ms")
        .drop_duplicates("funding_time_ms", keep="last")
        .reset_index(drop=True)
    )


def _fetch_one_day_oi_at_close(sym: str, trade_date: pd.Timestamp) -> dict | None:
    """Fetch Vision daily metrics ZIP for `(sym, trade_date)` and extract causal OI <= US market close."""
    ds = trade_date.strftime("%Y-%m-%d")
    url = f"{VISION_METRICS_BASE}/{sym}/{sym}-metrics-{ds}.zip"
    raw = _fetch_bytes(url, timeout=12, retries=2)
    if raw is None:
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            df = pd.read_csv(io.BytesIO(zf.read(zf.namelist()[0])))
    except Exception:
        return None
    if df.empty or "create_time" not in df.columns or "sum_open_interest" not in df.columns:
        return None

    close_utc = us_market_close_utc(trade_date)
    ts = pd.to_datetime(df["create_time"], utc=True, errors="coerce")
    oi_qty = pd.to_numeric(df["sum_open_interest"], errors="coerce")
    oi_val = pd.to_numeric(df.get("sum_open_interest_value", np.nan), errors="coerce")
    valid = ts.notna() & (ts <= close_utc) & (oi_qty > 0.0)
    if not valid.any():
        return None
    idx = ts[valid].idxmax()
    # Require snapshot within 60 minutes prior to regular close so stale snapshots aren't silently misdated
    lag_min = (close_utc - ts.loc[idx]).total_seconds() / 60.0
    if lag_min > 60.0:
        return None
    return {
        "date": ds,
        "decision_ts_utc": close_utc.isoformat(),
        "oi_available_at_utc": ts.loc[idx].isoformat(),
        "sum_open_interest": float(oi_qty.loc[idx]),
        "sum_open_interest_value": float(oi_val.loc[idx]) if np.isfinite(oi_val.loc[idx]) else float("nan"),
        "n_rows_day": int(len(df)),
    }


def fetch_tradfi_equity_universe(
    onboard_cutoff: str = "2026-05-31",
    end_date: str = "2026-12-03",
    out_dir: pathlib.Path = TRADFI_RAW_DIR,
    force: bool = False,
) -> dict:
    """Download and cache hourly klines/premium/mark/funding and daily Vision OI for all TradFi equity perps
    onboarded on or before `onboard_cutoff`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "universe_meta.json"

    if force or not meta_path.exists():
        info = json.loads(_fetch_bytes(f"{FAPI_BASE}/fapi/v1/exchangeInfo").decode("utf-8"))
        universe = []
        for s in info["symbols"]:
            if s.get("status") != "TRADING":
                continue
            sub = s.get("underlyingSubType") or []
            if "TradFi" not in sub or s.get("underlyingType") != "EQUITY":
                continue
            ob_ms = int(s["onboardDate"])
            ob_str = dt.datetime.fromtimestamp(ob_ms / 1000, UTC).strftime("%Y-%m-%d")
            if ob_str <= onboard_cutoff:
                universe.append(
                    {
                        "symbol": s["symbol"],
                        "onboard_date_utc": ob_str,
                        "onboard_ms": ob_ms,
                        "is_etf": s["symbol"] in KNOWN_ETF_SYMBOLS,
                    }
                )
        universe.sort(key=lambda x: (x["onboard_date_utc"], x["symbol"]))
        meta = {
            "fetched_utc": dt.datetime.now(UTC).isoformat(),
            "onboard_cutoff": onboard_cutoff,
            "end_date": end_date,
            "n_symbols": len(universe),
            "symbols": universe,
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    end_ms = int((pd.Timestamp(end_date, tz="UTC") + pd.Timedelta(hours=23, minutes=59)).timestamp() * 1000)
    nyse_dates = build_nyse_trading_dates_2026("2026-01-28", end_date)

    # 1. Fetch hourly REST data (klines, premiumIndexKlines, markPriceKlines, fundingRate)
    def _fetch_rest_symbol(rec: dict) -> Tuple[str, dict]:
        sym = rec["symbol"]
        start_ms = rec["onboard_ms"]
        sym_dir = out_dir / "hourly"
        sym_dir.mkdir(parents=True, exist_ok=True)
        kp = sym_dir / f"{sym}_hourly.csv.gz"
        fp = sym_dir / f"{sym}_funding.csv.gz"

        if not force and kp.exists() and fp.exists():
            return sym, {"cached": True}

        kl = _paginate_fapi_klines("klines", sym, start_ms, end_ms, "1h")
        pk = _paginate_fapi_klines("premiumIndexKlines", sym, start_ms, end_ms, "1h")
        mk = _paginate_fapi_klines("markPriceKlines", sym, start_ms, end_ms, "1h")
        fd = _paginate_fapi_funding(sym, start_ms, end_ms)

        df_k = pd.DataFrame(
            [
                (int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7]), float(r[10]))
                for r in kl
            ],
            columns=["open_time_ms", "open", "high", "low", "close", "volume", "quote_volume", "taker_buy_quote_vol"],
        ).drop_duplicates("open_time_ms", keep="last")
        df_p = pd.DataFrame(
            [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in pk],
            columns=["open_time_ms", "prem_open", "prem_high", "prem_low", "prem_close"],
        ).drop_duplicates("open_time_ms", keep="last")
        df_m = pd.DataFrame(
            [(int(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4])) for r in mk],
            columns=["open_time_ms", "mark_open", "mark_high", "mark_low", "mark_close"],
        ).drop_duplicates("open_time_ms", keep="last")

        merged = (
            df_k.merge(df_p, on="open_time_ms", how="outer")
            .merge(df_m, on="open_time_ms", how="outer")
            .sort_values("open_time_ms")
            .reset_index(drop=True)
        )
        merged.to_csv(kp, index=False, compression="gzip")
        fd.to_csv(fp, index=False, compression="gzip")
        return sym, {"hourly_rows": len(merged), "funding_rows": len(fd)}

    rest_stats = {}
    with ThreadPoolExecutor(max_workers=6) as ex:
        for sym, st in ex.map(_fetch_rest_symbol, meta["symbols"]):
            rest_stats[sym] = st

    # 2. Fetch daily Vision metrics OI at regular US close (parallel across all symbol-dates)
    oi_dir = out_dir / "oi_close"
    oi_dir.mkdir(parents=True, exist_ok=True)
    oi_stats = {}

    for rec in meta["symbols"]:
        sym = rec["symbol"]
        op = oi_dir / f"{sym}_oi_close.csv"
        if not force and op.exists():
            oi_stats[sym] = {"cached": True}
            continue
        ob_date = pd.Timestamp(rec["onboard_date_utc"])
        sym_dates = [d for d in nyse_dates if d >= ob_date]
        rows = []
        with ThreadPoolExecutor(max_workers=20) as ex:
            for res in ex.map(lambda d: _fetch_one_day_oi_at_close(sym, d), sym_dates):
                if res is not None:
                    rows.append(res)
        df_oi = pd.DataFrame(rows)
        if not df_oi.empty:
            df_oi = df_oi.sort_values("date").drop_duplicates("date", keep="last")
        df_oi.to_csv(op, index=False)
        oi_stats[sym] = {"oi_days": len(df_oi), "target_days": len(sym_dates)}

    return {"n_symbols": len(meta["symbols"]), "rest": rest_stats, "oi": oi_stats}


def build_tradfi_daily_panels(
    data_dir: pathlib.Path = TRADFI_RAW_DIR,
    fill_delay_hours: int = 1,
) -> Dict[str, pd.DataFrame]:
    """Construct strictly causal daily US-regular-close panels + synchronous hourly mark matrix for ①②④.

    Enforces `available_at <= decision_ts < fill_ts`:
      - Signals (`prem_close`, `oi_qty`, `orderflow_imb`, `past_1d_ret`) finalize at `decision_ts` (`16:00 ET` / `13:00 ET`).
      - Execution occurs strictly AFTER `decision_ts` at `fill_utc = close_utc + fill_delay_hours` (default +1h bar open).
      - Holding window `[fill_utc(D), fill_utc(D_next))` aligns exact funding settlements and synchronous hourly mark prices.
    """
    if fill_delay_hours <= 0:
        raise ValueError("fill_delay_hours must be strictly positive (decision_ts < fill_ts)")
    meta = json.loads((data_dir / "universe_meta.json").read_text(encoding="utf-8"))
    nyse_dates = build_nyse_trading_dates_2026("2026-01-28", meta["end_date"])
    close_utc_map = {d: us_market_close_utc(d) for d in nyse_dates}
    fill_utc_map = {d: close_utc_map[d] + pd.Timedelta(hours=fill_delay_hours) for d in nyse_dates}
    next_date_map = {nyse_dates[i]: nyse_dates[i + 1] for i in range(len(nyse_dates) - 1)}

    panel_names = [
        "prem_close", "prem_reg_mean", "oi_qty", "orderflow_imb", "reg_qvol",
        "entry_open", "fwd_price_ret", "fwd_funding_long", "fwd_mae_long", "fwd_mae_short",
        "past_1d_ret",
    ]
    panels = {name: pd.DataFrame(np.nan, index=nyse_dates, columns=[r["symbol"] for r in meta["symbols"]]) for name in panel_names}
    hourly_mark_series: Dict[str, pd.Series] = {}

    for rec in meta["symbols"]:
        sym = rec["symbol"]
        kp = data_dir / "hourly" / f"{sym}_hourly.csv.gz"
        fp = data_dir / "hourly" / f"{sym}_funding.csv.gz"
        op = data_dir / "oi_close" / f"{sym}_oi_close.csv"
        if not (kp.exists() and fp.exists() and op.exists()):
            continue

        hdf = pd.read_csv(kp)
        if hdf.empty:
            continue
        hdf["ts"] = pd.to_datetime(hdf["open_time_ms"], unit="ms", utc=True)
        hdf = hdf.set_index("ts").sort_index()
        if "mark_close" in hdf.columns:
            hourly_mark_series[sym] = pd.to_numeric(hdf["mark_close"], errors="coerce")

        fdf = pd.read_csv(fp)
        if not fdf.empty:
            fdf["ts"] = pd.to_datetime(fdf["funding_time_ms"], unit="ms", utc=True)
            fdf = fdf.set_index("ts").sort_index()

        odf = pd.read_csv(op)
        oi_map = {}
        if not odf.empty and "date" in odf.columns:
            oi_map = dict(zip(odf["date"], odf["sum_open_interest"]))

        prev_close_price = np.nan
        for d in nyse_dates:
            ds = d.strftime("%Y-%m-%d")
            if ds < rec["onboard_date_utc"]:
                continue
            close_utc = close_utc_map[d]
            fill_utc = fill_utc_map[d]
            n_reg_hours = 3 if ds in NYSE_EARLY_CLOSE_2026 else 6
            reg_start_utc = close_utc - pd.Timedelta(hours=n_reg_hours)
            reg_last_open_utc = close_utc - pd.Timedelta(hours=1)
            reg_bars = hdf.loc[(hdf.index >= reg_start_utc) & (hdf.index <= reg_last_open_utc)]

            if not reg_bars.empty:
                if reg_last_open_utc in reg_bars.index and np.isfinite(reg_bars.loc[reg_last_open_utc, "prem_close"]):
                    panels["prem_close"].loc[d, sym] = float(reg_bars.loc[reg_last_open_utc, "prem_close"])
                if reg_bars["prem_close"].notna().any():
                    panels["prem_reg_mean"].loc[d, sym] = float(reg_bars["prem_close"].mean())

                qvol_s = pd.to_numeric(reg_bars["quote_volume"], errors="coerce")
                tbuy_s = pd.to_numeric(reg_bars["taker_buy_quote_vol"], errors="coerce")
                if qvol_s.notna().any():
                    qvol = float(qvol_s.fillna(0.0).sum())
                    panels["reg_qvol"].loc[d, sym] = qvol
                    # Only compute orderflow imbalance when taker buy volume is observed (never impute NaN -> -1)
                    if qvol > 0.0 and tbuy_s[qvol_s.fillna(0.0) > 0.0].notna().all():
                        tbuy = float(tbuy_s.fillna(0.0).sum())
                        panels["orderflow_imb"].loc[d, sym] = (2.0 * tbuy - qvol) / qvol

                if reg_last_open_utc in reg_bars.index and np.isfinite(reg_bars.loc[reg_last_open_utc, "close"]):
                    c_now = float(reg_bars.loc[reg_last_open_utc, "close"])
                    if np.isfinite(prev_close_price) and prev_close_price > 0.0:
                        panels["past_1d_ret"].loc[d, sym] = (c_now / prev_close_price) - 1.0
                    prev_close_price = c_now

            if ds in oi_map and np.isfinite(oi_map[ds]) and oi_map[ds] > 0.0:
                panels["oi_qty"].loc[d, sym] = float(oi_map[ds])

            # Strictly causal execution: enter at `fill_utc = close_utc + fill_delay_hours` bar OPEN
            if fill_utc in hdf.index and np.isfinite(hdf.loc[fill_utc, "open"]):
                p_in = float(hdf.loc[fill_utc, "open"])
                panels["entry_open"].loc[d, sym] = p_in

                if d in next_date_map and p_in > 0.0:
                    d_next = next_date_map[d]
                    exit_utc = fill_utc_map[d_next]
                    if exit_utc in hdf.index and np.isfinite(hdf.loc[exit_utc, "open"]):
                        p_out = float(hdf.loc[exit_utc, "open"])
                        panels["fwd_price_ret"].loc[d, sym] = (p_out - p_in) / p_in

                        # Funding settlements strictly inside (fill_utc, exit_utc]
                        f_long = 0.0
                        if not fdf.empty:
                            f_slice = fdf.loc[(fdf.index > fill_utc) & (fdf.index <= exit_utc)]
                            if not f_slice.empty:
                                f_mark = f_slice["funding_mark"].where(f_slice["funding_mark"] > 0.0, p_in)
                                f_long = float(-(f_slice["funding_rate"] * (f_mark / p_in)).sum())
                        panels["fwd_funding_long"].loc[d, sym] = f_long

                        # Mark-price MAE over holding window [fill_utc, exit_utc)
                        hold_bars = hdf.loc[(hdf.index >= fill_utc) & (hdf.index < exit_utc)]
                        if not hold_bars.empty:
                            if hold_bars["mark_low"].notna().any():
                                min_ml = float(hold_bars["mark_low"].min())
                                panels["fwd_mae_long"].loc[d, sym] = max(0.0, (p_in - min_ml) / p_in)
                            if hold_bars["mark_high"].notna().any():
                                max_mh = float(hold_bars["mark_high"].max())
                                panels["fwd_mae_short"].loc[d, sym] = max(0.0, (max_mh - p_in) / p_in)

    panels["hourly_mark_close"] = pd.DataFrame(hourly_mark_series).sort_index()
    panels["fill_utc_series"] = pd.Series(fill_utc_map)
    return panels


if __name__ == "__main__":
    res = fetch_tradfi_equity_universe()
    ok_oi = sum(1 for v in res["oi"].values() if v.get("oi_days", 0) > 0 or v.get("cached"))
    print(f"Fetched {res['n_symbols']} TradFi equity perps; OI cached/fetched for {ok_oi} symbols.")
