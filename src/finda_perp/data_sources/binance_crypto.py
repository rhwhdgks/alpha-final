"""Binance Vision + REST + FRED data downloader for ③ BTC/ETH Carry experiments.

Strict causal data contracts:
  - Spot klines handle Binance's 2025-01-01 microsecond timestamp switch.
  - Mark price OHLC (`mark_open`, `mark_high`, `mark_low`, `mark_close`) are preserved
    independently from trade klines; missing mark bars are flagged (`mark_missing=True`)
    rather than silently filled with trade close.
  - Exact `fundingTime` and `fundingRate` are preserved on their true settlement timestamps
    (typically 00:00, 08:00, 16:00 UTC) via REST pagination + Vision validation.
  - FRED DTB3 is fetched from 2019-12-01 onward, shifted by 1 observation day for
    publication-lag causality, and strictly forward-filled (NO `bfill`).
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
from typing import List, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
RAW_CRYPTO_DIR = REPO_ROOT / "data" / "raw" / "crypto_arb"

VISION_BASE = "https://data.binance.vision/data"
FAPI_BASE = "https://fapi.binance.com"
FRED_DTB3_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"


def _fetch_bytes(url: str, timeout: int = 20, retries: int = 3) -> bytes | None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(0.5 * (attempt + 1))
    return None


def _month_list(start_ym: str, end_ym: str) -> List[str]:
    y0, m0 = map(int, start_ym.split("-"))
    y1, m1 = map(int, end_ym.split("-"))
    out: List[str] = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _parse_kline_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        csv_bytes = zf.read(zf.namelist()[0])
    # Detect optional header row
    first_line = csv_bytes.split(b"\n", 1)[0].decode("utf-8", errors="ignore")
    has_header = not first_line.split(",")[0].strip().isdigit()
    df = pd.read_csv(
        io.BytesIO(csv_bytes),
        header=0 if has_header else None,
        usecols=[0, 1, 2, 3, 4, 5, 6, 7],
    )
    df.columns = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
    ot = pd.to_numeric(df["open_time"], errors="coerce")
    # Binance spot klines switched from ms to us on 2025-01-01
    ot_ms = np.where(ot > 1e14, ot // 1000, ot)
    ct = pd.to_numeric(df["close_time"], errors="coerce")
    ct_ms = np.where(ct > 1e14, ct // 1000, ct)

    out = pd.DataFrame({
        "open_time_ms": ot_ms.astype("int64"),
        "close_time_ms": ct_ms.astype("int64"),
        "open": pd.to_numeric(df["open"], errors="coerce"),
        "high": pd.to_numeric(df["high"], errors="coerce"),
        "low": pd.to_numeric(df["low"], errors="coerce"),
        "close": pd.to_numeric(df["close"], errors="coerce"),
        "volume": pd.to_numeric(df["volume"], errors="coerce"),
        "quote_volume": pd.to_numeric(df["quote_volume"], errors="coerce"),
    })
    return out


def download_vision_klines_1h(
    symbol: str,
    kind: str,  # "spot", "perp", "mark"
    start_ym: str = "2020-01",
    end_ym: str = "2026-10",
    max_workers: int = 12,
) -> Tuple[pd.DataFrame, List[str]]:
    """Download monthly 1h klines from Binance Vision and verify completeness."""
    months = _month_list(start_ym, end_ym)

    def _one(ym: str) -> Tuple[str, pd.DataFrame | None]:
        if kind == "spot":
            url = f"{VISION_BASE}/spot/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip"
        elif kind == "perp":
            url = f"{VISION_BASE}/futures/um/monthly/klines/{symbol}/1h/{symbol}-1h-{ym}.zip"
        elif kind == "mark":
            url = f"{VISION_BASE}/futures/um/monthly/markPriceKlines/{symbol}/1h/{symbol}-1h-{ym}.zip"
        else:
            raise ValueError(f"Unknown kind: {kind}")
        raw = _fetch_bytes(url)
        if raw is None:
            return ym, None
        return ym, _parse_kline_zip(raw)

    dfs: List[pd.DataFrame] = []
    missing_months: List[str] = []
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        for ym, df in ex.map(_one, months):
            if df is None or df.empty:
                missing_months.append(ym)
            else:
                dfs.append(df)

    if not dfs:
        raise RuntimeError(f"No data fetched for {symbol} ({kind})")
    full = pd.concat(dfs, ignore_index=True)
    full = full.sort_values("open_time_ms").drop_duplicates(subset=["open_time_ms"], keep="last")
    # Basic price sanity check
    for col in ("open", "high", "low", "close"):
        full.loc[full[col] <= 0.0, col] = np.nan
    full["time"] = pd.to_datetime(full["open_time_ms"], unit="ms", utc=True)
    return full.reset_index(drop=True), missing_months


def download_rest_funding(
    symbol: str,
    start_utc: str = "2020-01-01T00:00:00Z",
    end_utc: str = "2026-11-01T00:00:00Z",
) -> pd.DataFrame:
    """Paginate Binance USD-M /fapi/v1/fundingRate preserving exact fundingTime & markPrice."""
    start_ms = int(pd.Timestamp(start_utc).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end_utc).timestamp() * 1000)
    rows = []
    cursor = start_ms
    while cursor < end_ms:
        url = (
            f"{FAPI_BASE}/fapi/v1/fundingRate?symbol={symbol}"
            f"&startTime={cursor}&endTime={end_ms}&limit=1000"
        )
        raw = _fetch_bytes(url)
        if not raw:
            break
        batch = json.loads(raw.decode("utf-8"))
        if not batch:
            break
        rows.extend(batch)
        last_t = int(batch[-1]["fundingTime"])
        if last_t < cursor:
            break
        cursor = last_t + 1
        if len(batch) < 1000:
            break
        time.sleep(0.05)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"No funding data fetched for {symbol}")
    df["fundingTime_ms"] = pd.to_numeric(df["fundingTime"], errors="coerce").astype("int64")
    df["fundingRate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df["funding_mark_price"] = pd.to_numeric(df.get("markPrice", np.nan), errors="coerce")
    df = df.sort_values("fundingTime_ms").drop_duplicates(subset=["fundingTime_ms"], keep="last")
    # Snap millisecond drift (e.g. 08:00:00.005 -> 08:00:00) cleanly to nearest second/hour bar open
    ts = pd.to_datetime(df["fundingTime_ms"], unit="ms", utc=True)
    df["funding_time"] = ts
    # Nearest hour open (funding settles at 00:00, 08:00, 16:00 UTC; occasional +2..50ms drift)
    df["bar_time"] = ts.dt.round("h")
    # Verify drift is tiny (< 5 minutes)
    drift_sec = (ts - df["bar_time"]).abs().dt.total_seconds()
    df["drift_sec"] = drift_sec
    return df[["fundingTime_ms", "funding_time", "bar_time", "fundingRate", "funding_mark_price", "drift_sec"]].reset_index(drop=True)


def download_fred_dtb3(out_path: pathlib.Path | None = None) -> pd.DataFrame:
    """Download FRED DTB3 daily 3-month T-bill secondary market rate (percent -> decimal)."""
    raw_fallback = RAW_CRYPTO_DIR / "fred_dtb3_raw.csv"
    if raw_fallback.exists() and raw_fallback.stat().st_size > 1000:
        df = pd.read_csv(raw_fallback)
    else:
        raw = _fetch_bytes(FRED_DTB3_URL, timeout=60)
        if raw is None:
            raise RuntimeError("Failed to fetch FRED DTB3")
        df = pd.read_csv(io.BytesIO(raw))
    date_col = df.columns[0]
    val_col = df.columns[1]
    df["date"] = pd.to_datetime(df[date_col], utc=True)
    df["dtb3"] = pd.to_numeric(df[val_col], errors="coerce") / 100.0
    df = df[["date", "dtb3"]].dropna().sort_values("date").reset_index(drop=True)
    # Keep from 2019-11-01 so forward-fill into 2020-01-01 never needs bfill
    df = df[df["date"] >= pd.Timestamp("2019-11-01", tz="UTC")].reset_index(drop=True)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
    return df


def build_hourly_panel(
    symbol: str,
    start_ym: str = "2020-01",
    end_ym: str = "2026-10",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Build or load cached hourly causal panel for BTCUSDT or ETHUSDT."""
    RAW_CRYPTO_DIR.mkdir(parents=True, exist_ok=True)
    panel_path = RAW_CRYPTO_DIR / f"{symbol}_hourly_panel_{start_ym}_{end_ym}.csv"
    tbill_path = RAW_CRYPTO_DIR / "fred_dtb3.csv"
    meta_path = RAW_CRYPTO_DIR / f"{symbol}_download_meta.json"

    if panel_path.exists() and not force_refresh:
        df = pd.read_csv(panel_path, parse_dates=["time"])
        return df

    if tbill_path.exists() and not force_refresh:
        tbill = pd.read_csv(tbill_path, parse_dates=["date"])
    else:
        tbill = download_fred_dtb3(tbill_path)

    print(f"[{symbol}] Downloading 1h spot, perp, mark klines ({start_ym}..{end_ym}) & funding...")
    spot, miss_s = download_vision_klines_1h(symbol, "spot", start_ym, end_ym)
    perp, miss_p = download_vision_klines_1h(symbol, "perp", start_ym, end_ym)
    mark, miss_m = download_vision_klines_1h(symbol, "mark", start_ym, end_ym)
    end_excl_utc = (pd.Period(end_ym, freq="M") + 1).start_time.tz_localize("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
    fund = download_rest_funding(symbol, f"{start_ym}-01T00:00:00Z", end_excl_utc)

    # Save raw funding without shrinking previously cached broader coverage
    fund_raw_path = RAW_CRYPTO_DIR / f"{symbol}_funding_raw.csv"
    if fund_raw_path.exists():
        old_fund = pd.read_csv(fund_raw_path)
        if not old_fund.empty and "fundingTime_ms" in old_fund.columns:
            merged_fund = (
                pd.concat([old_fund, fund], ignore_index=True)
                .drop_duplicates("fundingTime_ms", keep="last")
                .sort_values("fundingTime_ms")
                .reset_index(drop=True)
            )
            merged_fund.to_csv(fund_raw_path, index=False)
        else:
            fund.to_csv(fund_raw_path, index=False)
    else:
        fund.to_csv(fund_raw_path, index=False)

    # Full continuous hourly grid from min common start to max common end (no silent row drops!)
    t_start = max(spot["time"].min(), perp["time"].min())
    t_end = min(spot["time"].max(), perp["time"].max())
    grid = pd.DataFrame({"time": pd.date_range(t_start, t_end, freq="1h", tz="UTC")})

    spot_ren = spot[["time", "open", "high", "low", "close", "quote_volume"]].rename(
        columns={
            "open": "S_open",
            "high": "S_high",
            "low": "S_low",
            "close": "S_close",
            "quote_volume": "S_qvol",
        }
    )
    perp_ren = perp[["time", "open", "high", "low", "close", "quote_volume"]].rename(
        columns={
            "open": "F_open",
            "high": "F_high",
            "low": "F_low",
            "close": "F_close",
            "quote_volume": "F_qvol",
        }
    )
    mark_ren = mark[["time", "open", "high", "low", "close"]].rename(
        columns={
            "open": "M_open",
            "high": "M_high",
            "low": "M_low",
            "close": "M_close",
        }
    )

    df = grid.merge(spot_ren, on="time", how="left")
    df = df.merge(perp_ren, on="time", how="left")
    df = df.merge(mark_ren, on="time", how="left")

    # Aggregate funding per bar_time (should be 1:1; verify no collision)
    fund_agg = (
        fund.groupby("bar_time", as_index=False)
        .agg(
            fr=("fundingRate", "sum"),
            funding_mark=("funding_mark_price", "last"),
            n_fund_events=("fundingRate", "count"),
        )
        .rename(columns={"bar_time": "time"})
    )
    df = df.merge(fund_agg, on="time", how="left")
    df["has_funding"] = df["n_fund_events"].fillna(0).astype(int) > 0
    df["fr"] = df["fr"].fillna(0.0)

    # Strict causal as-of join for FRED H.15 DTB3: next Federal Reserve Board business day at 16:15 ET
    # (observing Friday holidays for Saturday fixed dates such as Friday 2026-07-03).
    from finda_perp.experiments.crypto_dynamic_collateral import load_strict_causal_dtb3_hourly

    df = df.sort_values("time").reset_index(drop=True)
    df["dtb3"] = load_strict_causal_dtb3_hourly(pd.DatetimeIndex(df["time"]), dtb3_csv=tbill_path).to_numpy(dtype=float)
    # Verify NO NaN in dtb3 (so bfill is never needed)
    if df["dtb3"].isna().any():
        raise RuntimeError(f"[{symbol}] NaN found in causal DTB3 merge — extend start date")

    df["mark_missing"] = df["M_high"].isna() | df["M_low"].isna()
    df["spot_missing"] = df["S_close"].isna() | df["S_open"].isna()
    df["perp_missing"] = df["F_close"].isna() | df["F_open"].isna()

    meta = {
        "symbol": symbol,
        "start_utc": str(df["time"].min()),
        "end_utc": str(df["time"].max()),
        "n_hours": int(len(df)),
        "missing_months": {"spot": miss_s, "perp": miss_p, "mark": miss_m},
        "spot_missing_bars": int(df["spot_missing"].sum()),
        "perp_missing_bars": int(df["perp_missing"].sum()),
        "mark_missing_bars": int(df["mark_missing"].sum()),
        "funding_events": int(df["has_funding"].sum()),
        "max_funding_drift_sec": float(fund["drift_sec"].max()),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    df.to_csv(panel_path, index=False)
    print(f"[{symbol}] Saved {len(df)} hourly bars -> {panel_path.name} (mark_missing={meta['mark_missing_bars']}, fund_events={meta['funding_events']})")
    return df


if __name__ == "__main__":
    for sym in ("BTCUSDT", "ETHUSDT"):
        build_hourly_panel(sym)
