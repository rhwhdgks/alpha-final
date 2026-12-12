"""Append November 2026 in memory. Keep the original October study inputs immutable."""
from __future__ import annotations

import hashlib
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import FAPI_BASE, RAW_CRYPTO_DIR, VISION_BASE, _parse_kline_zip
from finda_perp.experiments.crypto_carry_overlay import SYMBOLS, _cache_source

CACHE = RAW_CRYPTO_DIR.parent / "carry_november_2026"
START = pd.Timestamp("2026-11-01", tz="UTC")
STOP = pd.Timestamp("2026-12-01", tz="UTC")
CLOCK = pd.date_range(START, STOP, freq="h", inclusive="left")


def _month(symbol):
    receipts = []

    def archive(relative):
        url = f"{VISION_BASE}/{relative}"
        raw = _cache_source(CACHE / relative, url)
        checksum = _cache_source(CACHE / (relative + ".CHECKSUM"), url + ".CHECKSUM")
        digest = hashlib.sha256(raw).hexdigest()
        if checksum.decode().split()[0] != digest:
            raise ValueError(f"Archive checksum mismatch for {symbol} {relative}")
        receipts.append({"url": url, "sha256": digest})
        return raw

    grid = pd.DataFrame(index=CLOCK)
    for leg, market in (("S", "spot/monthly/klines"), ("F", "futures/um/monthly/klines"),
                        ("M", "futures/um/monthly/markPriceKlines")):
        raw = archive(f"{market}/{symbol}/1h/{symbol}-1h-2026-11.zip")
        data = _parse_kline_zip(raw)
        hours = pd.DatetimeIndex(pd.to_datetime(data.open_time_ms, unit="ms", utc=True))
        if not hours.equals(CLOCK) or not (data.close_time_ms - data.open_time_ms).eq(3_599_999).all():
            raise ValueError(f"{symbol} {leg} incomplete November clock")
        for col in ("open", "high", "low", "close"):
            grid[f"{leg}_{col}"] = data[col].to_numpy()
        if leg != "M":
            grid[f"{leg}_qvol"] = data.quote_volume.to_numpy()
    if not np.isfinite(grid).all().all() or not grid.gt(0).all().all():
        raise ValueError(f"{symbol} invalid November market data")

    start_ms, end_ms = START.value // 10**6, STOP.value // 10**6 - 1
    url = (f"{FAPI_BASE}/fapi/v1/fundingRate?symbol={symbol}"
           f"&startTime={start_ms}&endTime={end_ms}&limit=1000")
    raw = _cache_source(CACHE / f"{symbol}-funding.json", url)
    receipts.append({"url": url, "sha256": hashlib.sha256(raw).hexdigest()})
    events = pd.DataFrame(json.loads(raw))
    monthly = archive(f"futures/um/monthly/fundingRate/{symbol}/{symbol}-fundingRate-2026-11.zip")
    vision = pd.read_csv(io.BytesIO(monthly), compression="zip")
    rates = events.fundingRate.astype(float)
    marks = events.markPrice.astype(float)
    if (events.empty or not events.symbol.eq(symbol).all()
            or not events.fundingTime.equals(vision.calc_time)
            or not np.allclose(rates, vision.last_funding_rate, rtol=0, atol=1e-12)
            or not np.isfinite(marks).all() or not marks.gt(0).all()):
        raise ValueError(f"{symbol} REST and Vision settlement mismatch")
    hours = pd.DatetimeIndex(pd.to_datetime(events.fundingTime, unit="ms", utc=True)).floor("h")
    if hours.has_duplicates or not hours.isin(CLOCK).all():
        raise ValueError(f"{symbol} ambiguous November settlements")
    grid["has_funding"] = CLOCK.isin(hours)
    grid["n_fund_events"] = grid.has_funding.astype(int)
    grid["fr"] = pd.Series(rates.to_numpy(), index=hours).reindex(CLOCK, fill_value=0.0)
    grid["funding_mark"] = pd.Series(marks.to_numpy(), index=hours)
    for name in ("mark_missing", "spot_missing", "perp_missing"):
        grid[name] = False
    # The signal and ledger take rates from the existing independent H.15 publication clock.
    extra = pd.DataFrame({"bar_time": hours, "fundingTime_ms": events.fundingTime,
                          "fundingRate": rates, "funding_mark_price": marks})
    return grid.rename_axis("time").reset_index(), extra, receipts


def with_november(histories):
    extended, events, sources = {}, {}, []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for sym, (bars, new, receipts) in zip(SYMBOLS, pool.map(_month, SYMBOLS)):
            base = histories[sym]
            old = pd.read_csv(RAW_CRYPTO_DIR / f"{sym}_funding_raw.csv", usecols=list(new))
            old["bar_time"] = pd.to_datetime(old.bar_time, utc=True)
            events[sym] = pd.concat([old.loc[old.bar_time < START], new], ignore_index=True)
            extended[sym] = pd.concat([base, bars], ignore_index=True)
            sources.extend(receipts)
    return extended, events, pd.DataFrame(sources)
