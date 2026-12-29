"""Verified Binance Vision premium index minute closes for the 8h funding study."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR, VISION_BASE
from finda_perp.experiments.crypto_carry_overlay import _cache_source

CACHE = RAW_CRYPTO_DIR.parent / "funding_8h"


def read_month(raw: bytes, month: pd.Timestamp) -> pd.Series:
    # Historical files may have no header. Use positions for both layouts.
    df = pd.read_csv(BytesIO(raw), compression="zip", header=None, usecols=[0, 4, 6, 8])
    if df.iloc[0, 0] == "open_time":
        df = df.iloc[1:]
    start, end = df[0].astype("int64"), df[6].astype("int64")
    grid = pd.date_range(month, month + pd.offsets.MonthBegin(1), freq="min", inclusive="left")
    actual = pd.DatetimeIndex(pd.to_datetime(start, unit="ms", utc=True))
    if (not (end - start).eq(59999).all() or actual.has_duplicates
            or not actual.isin(grid).all()):
        raise ValueError("Malformed premium minute times")
    values = df[4].astype(float).where(df[8].astype(int).gt(0))
    # Never interpolate a missing or empty minute from the rest of the cycle.
    return pd.Series(values.to_numpy(), index=actual).reindex(grid)


def premium_minutes(symbol: str, start: pd.Timestamp, end: pd.Timestamp):
    chunks, receipts = [], []
    for month in pd.date_range(start, end, freq="MS"):
        name = f"premiumIndexKlines/{symbol}/1m/{symbol}-1m-{month:%Y-%m}.zip"
        url = f"{VISION_BASE}/futures/um/monthly/{name}"
        path = CACHE / name
        raw = _cache_source(path, url)
        digest = hashlib.sha256(raw).hexdigest()
        if digest != _cache_source(Path(str(path) + ".CHECKSUM"), url + ".CHECKSUM").decode().split()[0]:
            raise ValueError(f"Checksum mismatch for {name}")
        closes = read_month(raw, month)
        receipts.append({"url": url, "sha256": digest, "missing_minutes": int((~np.isfinite(closes)).sum())})
        chunks.append(closes)
    return pd.concat(chunks), receipts
