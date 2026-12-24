"""Paired, point-in-time checks of displayed depth and historical trade flow, never fills."""
from __future__ import annotations

import gzip
import hashlib
import io
from datetime import timedelta
from zipfile import ZipFile

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_intraday import CACHE, DIRECTORY, archive
from finda_perp.experiments.crypto_carry_overlay import _cache_source
from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR

LATENCIES = (10, 100, 500)
BASELINE_MS = 100


def flow_windows(raw, arrival, buying):
    """Sum same-aggressor base volume in half-open 1s/60s intervals, ms or us archives."""
    with ZipFile(io.BytesIO(raw)) as z:
        with z.open(z.namelist()[0]) as stream:
            header = not stream.readline().split(b",")[0].isdigit()
    left = arrival.value // 1000
    day = arrival.floor("D").value // 1000
    if left + 60_000_000 > day + 86_400_000_000:
        raise ValueError("Need the next daily archive")
    totals = np.zeros(2)
    last = None
    with pd.read_csv(io.BytesIO(raw), compression="zip", header=None, skiprows=int(header),
                     usecols=[2, 5, 6], chunksize=200000) as chunks:
        for block in chunks:
            if not pd.api.types.is_bool_dtype(block[6]) or block[6].isna().any():
                raise ValueError("Unknown buyer-maker flag")
            micros = block[5].to_numpy(dtype=np.int64)
            if micros[0] < 10**14:
                micros = micros * 1000
            if (micros.min() < day or micros.max() >= day + 86_400_000_000 or
                    np.any(np.diff(micros) < 0) or (last is not None and micros[0] < last)):
                raise ValueError("Unexpected trade day, unit, or ordering")
            last = micros[-1]
            qty = block[2].to_numpy(float)
            if not np.isfinite(qty).all() or (qty <= 0).any():
                raise ValueError("Invalid trade size")
            mask = (micros >= left) & (block[6].to_numpy() == (not buying))
            for i, seconds in enumerate((1, 60)):
                totals[i] += qty[mask & (micros < left + seconds*1_000_000)].sum()
    if last is None:
        raise ValueError("Empty trade archive")
    return totals


def trade_checks(orders, sources):
    rows = []
    for symbol, group in orders.groupby("symbol"):
        ticks = pd.read_csv(RAW_CRYPTO_DIR / f"{symbol}_funding_raw.csv", usecols=["fundingTime_ms"])
        stamps = pd.to_datetime(ticks.fundingTime_ms, unit="ms", utc=True)
        for order in group.itertuples():
            arrival = order.probe_ts + timedelta(milliseconds=BASELINE_MS)
            row = dict(symbol=symbol, kind=order.kind, arrival=arrival, qty=order.qty)
            flows = []
            for leg, market in (("spot", "spot"), ("perp", "futures/um")):
                path = f"{market}/daily/aggTrades/{symbol}/{symbol}-aggTrades-{arrival:%Y-%m-%d}.zip"
                buying = (order.kind == "enter") == (leg == "spot")
                flows.append(flow_windows(archive(path, sources), arrival, buying))
            for i, seconds in enumerate((1, 60)):
                crossing = ((stamps >= arrival) & (stamps < arrival + timedelta(seconds=seconds))).any()
                for leg, volume in zip(("spot", "perp"), flows):
                    row[f"{leg}_{seconds}s"] = np.nan if crossing else volume[i] / order.qty
                row[f"min_{seconds}s"] = min(row[f"spot_{seconds}s"], row[f"perp_{seconds}s"])
            rows.append(row)
    return pd.DataFrame(rows)


def asof_books(stream, points, venue, symbol):
    """Return only the last observed row at each cutoff. Never take the next update."""
    header = next(stream).rstrip().split(b",")
    if (header[:4] != [b"exchange", b"symbol", b"timestamp", b"local_timestamp"] or
            len(header) != 104 or header[4:8] != [
                b"asks[0].price", b"asks[0].amount", b"bids[0].price", b"bids[0].amount"]):
        raise ValueError("Unexpected L2 header")
    times = sorted(set(points))
    result, prev = {}, None
    i = 0
    for line in stream:
        source, sym, stamp, receipt, levels = line.rstrip().split(b",", 4)
        if (source != venue.encode() or sym != symbol.encode() or
                (prev is not None and int(receipt) < prev[1])):
            raise ValueError("Wrong or disordered book")
        while i < len(times) and times[i] < int(receipt):
            result[times[i]] = prev
            i += 1
        if i == len(times):
            return result
        prev = int(stamp), int(receipt), levels
    for point in times[i:]:
        result[point] = prev
    return result


def sweep(levels, qty, buy):
    """Visible quantity fraction and price for a fully displayed leg only."""
    if not np.isfinite(qty) or qty <= 0:
        raise ValueError("Invalid target size")
    if (not np.isfinite(levels).all() or (levels <= 0).any() or
            levels[0, 0] <= levels[0, 2] or (np.diff(levels[:, 0]) <= 0).any() or
            (np.diff(levels[:, 2]) >= 0).any()):
        return np.nan, np.nan
    price, size = levels[:, :2].T if buy else levels[:, 2:].T
    if size.sum() < qty:
        return size.sum() / qty, np.nan
    take = np.minimum(size, np.maximum(qty - np.r_[0., size.cumsum()[:-1]], 0.))
    return 1., float(take @ price / qty)


def depth_at(books, point, qty):
    row = {}
    for leg in ("spot", "perp"):
        quote = books[leg].get(point)
        if quote is None:
            return dict(row, status="invalid")
        exchange, local, raw = quote
        row[f"{leg}_exchange_us"] = exchange
        row[f"{leg}_local_us"] = local
        row[f"{leg}_exchange_age_us"] = point - exchange
        row[f"{leg}_local_age_us"] = point - local
    row["skew_us"] = abs(row["spot_local_us"] - row["perp_local_us"])
    if any(not 0 <= v < 1_000_000 for key, v in row.items() if key.endswith("_age_us")):
        return dict(row, status="invalid")
    prices = {}
    for leg in ("spot", "perp"):
        raw = books[leg][point][2]
        levels = np.array([float(x) if x else np.nan for x in raw.split(b",")]).reshape(25, 4)
        depth, prices[leg] = sweep(levels, qty, leg == "spot")
        if not np.isfinite(depth):
            return dict(row, status="invalid")
        row[f"{leg}_fraction"] = depth
    if row["spot_fraction"] == row["perp_fraction"] == 1.:
        return dict(row, status="both", spot_vwap=prices["spot"], perp_vwap=prices["perp"])
    status = "spot_only" if row["spot_fraction"] == 1. else (
        "perp_only" if row["perp_fraction"] == 1. else "neither")
    return dict(row, status=status)


def public_books(symbol, day, times, sources):
    result = {}
    for leg, venue in (("spot", "binance"), ("perp", "binance-futures")):
        path = f"{venue}/book_snapshot_25/{day:%Y/%m/%d}/{symbol}.csv.gz"
        url = "https://datasets.tardis.dev/v1/" + path
        raw = _cache_source(CACHE / "tardis" / path, url)
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            result[leg] = asof_books(stream, times, venue, symbol)
            while stream.read(1024*1024):  # check gzip trailer and CRC even after last point
                pass
        sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest()))
    return result


def book_checks(candidates, sources):
    requests = []
    for order in candidates.itertuples():
        for latency in (0, *LATENCIES):
            when = order.probe_ts + timedelta(milliseconds=latency)
            requests.append(dict(symbol=order.symbol, strategy=order.strategy, qty=order.qty,
                                 probe_ts=order.probe_ts, latency_ms=latency,
                                 observed_at=when, point_us=when.value // 1000))
    rows = []
    requests = pd.DataFrame(requests)
    for (sym, day), group in requests.groupby(["symbol", requests.observed_at.dt.floor("D")]):
        books = public_books(sym, day, group.point_us, sources) if day.day == 1 else None
        for check in group.to_dict("records"):
            measured = depth_at(books, check["point_us"], check["qty"]) if books else dict(status="no_data")
            rows.append({**check, **measured})
    return pd.DataFrame(rows)


def validate(directory=DIRECTORY):
    orders = pd.read_csv(directory/"hourly_orders.csv", parse_dates=["probe_ts"])
    first = pd.read_csv(directory/"first.csv", parse_dates=["decision_ts"]).rename(columns={"decision_ts": "probe_ts"})
    columns = ["symbol", "probe_ts", "qty", "strategy"]
    candidates = pd.concat([first[columns], orders.loc[orders.kind == "enter", columns]], ignore_index=True)
    sources = []
    books = book_checks(candidates, sources)
    flows = trade_checks(orders, sources)
    books.to_csv(directory/"depth.csv", index=False)
    flows.to_csv(directory/"flows.csv", index=False)
    pd.DataFrame(sources).to_csv(directory/"liquidity_sources.csv", index=False)
    return books, flows


if __name__ == "__main__":
    depth, flows = validate()
    print(depth.groupby(["strategy", "latency_ms", "status"]).size().unstack(fill_value=0))
    print(flows.groupby("kind")[["min_1s", "min_60s"]].median())
