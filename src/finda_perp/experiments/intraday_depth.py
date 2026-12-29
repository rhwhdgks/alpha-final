"""Reconstruct deeper displayed books for the same points as the top-25 audit."""
from __future__ import annotations

import hashlib
import os
import shutil
from urllib.request import urlopen

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_intraday import CACHE, DIRECTORY
from finda_perp.experiments.intraday_liquidity import public_books


def archive_book(venue, symbol, day, sources):
    name = f"{venue}/incremental_book_L2/{day:%Y/%m/%d}/{symbol}.csv.gz"
    path = CACHE / "tardis" / name
    url = "https://datasets.tardis.dev/v1/" + name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(f".{os.getpid()}.part")
        try:
            with urlopen(url, timeout=90) as response, temp.open("wb") as handle:
                if response.status != 200:
                    raise ValueError("Expected a whole daily archive")
                shutil.copyfileobj(response, handle, 1024**2)
                if response.headers.get("Content-Length") and handle.tell() != int(response.headers["Content-Length"]):
                    raise ValueError("Incomplete archive")
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    sources.append(dict(url=url, sha256=digest.hexdigest()))
    return path


class Book:
    """Absolute price-level sizes; reset when a new snapshot starts, including across chunks."""
    def __init__(self):
        self.seen = self.in_snapshot = False
        self.sides = {"ask": {}, "bid": {}}
        self.local = self.exchange = None

    def update(self, part):
        if part.empty:
            return
        snapshots = part.is_snapshot.to_numpy()
        new = np.flatnonzero(snapshots & ~np.r_[self.in_snapshot, snapshots[:-1]])
        self.in_snapshot = bool(snapshots[-1])
        if len(new):
            self.sides = {"ask": {}, "bid": {}}
            self.seen = True
            part = part.iloc[new[-1]:]
        if not self.seen:
            return
        self.local = int(part.local_timestamp.iloc[-1])
        self.exchange = int(part.timestamp.max())
        # Only final amounts per level between two requested points affect the next snapshot.
        changes = part.drop_duplicates(["side", "price"], keep="last")
        for side, price, amount in changes[["side","price","amount"]].itertuples(index=False, name=None):
            levels = self.sides[side]
            if amount == 0:
                levels.pop(price, None)
            else:
                levels[price] = amount

    def view(self, point, top25):
        if (not self.seen or self.in_snapshot or top25 is None
                or not 0 <= point - self.local < 1_000_000
                or not 0 <= point - self.exchange < 1_000_000):
            return None
        ask = np.array(sorted(self.sides["ask"].items()))
        bid = np.array(sorted(self.sides["bid"].items(), reverse=True))
        if min(len(ask), len(bid)) < 25:
            return None
        reference = np.fromstring(top25[2], sep=",").reshape(25, 4)
        if not np.allclose(np.column_stack([ask[:25], bid[:25]]), reference, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Top 25 mismatch at {point}")
        return ask, bid, self.local, self.exchange


def reconstruct(chunks, points, top):
    points = sorted(set(points))
    state, out, previous = Book(), {}, -1
    for chunk in chunks:
        times = chunk.local_timestamp.to_numpy()
        if (not pd.api.types.is_bool_dtype(chunk.is_snapshot) or times[0] < previous
                or (np.diff(times) < 0).any() or (chunk.amount < 0).any() or
                (chunk.price <= 0).any() or chunk.isna().any().any()):
            raise ValueError("Invalid or unordered L2 updates")
        previous = times[-1]
        left = 0
        # Wait for a strictly later receipt so all changes with equal time are atomic.
        while points and points[0] < times[-1]:
            point = points.pop(0)
            right = times.searchsorted(point, side="right")
            state.update(chunk.iloc[left:right])
            out[point] = state.view(point, top.get(point))
            left = right
        if not points:
            break
        state.update(chunk.iloc[left:])
    if points:
        raise ValueError("No updates beyond requested observation time")
    return out


def price(view, qty, buying):
    ask, bid, local, exchange = view
    chosen = ask if buying else bid
    size = chosen[:, 1]
    n = np.searchsorted(size.cumsum(), qty, side="left") + 1
    if n > len(chosen):
        return None
    take = size[:n].copy()
    take[-1] = qty - take[:-1].sum()
    return dict(vwap=float(chosen[:n, 0] @ take / qty), levels=n,
                mid=float((ask[0, 0] + bid[0, 0]) / 2), local_us=local, exchange_us=exchange)


def run(directory=DIRECTORY):
    scans = pd.read_csv(directory/"depth.csv", parse_dates=["observed_at", "probe_ts"], date_format="mixed")
    active = scans[~scans.status.isin(["no_data", "invalid"])]
    old = pd.read_csv(directory/"hourly_orders.csv", parse_dates=["probe_ts"])
    old = old.set_index(["symbol","probe_ts"])
    results, sources = [], []
    for (symbol, day), group in active.groupby(["symbol", active.observed_at.dt.floor("D")]):
        print("Rebuilding", symbol, day, flush=True)
        top = public_books(symbol, day, group.point_us, sources)
        views = {}
        for leg, venue in (("spot","binance"), ("perp","binance-futures")):
            path = archive_book(venue, symbol, day, sources)
            with pd.read_csv(path, chunksize=400000, usecols=[
                    "timestamp", "local_timestamp", "is_snapshot", "side", "price", "amount"],
                    dtype={"side":"category","price":float,"amount":float}) as chunks:
                views[leg] = reconstruct(chunks, group.point_us, top[leg])
        for order in group.itertuples():
            r = dict(symbol=symbol, strategy=order.strategy, probe_ts=order.probe_ts,
                     latency_ms=order.latency_ms, qty=order.qty, status="invalid")
            results.append(r)
            s, f = views["spot"][order.point_us], views["perp"][order.point_us]
            if s is None or f is None:
                continue
            spot = price(s, order.qty, True)
            perp = price(f, order.qty, False)
            if not spot or not perp:
                r["status"] = "insufficient_depth"
                continue
            r["status"] = "both"
            for leg, data in (("spot", spot), ("perp", perp)):
                r.update({f"{leg}_{key}": value for key, value in data.items()})
            r["mid_cost_bp"] = 1e4 * ((spot["vwap"] - spot["mid"]) + (perp["mid"] - perp["vwap"])) / spot["mid"]
            if order.strategy == "legacy_enter":
                original = old.loc[(symbol, order.probe_ts)]
                r["legacy_impact_bp"] = original.legacy_impact_bp
                r["open_cost_bp"] = 1e4 * ((spot["vwap"] - original.spot_price) +
                                            (original.perp_price - perp["vwap"])) / original.spot_price
    output = pd.DataFrame(results)
    output.to_csv(directory/"deep_book.csv", index=False)
    pd.DataFrame(sources).to_csv(directory/"deep_sources.csv", index=False)
    return output


if __name__ == "__main__":
    print(run().query("latency_ms == 100").to_string(index=False))
