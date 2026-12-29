"""Non-trading replay of the screens frozen in basis_protocol."""
from __future__ import annotations

import gzip
import hashlib
import io
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from zipfile import ZipFile

import numpy as np
import pandas as pd

from finda_perp.experiments.basis_protocol import (
    ANNUAL_BP, DATED, EQUITIES, LAG, LATER, SECOND, SIZES, TRADE_BP, TRANSIT_US, block, cost_bp,
    expiry, markets, sessions,
)
from finda_perp.experiments.crypto_carry_overlay import _cache_source
from finda_perp.experiments.crypto_intraday import CACHE, DIRECTORY, archive
from finda_perp.experiments.intraday_liquidity import asof_books

OUTPUT = DIRECTORY.parent / "paired_basis"


def files():
    for day in sessions():
        for symbol in EQUITIES + DATED:
            for i, pair in enumerate(markets(symbol, day)):
                if day.day == 1:
                    venue = ("binance", "binance-futures")[i]
                    yield "book", f"{venue}/book_snapshot_25/{day:%Y/%m/%d}/{pair}.csv.gz"
                if symbol in EQUITIES:
                    market = ("spot", "futures/um")[i]
                    yield "prints", f"{market}/daily/aggTrades/{pair}/{pair}-aggTrades-{day:%Y-%m-%d}.zip"


def download(item):
    kind, name = item
    if kind == "book":
        url = "https://datasets.tardis.dev/v1/" + name
        raw = _cache_source(CACHE / "tardis" / name, url)
        row = dict(url=url, sha256=hashlib.sha256(raw).hexdigest())
    else:
        rows = []
        raw = archive(name, rows)
        row = rows[0]
    return dict(kind=kind, name=name, bytes=len(raw), **row)


def inputs():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(5) as pool:
        rows = list(pool.map(download, files()))
    sources = pd.DataFrame(rows)
    dest = OUTPUT / "sources.csv"
    if dest.exists() and not sources.equals(pd.read_csv(dest)):
        raise ValueError("Source snapshot changed. Compare manifests before rerunning.")
    sources.to_csv(dest, index=False)


def clock(day):
    start, stop = block(day)
    return np.arange(start, stop + SECOND, SECOND, dtype=np.int64)


def triggers(grid):
    """Leave one whole second after the funding recheck and before the time stop."""
    return grid[:-(LAG + 2)]


def summary(gap, hurdle):
    valid = np.isfinite(gap)
    signal = valid & (gap > hurdle)
    edges = np.diff(np.r_[0, signal, 0].astype(int))
    runs = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return dict(seconds=len(gap), paired=valid.sum(), positive=(gap[valid] > 0).sum(),
                peak_bp=gap[valid].max() if valid.any() else np.nan,
                above=signal.sum(), longest_s=runs.max(initial=0))


def whole_block(gap, hurdle):
    """Coverage audit includes the seconds reserved for recheck and exit, up to 19:59."""
    return {"block_" + k: v for k, v in summary(gap, hurdle).items()}


def trade_side(path, day, spot):
    """Most adverse same-direction print in each second. No forward filling."""
    with ZipFile(path) as z:
        with z.open(z.namelist()[0]) as f:
            header = not f.readline().split(b",")[0].isdigit()
    df = pd.read_csv(path, header=None, skiprows=int(header), usecols=[1, 2, 5, 6])
    if (df.empty or not pd.api.types.is_bool_dtype(df[6])
            or not pd.api.types.is_integer_dtype(df[5]) or df.isna().any().any()
            or not np.isfinite(df[[1, 2]]).all().all() or (df[[1, 2]] <= 0).any().any()):
        raise ValueError(f"Malformed {path}")
    times = df[5].to_numpy() * (1 if spot else 1000)
    midnight = day.value // 1000
    if times.min() < midnight or times.max() >= midnight + 86400 * SECOND or (np.diff(times) < 0).any():
        raise ValueError(f"Check trade clock or date: {path}")
    # Buyer is maker => the incoming trade sells. Choose the complementary spot side.
    use = df[6].to_numpy() == (not spot)
    group = df.loc[use, 1].groupby(times[use] // SECOND)
    return group.max() if spot else group.min()


def common(symbol, day, size):
    return dict(symbol=symbol, day=day.date().isoformat(), size=size,
                segment="later" if day >= LATER else "early",
                market="equity" if symbol in EQUITIES else "dated")


def utc(micros):
    return pd.Timestamp(int(micros), unit="us", tz="UTC").isoformat()


def print_day(task):
    symbol, day = task
    g = clock(day)
    prices = []
    for i, pair in enumerate(markets(symbol, day)):
        folder = ("spot", "futures/um")[i]
        path = CACHE / f"{folder}/daily/aggTrades/{pair}/{pair}-aggTrades-{day:%Y-%m-%d}.zip"
        side = trade_side(path, day, i == 0)
        prices.append(side.reindex(g // SECOND).to_numpy())
    gap = 10000 * (prices[1] / prices[0] - 1)
    sample = gap[:len(triggers(g))]
    rows = []
    for size in SIZES:
        hurdle = cost_bp(size)
        row = dict(**common(symbol, day, size), **summary(sample, hurdle), hurdle_bp=hurdle,
                   **whole_block(gap[:-1], hurdle))
        ids = np.flatnonzero(sample > hurdle)
        row["status"] = "no_trigger" if row["paired"] else "no_pair"
        if len(ids):
            k = ids[0]
            later = gap[k + LAG]
            row.update(first_end=utc(g[k] + SECOND), first_bp=gap[k], later_bp=later,
                       status="missing" if not np.isfinite(later) else
                       ("above_again" if later > hurdle else "below"))
        rows.append(row)
    return rows


def snapshots(venue, pair, day, points):
    path = CACHE / "tardis" / f"{venue}/book_snapshot_25/{day:%Y/%m/%d}/{pair}.csv.gz"
    with gzip.open(path, "rb") as stream:
        columns = [f"{side}[{level}].{field}" for level in range(25)
                   for side in ("asks", "bids") for field in ("price", "amount")]
        if stream.readline().decode().strip().split(",")[4:] != columns:
            raise ValueError("Unexpected book column order")
        stream.seek(0)
        books = asof_books(stream, points, venue, pair)
        while stream.read(1 << 20):  # also check the gzip CRC
            pass
    result = np.full((len(points), 25, 4), np.nan)
    stamps = np.full((len(points), 2), -1, dtype=np.int64)
    for i, t in enumerate(points):
        quote = books.get(t)
        if quote is None:
            continue
        exchange, local, raw = quote
        stamps[i] = exchange, local
        if 0 <= t - local < SECOND and 0 <= t - exchange < SECOND:
            fields = raw.split(b",")
            if len(fields) != 100:
                raise ValueError("Invalid book width")
            if all(fields):
                result[i] = np.fromstring(raw, sep=",").reshape(25, 4)
            else:
                result[i] = np.array([float(f) if f else np.nan for f in fields]).reshape(25, 4)
    top = result[:, 0]
    valid = np.isfinite(top).all(axis=1) & (top > 0).all(axis=1) & (top[:, 0] > top[:, 2])
    result[~valid] = np.nan  # lower levels never invalidate a valid top-price trigger
    for side, sign in ((0, 1), (2, -1)):
        levels = result[:, :, side:side+2]
        usable = np.isfinite(levels).all(axis=2) & (levels > 0).all(axis=2)
        usable[:, 1:] &= sign * np.diff(levels[:, :, 0], axis=1) > 0
        levels[~np.logical_and.accumulate(usable, axis=1)] = np.nan
    return result, stamps


def vwap(levels, quantity, buy):
    """Full size only. Also return observed capacity, which can be below the target."""
    px, qty = (levels[:, :, 0], levels[:, :, 1]) if buy else (levels[:, :, 2], levels[:, :, 3])
    capacity = qty.sum(axis=1)
    remaining = quantity[:, None] - (qty.cumsum(axis=1) - qty)
    value = (px * np.minimum(qty, np.maximum(remaining, 0))).sum(axis=1)
    return np.where(capacity >= quantity, value / quantity, np.nan), capacity


def quote_path(grid, books, stamps, k, quantity, hurdle, equity):
    """Fixed first signal only. Never search ahead for a fill if the first one fails."""
    row = dict(first_ts=utc(grid[k]), first_qty=quantity, passed=False)
    reference = books[0][2*k, 0, 0]  # keep the same redeemed principal at every check
    for stage, idx in (("initial", 2*k), ("funded", 2*(k+LAG)), ("arrival", 2*(k+LAG)+1)):
        now = grid[idx//2] + idx % 2 * TRANSIT_US
        row[stage + "_ts"] = utc(now)
        px = []
        for i, key in enumerate(("spot", "future")):
            level = books[i][idx:idx+1]
            p, cap = vwap(level, np.array([quantity]), i == 0)
            px.append(p[0])
            row[f"{stage}_{key}_depth_ratio"] = cap[0] / quantity
            for j, ts in enumerate(("exchange", "local")):
                row[f"{stage}_{key}_{ts}_us"] = stamps[i][idx, j]
        if not all(np.isfinite(b[idx, 0, 0]) for b in books):
            return dict(row, status=stage + "_missing")
        if not np.isfinite([row[stage + "_spot_depth_ratio"], row[stage + "_future_depth_ratio"]]).all():
            return dict(row, status=stage + "_incomplete")
        if not np.isfinite(px).all():
            return dict(row, status=stage + "_depth")
        row[stage + "_bp"] = 10000 * (px[1] - px[0]) / reference
        if row[stage + "_bp"] <= hurdle:
            return dict(row, status=stage + "_cost")
    if not equity:
        return dict(row, passed=True, status="dated_entry_only")
    spot, future = books
    cross = np.flatnonzero(future[::2, 0, 0] <= spot[::2, 0, 2])
    later = cross[cross > k + LAG]
    j = int(later[0]) if len(later) else len(grid)-1
    row.update(exit_reason="converged" if len(later) else "timeout",
               exit_signal_ts=utc(grid[j]), exit_arrival_ts=utc(grid[j]+TRANSIT_US))
    idx = 2*j+1
    if not all(np.isfinite(b[idx, 0, 0]) for b in books):
        return dict(row, status="exit_missing")
    sold = vwap(spot[idx:idx+1], np.array([quantity]), False)[0][0]
    cover = vwap(future[idx:idx+1], np.array([quantity]), True)[0][0]
    if not np.isfinite(sold + cover):
        return dict(row, status="exit_depth")
    net = 10000 * ((px[1] - px[0]) + (sold - cover)) / reference - hurdle
    return dict(row, status="closed", passed=net > 0, spread_after_budget_bp=net)


def book_day(task):
    symbol, day = task
    grid = clock(day)
    points = (grid[:, None] + np.array([0, TRANSIT_US])).ravel()
    books, stamps = zip(*(snapshots(venue, pair, day, points) for venue, pair in
                          zip(("binance", "binance-futures"), markets(symbol, day))))
    decision = triggers(grid)
    n = len(decision)
    spot, future = (b[:2*n:2] for b in books)
    ask = spot[:, 0, 0]
    all_gap = 10000 * (books[1][:-2:2, 0, 2] / books[0][:-2:2, 0, 0] - 1)
    gap = all_gap[:n]
    equity = symbol in EQUITIES
    rows = []
    for size in SIZES:
        if equity:
            all_hurdles = np.full(len(all_gap), cost_bp(size))
        else:
            until = (expiry(day).value // 1000 - grid[:-1]) / SECOND / 86400
            all_hurdles = cost_bp(size, until[0]) + (until - until[0]) * ANNUAL_BP / 365
        hurdle = all_hurdles[:n]
        qty = size / ask
        buy, sc = vwap(spot, qty, True)
        sell, fc = vwap(future, qty, False)
        full = np.isfinite(buy + sell)
        valid = np.isfinite(gap)
        priced = 10000 * (sell - buy) / ask
        capacity = np.minimum(sc, fc) * ask
        row = dict(**common(symbol, day, size), **summary(gap, hurdle),
                   **whole_block(all_gap, all_hurdles),
                   start_hurdle_bp=hurdle[0], end_hurdle_bp=hurdle[-1],
                   spot_size=(valid & (sc >= qty)).sum(), future_size=(valid & (fc >= qty)).sum(),
                   both_size=full.sum(), positive_size=(priced > 0).sum(),
                   above_size=(priced > hurdle).sum(),
                   incomplete=(valid & ~np.isfinite(capacity)).sum(),
                   max_joint_usdt=np.nanmax(capacity) if np.isfinite(capacity).any() else np.nan,
                   # Post-run break-even diagnostics, never a trigger or choice of fee tier.
                   peak_size_bp=priced[full].max() if full.any() else np.nan,
                   fee_room_bp=(priced[full] - hurdle[full] + TRADE_BP).max() if full.any() else np.nan,
                   passed=False, status="no_trigger" if valid.any() else "no_pair")
        ids = np.flatnonzero(gap > hurdle)
        if len(ids):
            k = ids[0]
            row.update(first_bp=gap[k], first_hurdle_bp=hurdle[k])
            row.update(quote_path(grid, books, stamps, k, qty[k], hurdle[k], equity))
        rows.append(row)
    return rows


def replication(books):
    """Repeatability gate for obtaining more data, never a claim about returns."""
    rows = []
    for market, group in books[books["size"] == SIZES[0]].groupby("market"):
        hits = group[group.passed]
        days = hits.day.nunique()
        later = hits.loc[hits.segment == "later", "day"].nunique()
        rows.append(dict(market=market, dates=group.day.nunique(), passing_dates=days,
                         trigger_dates=group.loc[group.above > 0, "day"].nunique(),
                         trigger_symbol_days=(group.above > 0).sum(),
                         unresolved_exits=group.status.str.startswith("exit_").sum(),
                         later_passing_dates=later, advance=days >= 2 and later >= 1))
    return pd.DataFrame(rows)


def main():
    inputs()
    days = sessions()
    books = [(s, d) for d in days if d.day == 1 for s in EQUITIES + DATED]
    prints = [(s, d) for d in days for s in EQUITIES]
    with ProcessPoolExecutor(3) as pool:
        for name, func, tasks in (("books", book_day, books), ("prints", print_day, prints)):
            result = pd.DataFrame([row for rows in pool.map(func, tasks) for row in rows])
            result.to_csv(OUTPUT / f"{name}.csv", index=False)
            if name == "books":
                replication(result).to_csv(OUTPUT / "replication.csv", index=False)
            print(name, len(result), flush=True)


if __name__ == "__main__":
    main()
