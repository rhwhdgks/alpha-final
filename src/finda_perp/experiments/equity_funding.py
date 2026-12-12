"""Equity funding cash and Binance-side capacity only. No execution assumptions."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import hashlib
import json

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import FAPI_BASE, _parse_kline_zip
from finda_perp.experiments.basis_protocol import (
    EQUITIES, LAG, LATER, SECOND, SIZES, TRANSIT_US, cost_bp, sessions,
)
from finda_perp.experiments.crypto_carry_overlay import _cache_source
from finda_perp.experiments.crypto_intraday import CACHE, DIRECTORY, archive
from finda_perp.experiments.equity_funding_protocol import (
    CHANGE, LAST_MINUTE, LOT, PERIODS, forecast_bp,
)
from finda_perp.experiments.paired_basis import clock, download, snapshots, triggers

OUTPUT = DIRECTORY.parent / "equity_funding"
START, STOP = PERIODS[0][0], PERIODS[-1][1]
DAY = timedelta(days=1)
MINUTE = timedelta(minutes=1)
H8 = timedelta(hours=8)
SECOND_TD = timedelta(seconds=1)


def funding(symbol, sources):
    url = (f"{FAPI_BASE}/fapi/v1/fundingRate?symbol={symbol}USDT"
           f"&startTime={START.value // 10**6}&endTime={STOP.value // 10**6-1}&limit=1000")
    name = f"{symbol}-{START:%Y%m%d}-{STOP:%Y%m%d}.json"
    raw = _cache_source(CACHE / "equity_funding" / name, url)
    sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest()))
    frame = pd.DataFrame(json.loads(raw))
    if not 0 < len(frame) < 1000 or not frame.symbol.eq(symbol+"USDT").all():
        raise ValueError("Wrong symbol or potentially truncated settlements")
    return frame


def bar_files(symbol, kind):
    s = symbol + "USDT"
    for month in pd.date_range(START.replace(day=1), STOP.replace(day=1), freq="MS", inclusive="left"):
        yield f"futures/um/monthly/{kind}/{s}/1m/{s}-1m-{month:%Y-%m}.zip"
    for day in pd.date_range(STOP.replace(day=1), STOP, inclusive="left"):
        yield f"futures/um/daily/{kind}/{s}/1m/{s}-1m-{day:%Y-%m-%d}.zip"


def inputs():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    receipts, ticks = [], {}
    for symbol in EQUITIES:
        ticks[symbol] = funding(symbol, receipts)
    todo = [("prints", file) for symbol in EQUITIES
            for kind in ("premiumIndexKlines", "markPriceKlines") for file in bar_files(symbol, kind)]
    todo.extend(("book", f"binance-futures/book_snapshot_25/{day:%Y/%m/%d}/{s}USDT.csv.gz")
                for day in sessions() if day.day == 1 for s in EQUITIES)
    with ThreadPoolExecutor(5) as pool:
        for r in pool.map(download, todo):
            receipts.append(dict(url=r["url"], sha256=r["sha256"]))
    dest = OUTPUT / "sources.csv"
    listing = pd.DataFrame(receipts)
    if dest.exists() and not listing.equals(pd.read_csv(dest)):
        raise ValueError("Input snapshot has changed")
    listing.to_csv(dest, index=False)
    return ticks


def minute_closes(symbol, kind):
    table = pd.concat([_parse_kline_zip((CACHE / name).read_bytes()) for name in bar_files(symbol, kind)])
    ix = pd.DatetimeIndex(pd.to_datetime(table.open_time_ms, unit="ms", utc=True))
    if (ix.has_duplicates or not ix.is_monotonic_increasing or not ix.floor("min").equals(ix)
            or not (table.close_time_ms - table.open_time_ms).eq(59999).all()):
        raise ValueError("Invalid minute clock")
    values = table.close.to_numpy(float)
    if np.isinf(values).any() or (kind == "markPriceKlines" and (values <= 0).any()):
        raise ValueError("Invalid minute values")
    return pd.Series(values, index=ix)


def events(raw):
    r = raw.copy()
    r["stamp"] = pd.to_datetime(r.fundingTime, unit="ms", utc=True)
    r["nominal"] = r.stamp.dt.floor("h")
    r["rate_bp"] = r.fundingRate.astype(float) * 10000
    r["mark"] = r.markPrice.astype(float)
    if (not r.rateType.isin(["Regular", "Special"]).all() or not r.stamp.is_monotonic_increasing
            or not np.isfinite(r[["rate_bp", "mark"]]).all().all() or (r.mark <= 0).any()
            or r.duplicated(["stamp", "rateType"]).any()):
        raise ValueError("Invalid funding event")
    r["cash"] = r.rate_bp * r.mark / 10000
    regular = r[r.rateType == "Regular"]
    grid = pd.date_range(START, STOP, freq="8h", inclusive="left")
    if (regular.nominal.duplicated().any() or not grid.isin(regular.nominal).all()
            or (regular.stamp - regular.nominal >= MINUTE).any()):
        raise ValueError("Missing or ambiguous scheduled settlements")
    return r


def cash_bp(rows, reference):
    """Per fixed underlying unit, positive when the short receives."""
    return 10000 * rows.cash.sum() / reference


def single_screen(symbol, left, right, r, premium, marks):
    cycles = pd.date_range(left, right-H8, freq="8h", inclusive="left")
    times = pd.date_range(left, right-H8, freq="min", inclusive="left")
    prices = marks.reindex(times).to_numpy().reshape(-1, 480)
    estimates = forecast_bp(premium.reindex(times).to_numpy().reshape(-1, 480))
    regular = r[r.rateType == "Regular"].set_index("nominal")
    rows = []
    for n, start in enumerate(cycles):
        end = start + H8
        inside = regular.loc[(regular.index > start) & (regular.index <= end)]
        if len(inside) < 1 or inside.index[-1] != end:
            raise ValueError("No target settlement")
        # Classify clock deviations for evaluation only. Never suppress an ex ante signal.
        regime = "new" if start >= CHANGE else ("transition" if end > CHANGE else "old")
        valid = np.isfinite(estimates[n, :LAST_MINUTE]) & np.isfinite(prices[n, :LAST_MINUTE])
        last = int(np.flatnonzero(valid)[-1]) if valid.any() else -1
        final = estimates[n, last] if last >= 0 else np.nan
        scheduled = inside.iloc[-1]
        for size in SIZES:
            budget = cost_bp(size)
            candidates = np.flatnonzero(valid & (estimates[n, :LAST_MINUTE] > budget))
            row = dict(symbol=symbol, size=size, start=start, target=end, regime=regime,
                       regular_count=len(inside), standard=len(inside) == 1,
                       target_time=scheduled.stamp, target_bp=scheduled.rate_bp, budget_bp=budget,
                       last_forecast_bp=final, last_minute=last+1, valid_updates=valid.sum(),
                       hit=bool(len(candidates)),
                       recheck=False, passed=False)
            if len(candidates):
                i = int(candidates[0])
                decision = start + (i+1)*MINUTE + SECOND_TD
                funded = decision + timedelta(seconds=LAG)
                arrival = funded + timedelta(microseconds=TRANSIT_US)
                new_estimate = estimates[n, i+1]
                exit_probe = scheduled.stamp + MINUTE
                after = inside[(inside.stamp > arrival) & (inside.stamp < exit_probe)]
                if after.empty or arrival >= end:
                    raise ValueError("No settlement after probe")
                ref = prices[n, i]
                special = r[(r.rateType == "Special") & (r.stamp > arrival) & (r.stamp < exit_probe)]
                target_cash = scheduled.cash * 10000 / ref
                row.update(decision=decision, arrival=arrival, exit_probe=exit_probe, entry_reference=ref,
                           forecast_bp=estimates[n, i], recheck_bp=new_estimate,
                           recheck=new_estimate > budget, first_time=after.stamp.iloc[0],
                           first_cash_bp=cash_bp(after.iloc[:1], ref), target_cash_bp=target_cash,
                           all_regular_bp=cash_bp(after, ref),
                           special_bp=cash_bp(special, ref),
                           passed=(new_estimate > budget and target_cash > budget))
            rows.append(row)
    return rows


def weekly_screen(symbol, left, right, r):
    rows = []
    week = 7 * DAY
    anchors = pd.date_range(left, right, freq="W-MON") + timedelta(hours=16, minutes=1)
    regular = r[r.rateType == "Regular"]
    for decision in anchors:
        if decision - week < left or decision + week > right:
            continue
        prior = regular[(regular.stamp + SECOND_TD <= decision) &
                        (regular.stamp > decision-week)]
        if len(prior) < 21:
            raise ValueError("Incomplete history")
        previous = prior.tail(21)
        ref = previous.mark.iloc[-1]
        expected = previous.rate_bp.sum()
        arrival = decision + timedelta(seconds=LAG, microseconds=TRANSIT_US)
        held = r[(r.stamp > arrival) & (r.stamp <= decision+week)]
        realized = held[held.rateType == "Regular"]
        if len(realized) < 21:
            raise ValueError("Incomplete next week")
        first_21 = cash_bp(realized.head(21), ref)
        for size in SIZES:
            budget = cost_bp(size, 7)
            rows.append(dict(symbol=symbol, size=size, decision=decision, arrival=arrival,
                             end=decision+week, prior_count=len(prior), regular_count=len(realized),
                             prior_start=previous.stamp.iloc[0], prior_end=previous.stamp.iloc[-1],
                             first=realized.stamp.iloc[0], event_21=realized.stamp.iloc[20],
                             last=realized.stamp.iloc[-1],
                             reference=ref, forecast_bp=expected, budget_bp=budget,
                             cash_21_bp=first_21, all_regular_bp=cash_bp(realized, ref),
                             special_bp=cash_bp(held[held.rateType == "Special"], ref),
                             hit=expected > budget, passed=expected > budget and first_21 > budget))
    return rows


def holding(symbol, left, right, r):
    frame = r[(r.stamp >= left) & (r.stamp < right)]
    start = left + MINUTE
    reference = frame[(frame.rateType == "Regular") & (frame.stamp + SECOND_TD <= start)]
    if len(reference) != 1:
        raise ValueError("Missing starting mark")
    mark = reference.mark.iloc[0]
    held = frame[frame.stamp > start]
    regular = held[held.rateType == "Regular"]
    special = held[held.rateType == "Special"]
    return [dict(symbol=symbol, size=size, start=start, stop=right, mark=mark,
                 regular_count=len(regular), special_count=len(special),
                 positive=(regular.rate_bp > 0).sum(), negative=(regular.rate_bp < 0).sum(),
                 regular_bp=cash_bp(regular, mark), special_bp=cash_bp(special, mark),
                 regular_usdt=cash_bp(regular, mark)*size/10000, budget_bp=cost_bp(size, (right-start)/DAY))
            for size in SIZES]


def capacity(symbol, day):
    """CME unavailable: diagnostic of perpetual short entry capacity only."""
    grid = clock(day)
    points = (grid[:, None] + np.array([0, TRANSIT_US])).ravel()
    levels, stamps = snapshots("binance-futures", symbol+"USDT", day, points)
    ages = points[:, None] - stamps
    if np.any(np.isfinite(levels[:, 0, 2]) & ((ages < 0) | (ages >= SECOND)).any(axis=1)):
        raise ValueError("Stale or future book")
    n = len(triggers(grid))
    bid = levels[:2*n:2, 0, 2]
    available = levels[:, :, 3].sum(axis=1)
    known = np.isfinite(bid) & np.isfinite(available[:2*n:2])
    checks = np.column_stack([available[delta:delta+2*n:2] for delta in (0, 2*LAG, 2*LAG+1)])
    rows = []
    for size in SIZES:
        for lot in LOT:
            lots = np.floor(size / bid / lot)
            needed = lots * lot
            valid = known & (lots >= 1)
            first = valid & (checks[:, 0] >= needed)
            later = first & np.isfinite(checks).all(axis=1)
            survives = later & (checks >= needed[:, None]).all(axis=1)
            code = ("S" if lot == 100 else "X") + symbol
            rows.append(dict(day=day.date(), symbol=symbol, size=size, shares=lot, cme_code=code,
                             observed=valid.sum(), initial=first.sum(), recheck_missing=(first & ~later).sum(),
                             all_three=survives.sum(), cme_book="not_observed"))
    return rows


def bulletin():
    """Manual context only. CME Preliminary Daily Bulletin #235, Section 75, Dec 7 2026.

    Dec26 Globex volume and settlement. Never joined to Binance book dates or signals.
    The publication URL rolls. Volumes are daily contracts, not bid/ask depth.
    """
    rows = []
    for symbol, price, standard, micro in (
        ("NVDA", 131.08, 638, 1779), ("TSLA", 368.90, 86, 378), ("AAPL", 349.54, 15, 295)
    ):
        shares = 100 * standard + 10 * micro
        rows.append(dict(day="2026-12-07", symbol=symbol, expiry="DEC26", settlement_usd=price,
                         standard=standard, micro=micro, shares=shares,
                         shares_times_settlement_usd=round(shares * price, 2),
                         bulletin="235 preliminary, section 75",
                         source="https://www.cmegroup.com/daily_bulletin/current/Section75_Single_Stock_Futures.pdf"))
    return pd.DataFrame(rows)


def error_table(frame):
    """One paired forecast per scheduled cycle with no intermediate settlement."""
    sub = frame.loc[(frame["size"] == SIZES[0]) & frame.standard & frame.last_forecast_bp.notna()].copy()
    sub["error_bp"] = (sub.last_forecast_bp - sub.target_bp).abs()
    sub["zero_bp"] = sub.target_bp.abs()
    return sub.groupby("regime").agg(cycles=("target", "size"), signals=("hit", "sum"),
                                     rechecked=("recheck", "sum"), passed=("passed", "sum"),
                                     mae_bp=("error_bp", "mean"),
                                     zero_mae_bp=("zero_bp", "mean")).reset_index()


def replication(frame):
    rows = []
    for size in SIZES:
        sub = frame[frame["size"] == size]
        passed = sub[sub.passed].copy()
        dates = pd.to_datetime(passed.decision, utc=True).dt.normalize() if len(passed) else pd.DatetimeIndex([], tz="UTC")
        hits = sub[sub.hit]
        rows.append(dict(size=size, trials=len(sub), signals=len(hits), passed=len(passed),
                         days=dates.nunique(), later_days=dates[dates >= LATER].nunique(),
                         advance=size == SIZES[0] and dates.nunique() >= 2 and (dates >= LATER).any()))
    return pd.DataFrame(rows)


def main():
    ticks = inputs()
    tables = {key: [] for key in ("single", "weekly", "holding", "perp_capacity")}
    for symbol, raw in ticks.items():
        r = events(raw)
        premiums = minute_closes(symbol, "premiumIndexKlines")
        marks = minute_closes(symbol, "markPriceKlines")
        for left, right in PERIODS:
            tables["single"].extend(single_screen(symbol, left, right, r, premiums, marks))
            tables["weekly"].extend(weekly_screen(symbol, left, right, r))
            tables["holding"].extend(holding(symbol, left, right, r))
        for day in sessions():
            if day.day == 1:
                tables["perp_capacity"].extend(capacity(symbol, day))
    decisions = []
    for key, data in tables.items():
        frame = pd.DataFrame(data)
        frame.to_csv(OUTPUT / f"{key}.csv", index=False)
        if key == "single":
            error_table(frame).to_csv(OUTPUT / "forecast_errors.csv", index=False)
        if key in ("single", "weekly"):
            decisions.append(replication(frame).assign(rule=key))
    pd.concat(decisions).to_csv(OUTPUT / "replication.csv", index=False)
    bulletin().to_csv(OUTPUT / "cme_context.csv", index=False)


if __name__ == "__main__":
    main()
