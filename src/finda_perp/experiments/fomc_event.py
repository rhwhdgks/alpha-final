"""Incremental BTC cash over an existing USYC waiting account. See fomc_protocol."""
from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_intraday import archive
from finda_perp.experiments.fomc_protocol import (
    DATES, FEE, NAV, SLICES, START, STOP, STRESS, TARGET, schedule,
)

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/runs/fomc_event"
MIN = pd.Timedelta(minutes=1)


def month_data(month, sources):
    frames = []
    for kind, columns in (
        ("klines", ["close", "volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]),
        ("markPriceKlines", ["low"]),
    ):
        name = f"futures/um/monthly/{kind}/BTCUSDT/1m/BTCUSDT-1m-{month}.zip"
        data = pd.read_csv(BytesIO(archive(name, sources)), compression="zip",
                           usecols=["open_time", "close_time", *columns])
        data.index = pd.to_datetime(data.open_time, unit="ms", utc=True)
        if data.index.has_duplicates or not (data.close_time - data.open_time).eq(59999).all():
            raise ValueError(f"Invalid minute timestamps in {name}")
        frames.append(data[columns])
    return pd.concat(frames, axis=1)


def side_prices(bars, buying):
    """Market buy/sell print averages and base volume, without assuming depth."""
    if len(bars) != SLICES:
        raise ValueError("Missing same-side trades in an execution minute")
    cols = ["volume", "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]
    if not np.isfinite(bars[cols]).all().all():
        raise ValueError("Nonfinite trade volume in an execution minute")
    if (bars.taker_buy_volume.lt(0) | bars.taker_buy_volume.gt(bars.volume)
            | bars.taker_buy_quote_volume.lt(0) | bars.taker_buy_quote_volume.gt(bars.quote_volume)).any():
        raise ValueError("Impossible taker-buy volume exceeding total bar volume")
    base = bars.taker_buy_volume
    quote = bars.taker_buy_quote_volume
    if not buying:
        base = bars.volume - base
        quote = bars.quote_volume - quote
    if not (base.gt(0) & quote.gt(0)).all():
        raise ValueError("Missing same-side trades in an execution minute")
    return float((quote / base).mean()), float(base.min())


def probe(bars, funding, entry, exit_at):
    decision = entry - 5 * MIN
    reference_time = decision - 2 * MIN
    end = exit_at + SLICES * MIN
    frame = bars.reindex(pd.date_range(reference_time, end, freq="min", inclusive="left"))
    if not np.isfinite(frame[["close", "low"]]).all().all() or (frame[["close", "low"]] <= 0).any().any():
        raise ValueError("Incomplete price history")
    reference = frame.loc[reference_time, "close"]
    # Round down each equal slice to 0.001 BTC for this reference calculation.
    piece = np.floor(TARGET / reference / SLICES * 1000) / 1000
    if not np.isfinite(piece) or piece <= 0:
        raise ValueError("Rounded order slice quantity must be positive")
    qty = piece * SLICES
    buy, min_buy = side_prices(frame.loc[entry:entry + (SLICES - 1)*MIN], True)
    sell, min_sell = side_prices(frame.loc[exit_at:end - MIN], False)
    paid = funding.loc[(funding.index >= entry) & (funding.index < end)]
    expected = pd.date_range(entry.ceil("8h"), exit_at, freq="8h")
    if (len(paid) != 3 or not paid.index.floor("min").equals(expected)
            or paid.index.min() < entry + SLICES * MIN or paid.index.max() >= exit_at
            or not np.isfinite(paid[["fundingRate", "funding_mark_price"]]).all().all()
            or not paid.funding_mark_price.gt(0).all()):
        raise ValueError("Expected exactly three complete settlements between order windows")
    # A positive rate means the long pays. Settlement marks, not entry price.
    flows = -qty * paid.fundingRate * paid.funding_mark_price
    gross = qty * (sell - buy)
    traded = qty * (sell + buy)
    net = gross + flows.sum() - FEE * traded
    # Diagnostic only. Charge the full quantity against the lowest intraday mark.
    adverse = qty * min(0., frame.loc[entry:, "low"].min() - buy)
    return dict(decision=decision, entry=entry, end=end, reference=reference, qty=qty,
                buy=buy, sell=sell, notional=qty * buy, gross=gross, funding=flows.sum(),
                fees=FEE * traded, net=net, stressed=net - STRESS * traded,
                adverse_mark=adverse, max_side_fraction=piece / min(min_buy, min_sell))


def benchmark(period):
    row = period.loc[(period.window == "usyc_launch") & (period.token == "USYC")
                     & (period.external_custody_bp == 25) & (period.haircut_pct == 2)]
    if (len(row) != 1 or pd.Timestamp(row.iloc[0].start_utc) != START
            or pd.Timestamp(row.iloc[0].end_exclusive_utc) != STOP):
        raise ValueError("Expected the original USYC window and custody terms")
    rec = row.iloc[0]
    if "buffer_pct" not in period.columns or "initial_nav_usd" not in period.columns:
        raise ValueError("Benchmark period table must record buffer_pct and initial_nav_usd")
    if not np.isclose(rec.buffer_pct, 5.0, rtol=0, atol=1e-12) or not np.isclose(rec.initial_nav_usd, NAV, rtol=0, atol=1e-6):
        raise ValueError("Expected 5% cash buffer and $10m initial NAV in benchmark")
    vals = [rec.passive_cum_pct, rec.waiting_cum_pct, rec.preparation_cost_pp]
    if not np.isfinite(vals).all():
        raise ValueError("Nonfinite benchmark return fields")
    gap = (rec.passive_cum_pct - rec.waiting_cum_pct) * NAV / 100
    if not np.isclose(gap, rec.preparation_cost_pp * NAV / 100, rtol=0, atol=1e-5):
        raise ValueError("Inconsistent benchmark gap")
    return float(gap)


def summarize(rows, gap):
    primary = rows.loc[(rows.entry >= START) & (rows.end <= STOP)]
    pairs = primary.loc[primary.placebo_entry >= START]
    stats = []
    for name in ("net", "stressed"):
        pnl = primary[name]
        paired = pairs[name] - pairs["placebo_" + name]
        residual = pnl.sum() - max(0., pnl.max()) - gap
        hurdles_met = bool(residual > 0 and paired.sum() > 0)
        stats.append(dict(scenario=name, events=len(primary), winners=int(pnl.gt(0).sum()),
                          gross=primary.gross.sum(), funding=primary.funding.sum(),
                          cost=primary.gross.sum() + primary.funding.sum() - pnl.sum(),
                          net=pnl.sum(), nav_bp=pnl.sum() * 1e4 / NAV,
                          best=pnl.max(), worst=pnl.min(), median=pnl.median(),
                          gap=gap, vs_passive=pnl.sum() - gap, vs_passive_ex_best=residual,
                          pairs=len(pairs), matched=pairs[name].sum(),
                          placebo=pairs["placebo_" + name].sum(), paired_delta=paired.sum(),
                          paired_wins=int(paired.gt(0).sum()),
                          passes_scenario_hurdles=hurdles_met,
                          advance=bool(name == "stressed" and hurdles_met)))
    return pd.DataFrame(stats)


def run(directory=OUT):
    sources = []
    raw_path = ROOT / "data/raw/crypto_arb/BTCUSDT_funding_raw.csv"
    period_path = ROOT / "results/runs/crypto_token_carry/period.csv"
    proto_path = Path(__file__).with_name("fomc_protocol.py")
    if not period_path.exists():
        raise FileNotFoundError("Generate the baseline with python -m finda_perp.experiments.crypto_token_carry")
    blobs = {}
    for p in (raw_path, period_path, proto_path):
        data = p.read_bytes()
        blobs[p] = data
        sources.append(dict(url=str(p.relative_to(ROOT)), sha256=hashlib.sha256(data).hexdigest()))
    gap = benchmark(pd.read_csv(BytesIO(blobs[period_path])))
    funding = pd.read_csv(BytesIO(blobs[raw_path]))
    funding.index = pd.to_datetime(funding.fundingTime_ms, unit="ms", utc=True)
    months = sorted({ts.strftime("%Y-%m") for d in DATES for ctrl in (False, True)
                     for ts in schedule(d, ctrl)})
    bars = pd.concat([month_data(m, sources) for m in months], verify_integrity=True)
    records = []
    for date in DATES:
        event = probe(bars, funding, *schedule(date))
        placebo = probe(bars, funding, *schedule(date, True))
        records.append(dict(date=date, **event, **{"placebo_" + k: v for k, v in placebo.items()}))
    rows = pd.DataFrame(records)
    stats = summarize(rows, gap)
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in (("events", rows), ("summary", stats), ("sources", pd.DataFrame(sources))):
        df.to_csv(directory / f"{name}.csv", index=False)
    return stats


if __name__ == "__main__":
    print(run().to_string(index=False))
