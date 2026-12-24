"""Frozen one-minute opportunity scan. No candle is used as a hypothetical fill."""
from __future__ import annotations

import hashlib
from datetime import timedelta

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR, VISION_BASE, _parse_kline_zip
from finda_perp.experiments.crypto_carry_overlay import _cache_source
from finda_perp.experiments.crypto_conference_validation import _build_realistic_panels
from finda_perp.experiments.crypto_dynamic_collateral import OUT, SYMBOLS
from finda_perp.experiments.crypto_net_carry import WINDOWS, prepare_market, replay
from finda_perp.experiments.funding_premium import premium_minutes
from finda_perp.experiments.settlement_calibration import monthly_fits
from finda_perp.strategies.net_carry import apply_signals, trade_costs
from finda_perp.strategies.settlement_carry import HOUR, holding_plans, premium_forecast, settlement_rule

CACHE = RAW_CRYPTO_DIR.parent / "carry_intraday"
DIRECTORY = OUT.parent / "crypto_intraday"
_, FIRST, LAST = WINDOWS[0]
STOP = LAST + HOUR
MINUTE = timedelta(minutes=1)
PUBLICATION = timedelta(seconds=1)


def archive(name, sources):
    url = f"{VISION_BASE}/{name}"
    raw = _cache_source(CACHE / name, url)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _cache_source(CACHE / (name + ".CHECKSUM"), url + ".CHECKSUM").decode().split()[0]:
        raise ValueError(f"Checksum mismatch for {name}")
    sources.append(dict(url=url, sha256=digest))
    return raw


def minute_market(symbol, month, sources):
    grid = pd.date_range(month, month + pd.offsets.MonthBegin(), freq="min", inclusive="left")
    out = pd.DataFrame(index=grid)
    for col, kind in (("decision_spot", "spot/monthly/klines"),
                      ("decision_perp", "futures/um/monthly/klines"),
                      ("decision_mark", "futures/um/monthly/markPriceKlines")):
        path = f"{kind}/{symbol}/1m/{symbol}-1m-{month:%Y-%m}.zip"
        bars = _parse_kline_zip(archive(path, sources))
        bars.index = pd.DatetimeIndex(pd.to_datetime(bars.open_time_ms, unit="ms", utc=True))
        if (not (bars.close_time_ms - bars.open_time_ms).eq(59999).all()
                or bars.index.has_duplicates or not bars.index.isin(grid).all()):
            raise ValueError(f"Invalid minute archive {path}")
        trade = bars.quote_volume.gt(0) if col != "decision_mark" else True
        out[col] = bars.close.where(bars.close.gt(0) & trade)
        if col == "decision_perp":
            out[["high", "low", "quote_volume"]] = bars[["high", "low", "quote_volume"]].where(
                bars.high.ge(bars.low) & bars.low.gt(0) & trade)
    return out


def prefixes(minutes):
    """One price proxy per 12 five-second samples. A missing minute invalidates later prefixes."""
    if (not len(minutes) or len(minutes) % 480 or minutes.index[0] != minutes.index[0].floor("8h")
            or not minutes.index.equals(pd.date_range(minutes.index[0], periods=len(minutes),
                                                       freq="min", tz="UTC"))):
        raise ValueError("Expected UTC cycles with explicit gaps")
    blocks = minutes.to_numpy(dtype=float).reshape(-1, 480)
    weights = np.arange(480) * 12 + 6.5
    weighted = np.cumsum(blocks * weights, axis=1) / np.cumsum(weights)
    premium = weighted.ravel()
    rates = premium + np.clip(.0001 - premium, -.0005, .0005)
    return pd.Series(rates, index=minutes.index + MINUTE)


def scan_month(bars, premium, events, hourly, token, wire, feasible, fits, stop):
    """Every input is observable by the assumed decision time t+1s, before any arrival."""
    rates = prefixes(premium)
    t = rates.index
    target = t.floor("8h") + 8 * HOUR
    use = (t > t.floor("8h")) & (target < stop)
    t, target = t[use], target[use]
    if bars.index.has_duplicates or not bars.index.equals(
            pd.date_range(bars.index[0], periods=len(bars), freq="min", tz="UTC")):
        raise ValueError("Expected consecutive minute prices")
    # A prefix ending at t uses the candle opened at t-1 minute, never the one at t.
    prices = bars[["decision_spot", "decision_perp", "decision_mark"]].copy()
    high, low = bars.high.rolling(60).max(), bars.low.rolling(60).min()
    prices["vol_1h_prev"] = np.log(high / low) / np.sqrt(4*np.log(2))
    prices["qvol_prev"] = bars.quote_volume.rolling(60).sum().clip(lower=1e5)
    prices.index = prices.index + MINUTE
    p = prices.loc[t].copy()
    valid = np.isfinite(p).all(axis=1)
    hours = t.floor("h")
    for key in ("leverage", "spot_fee", "perp_fee"):
        p[key] = hourly[key].loc[hours].to_numpy()
    p["decision_ts"] = t + PUBLICATION
    if (hourly.decision_ts.loc[hours].array > p.decision_ts.array).any():
        raise ValueError("Future hourly schedule")
    carry = pd.Series(token.loc[hours].to_numpy(), index=t)
    # Use only events that arrived at or before t+1s under the same reporting delay.
    raw = pd.DatetimeIndex(pd.to_datetime(events.fundingTime_ms, unit="ms", utc=True))
    if not raw.is_monotonic_increasing or raw.has_duplicates:
        raise ValueError("Expected unique ordered funding events")
    first = raw.searchsorted(target - 8*HOUR)
    right = (raw + PUBLICATION).searchsorted(p.decision_ts, side="right")
    prior = np.maximum(0, right - 1)
    regular = (right - first == 1) & (raw[prior].floor("h") == target - 8*HOUR)
    rate = rates.loc[t].where(regular)
    # The single-payment control prices an eight-hour holding plan at every
    # decision, including when the next payment is less than one hour away.
    opportunity, cost = trade_costs(p, carry, hours=8)
    g = (rate * p.decision_mark / p.decision_spot - opportunity).where(valid)
    base = pd.DataFrame(dict(
        target=target, decision_ts=p.decision_ts, valid_price=valid, regular=regular,
        complete=rates.loc[t].notna(), rate=rate, opportunity=opportunity, one_way=cost, g=g,
        last_rate=np.where(regular, events.fundingRate.to_numpy()[prior], np.nan)), index=t)
    plans = holding_plans(base, p, carry, fits, window_end=stop - MINUTE)
    allowed = wire.loc[hours].to_numpy() & feasible.loc[hours].to_numpy()
    if not np.isfinite(cost[valid]).all() or (cost[valid] <= 0).any():
        raise ValueError("Invalid one-way cost")
    return plans.assign(decision_spot=p.decision_spot, decision_perp=p.decision_perp,
                        decision_mark=p.decision_mark, allowed=allowed,
                        single_hit=allowed & g.gt(2*cost), joint_hit=allowed & plans.enter_raw)


def count_opportunities(sym, frame, events):
    """Start with every payment including zero-hit cycles. Attach outcomes after screening."""
    grid = frame.groupby("target").size().rename("checks").to_frame()
    if not grid.checks.eq(479).all():
        raise ValueError("Incomplete decision calendar")
    grid["valid"] = frame.one_payment_g.notna().groupby(frame.target).sum()
    result, first = [], []
    for strategy in ("single", "joint"):
        data = frame.loc[frame[f"{strategy}_hit"]]
        hits = data.groupby("target").size()
        hourly = data.loc[data.index.minute == 0].groupby("target").size()
        result.append(grid.assign(
            symbol=sym, strategy=strategy, minutes=hits.reindex(grid.index, fill_value=0),
            hours=hourly.reindex(grid.index, fill_value=0)).reset_index())
        selected = data.drop_duplicates("target").copy()
        if selected.empty:
            continue
        if strategy == "single":
            selected["g"] = selected.one_payment_g
            selected["horizon"] = 8
        signal = selected[["decision_ts", "target", "decision_spot", "decision_perp", "decision_mark",
                           "horizon", "rate", "g", "one_way"]].copy()
        signal["qty"] = 2e6 / signal.decision_perp
        # Outcomes of a fixed unit kept throughout the proposed horizon, for
        # diagnosis only. Do not feed a realized rate back into the rules.
        actual = events.set_index("bar_time").fundingRate
        rate_delta = pd.Series(0., index=signal.index)
        for step in range(3):
            eligible = signal.horizon.ge(8*(step+1))
            slot = signal.target + 8*step*HOUR
            observed = actual.reindex(slot).to_numpy()
            signal[f"expected_{step+1}"] = (selected.rate * selected.phi.pow(step)).where(eligible)
            signal[f"observed_{step+1}"] = np.where(eligible, observed, np.nan)
            # Missing scheduled rates invalidate the diagnostic, even if earlier legs are known.
            rate_delta += (observed - signal[f"expected_{step+1}"]).where(eligible, 0.)
        # Change only the rates. Freeze the original plan, basis forecast, prices and costs.
        # This is a counterfactual screen margin per spot dollar, never a realized return.
        signal["observed_rate_only_gap"] = (
            signal.g - 2 * signal.one_way + rate_delta * signal.decision_mark / signal.decision_spot
        )
        first.append(signal.assign(symbol=sym, strategy=strategy).rename_axis("boundary").reset_index())
    return result, first


def scan(directory=DIRECTORY):
    ctx, tier, histories, events, _ = prepare_market()
    fits = monthly_fits(histories, events, FIRST, LAST)
    market = _build_realistic_panels(ctx, tier, "kr_fedwire", True, FIRST, LAST,
                                    use_raw_funding_events=True)
    token, wire = ctx["token_h"].loc[FIRST:LAST], ctx["wire"].loc[FIRST:LAST]
    coverage, first, sources = [], [], []
    for sym in SYMBOLS:
        print("Scanning", sym, flush=True)
        p = market[sym]
        viable = tier["feasible_schedules"]["kr_fedwire"][sym]
        coeff = fits[fits.symbol == sym]
        premium, receipts = premium_minutes(sym, FIRST, LAST)
        sources.extend(receipts)
        # Rebuild the old hourly path solely to recover its order sizes for validation.
        rule = settlement_rule(p, premium_forecast(premium, watch=True), token, "premium", watch=True)
        apply_signals(p, holding_plans(rule, p, token, coeff), viable)
        warm = minute_market(sym, FIRST - pd.offsets.MonthBegin(), sources).iloc[-60:]
        for month in pd.date_range(FIRST, LAST, freq="MS"):
            bars = minute_market(sym, month, sources)
            frame = scan_month(pd.concat([warm, bars]), premium.loc[bars.index], events[sym],
                               p, token, wire, viable, coeff, STOP)
            paired, candidates = count_opportunities(sym, frame, events[sym])
            coverage.extend(paired)
            first.extend(candidates)
            warm = bars.iloc[-60:]
    book, orders = replay(market, token, wire)
    orders = orders[orders.kind.isin(["enter", "exit"])].copy()
    orders = orders.rename(columns={"decision_ts": "legacy_decision_ts", "fill_ts": "legacy_fill_ts"})
    for key in ("qty", "short_before", "short_target"):
        orders[key] *= 1e7  # ledger units per dollar of original NAV to base asset
    orders["probe_ts"] = orders.legacy_fill_ts + PUBLICATION
    # Original modeled cost excluding exchange fees. The order quantity is
    # the prior ledger's actual simulated size, distinct from the $2M screen.
    for i, order in orders.iterrows():
        state = market[order.symbol].loc[order.legacy_fill_ts]
        impact = .7 * state.vol_1h_prev * np.sqrt(order.qty * order.perp_price / state.qvol_prev)
        orders.at[i, "legacy_impact_bp"] = 1e4 * (
            .00005 + .5 * impact + (.00005 + impact) * order.perp_price / order.spot_price)
    orders["strategy"] = "legacy_" + orders.kind
    tables = dict(cycles=pd.concat(coverage, ignore_index=True),
                  first=pd.concat(first, ignore_index=True) if first else pd.DataFrame(),
                  hourly_orders=orders, sources=pd.DataFrame(sources),
                  legacy_nav=book.nav.rename_axis("hour_utc").reset_index())
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(directory / f"{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    tables = scan()
    print(tables["cycles"].groupby("strategy").agg(
        total=("target","size"), hourly=("hours",lambda x: x.gt(0).sum()),
        minute=("minutes",lambda x: x.gt(0).sum())))
