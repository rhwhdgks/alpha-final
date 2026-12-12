"""Forecast each standard Binance USD-M funding payment and replay the common ledger."""
from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_conference_validation import _build_realistic_panels
from finda_perp.experiments.crypto_dynamic_collateral import OUT, START, SYMBOLS
from finda_perp.experiments.crypto_net_carry import WINDOWS, combine_windows, compare_window, prepare_market
from finda_perp.experiments.funding_premium import premium_minutes
from finda_perp.strategies.net_carry import apply_signals
from finda_perp.strategies.settlement_carry import premium_forecast, realized_rates, settlement_rule

DIRECTORY = OUT.parent / "crypto_settlement_carry"


def audit_payments(rule, panel):
    """Post-signal diagnostics. Never pass realized payments back to the strategy."""
    p = panel.loc[rule.index]
    ticks = panel.funding_events.loc[rule.target]
    offsets = pd.Series([x[0][0] if x else np.nan for x in ticks], index=rule.index)
    actual = realized_rates(rule, panel)
    settled = rule.target + pd.to_timedelta(offsets, unit="ms")
    if not (settled.dropna().index < settled.dropna()).all():
        raise ValueError("Target payment must follow simulated fill")
    # Change only the funding rate. Keep decision mark, costs and opportunity rate fixed.
    diagnostic = actual * p.decision_mark / p.decision_spot - rule.opportunity - 2 * rule.one_way
    fees = p.spot_fee + p.perp_fee * p.decision_perp / p.decision_spot
    floor = 0.00005 * (1 + p.decision_perp / p.decision_spot)
    return rule.assign(actual_rate=actual, settled_at=settled, offset_ms=offsets,
                       round_trip_fees=2 * fees, round_trip_floor=2 * (fees + floor),
                       hindsight_gap=diagnostic.where(rule.g.notna()))


def cost_screen(predictions):
    rows = []
    for window, group in predictions.groupby("window", sort=False):
        v = group.dropna(subset=["g", "actual_rate"])
        net = v.g - 2 * v.one_way
        rows.append(dict(
            window=window, n=len(v), positive=int(v.g.gt(0).sum()),
            above_fees=int(v.g.gt(v.round_trip_fees).sum()),
            above_floor=int(v.g.gt(v.round_trip_floor).sum()),
            above_full_cost=int(net.gt(0).sum()), best_gap_bp=net.max() * 1e4,
            hindsight_above_cost=int(v.hindsight_gap.gt(0).sum()),
            best_hindsight_gap_bp=v.hindsight_gap.max() * 1e4,
        ))
    return pd.DataFrame(rows)


def score(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare decimals per settlement on exactly the same timestamp/asset pairs."""
    rows = []
    for window, group in predictions.groupby("window", sort=False):
        for sym, frame in [("all", group), *group.groupby("symbol")]:
            ok = frame[["rate", "last_rate", "actual_rate"]].notna().all(axis=1)
            for col, model in (("rate", "premium"), ("last_rate", "last")):
                diff = (frame.loc[ok, col] - frame.loc[ok, "actual_rate"]) * 1e4
                rows.append(dict(window=window, symbol=sym, model=model, slots=len(frame),
                                 incomplete=int((~frame.complete).sum()),
                                 irregular=int((~frame.regular).sum()),
                                 missing_targets=int(frame.actual_rate.isna().sum()),
                                 n=len(diff), mae_bp=diff.abs().mean(),
                                 rmse_bp=np.sqrt((diff**2).mean())))
    return pd.DataFrame(rows)


def run(directory=DIRECTORY):
    ctx, tier, histories, _, market_sources = prepare_market()
    forecasts, receipts = {}, []
    for sym in SYMBOLS:
        minutes, sources = premium_minutes(sym, START, ctx["clock"][-1])
        forecasts[sym] = premium_forecast(minutes)
        receipts.extend(sources)
    runs, recorded, coverage = [], [], []
    for window, start, end in WINDOWS:
        token, wire = ctx["token_h"].loc[start:end], ctx["wire"].loc[start:end]
        market = _build_realistic_panels(
            ctx, tier, "kr_fedwire", True, start, end, use_raw_funding_events=True)
        alternative = {sym: panel.copy() for sym, panel in market.items()}
        for sym, p in market.items():
            feasible = tier["feasible_schedules"]["kr_fedwire"][sym]
            rule = settlement_rule(p, forecasts[sym], token, "premium")
            last = settlement_rule(p, forecasts[sym], token, "last")
            apply_signals(p, rule, feasible)
            apply_signals(alternative[sym], last, feasible)
            # Score only after the two executable paths are fixed.
            recorded.append(audit_payments(rule, p).assign(
                symbol=sym, window=window,
                feasible=feasible.loc[rule.index], wire_open=wire.loc[rule.index],
                last_enter_raw=last.enter_raw,
            ).rename_axis("fill_ts").reset_index())
            event_hours = p.index[p.funding_events.map(len).gt(0)]
            offsets = p.funding_events.loc[event_hours].map(lambda ticks: ticks[0][0])
            coverage.append(dict(window=window, symbol=sym, actual_events=len(event_hours),
                                 first_hour=int(start in event_hours),
                                 off_cycle=int((event_hours.hour % 8 != 0).sum()),
                                 delayed_ms_count=int(offsets.gt(0).sum()),
                                 max_offset_ms=offsets.max(),
                                 standard_slots=len(rule), raw_entries=int(rule.enter_raw.sum()),
                                 allowed_entries=int(p.enter.sum()),
                                 wire_open_entries=int((p.enter & wire).sum())))
        runs.append(compare_window(window, token, wire, histories, market, alternative, "premium", "last"))
    tables = combine_windows(runs)
    forecasts = pd.concat(recorded, ignore_index=True)
    tables.update(predictions=forecasts, errors=score(forecasts), coverage=pd.DataFrame(coverage),
                  cost_screen=cost_screen(forecasts),
                  premium_sources=pd.DataFrame(receipts), market_sources=market_sources)
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(directory / f"{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    result = run()
    print(result["errors"].query("symbol == 'all'").to_string(index=False))
    for key in ("performance", "paired", "attribution", "decision"):
        print(result[key].to_string(index=False))
