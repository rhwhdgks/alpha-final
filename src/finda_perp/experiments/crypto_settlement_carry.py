"""Forecast each standard Binance USD-M funding payment and replay the common ledger."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_conference_validation import _build_realistic_panels
from finda_perp.experiments.crypto_dynamic_collateral import OUT, START, SYMBOLS
from finda_perp.experiments.crypto_net_carry import WINDOWS, combine_windows, compare_window, prepare_market
from finda_perp.experiments.funding_premium import premium_minutes
from finda_perp.experiments.settlement_calibration import monthly_fits
from finda_perp.strategies.net_carry import apply_signals
from finda_perp.strategies.settlement_carry import (
    HORIZONS, HOUR, holding_plans, premium_forecast, realized_rates, settlement_rule,
)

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
    fees = p.spot_fee + p.perp_fee * p.decision_perp / p.decision_spot
    floor = 0.00005 * (1 + p.decision_perp / p.decision_spot)
    out = rule.assign(actual_rate=actual, settled_at=settled, offset_ms=offsets,
                      round_trip_fees=2 * fees, round_trip_floor=2 * (fees + floor))
    if "horizon" not in rule:
        # Only for the one-payment screen, with ex ante mark, costs and rates held fixed.
        gap = actual * p.decision_mark / p.decision_spot - rule.opportunity - 2 * rule.one_way
        out["hindsight_gap"] = gap.where(rule.g.notna())
    return out


def cost_screen(predictions):
    rows = []
    for window, group in predictions.groupby("window", sort=False):
        v = group.dropna(subset=["g"])
        net = v.g - 2 * v.one_way
        hits = v[net.gt(0)]
        hindsight = {}
        if "hindsight_gap" in v:
            hindsight = dict(hindsight_n=v.hindsight_gap.count(),
                             hindsight_above_cost=int(v.hindsight_gap.gt(0).sum()),
                             best_hindsight_gap_bp=v.hindsight_gap.max() * 1e4)
        rows.append(dict(
            window=window, n=len(v), positive=int(v.g.gt(0).sum()),
            above_fees=int(v.g.gt(v.round_trip_fees).sum()),
            above_floor=int(v.g.gt(v.round_trip_floor).sum()),
            above_full_cost=int(net.gt(0).sum()), best_gap_bp=net.max() * 1e4,
            unique_targets=len(v.drop_duplicates(["symbol", "target"])),
            unique_hits=len(hits.drop_duplicates(["symbol", "target"])), **hindsight,
        ))
    return pd.DataFrame(rows)


def score(predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare decimals per settlement on exactly the same timestamp/asset pairs."""
    rows = []
    for window, group in predictions.groupby("window", sort=False):
        for sym, frame in [("all", group), *group.groupby("symbol")]:
            ok = frame[["rate", "last_rate", "actual_rate"]].notna().all(axis=1)
            models = [("rate", "premium"), ("last_rate", "last")]
            if "dar_rate" in frame:
                models.append(("dar_rate", "dar"))
                ok &= frame.dar_rate.notna()
            for col, model in models:
                diff = (frame.loc[ok, col] - frame.loc[ok, "actual_rate"]) * 1e4
                rows.append(dict(window=window, symbol=sym, model=model, slots=len(frame),
                                 incomplete=int((~frame.complete).sum()),
                                 irregular=int((~frame.regular).sum()),
                                 missing_targets=int(frame.actual_rate.isna().sum()),
                                 n=len(diff), mae_bp=diff.abs().mean(),
                                 rmse_bp=np.sqrt((diff**2).mean())))
    return pd.DataFrame(rows)


def entry_targets(holdings, forecasts, windows=WINDOWS):
    """Did a new position last until its first intended settlement? Partial cuts keep it open."""
    columns = ["window", "symbol", "fill_ts", "target", "settled_at", "actual_rate", "lead_h"]
    if "horizon" in forecasts:
        columns.extend(["horizon", "last_horizon"])
    opens = forecasts[columns].rename(columns={"fill_ts": "opened"})
    episodes = holdings.merge(opens, on=["window", "symbol", "opened"], how="left", validate="m:1")
    if episodes.target.isna().any():
        raise ValueError("Entry not linked to a forecast")
    # For zero-offset payments the ledger books before same-hour regular exits.
    active = episodes.closed.ge(episodes.settled_at).astype("boolean")
    ambiguous = episodes.closed.eq(episodes.target) & episodes.reason.eq("liquidation")
    episodes["at_payment"] = active.mask(episodes.settled_at.isna() | ambiguous)
    if "horizon" in forecasts:
        episodes["horizon"] = episodes.horizon.where(episodes.policy.ne("last"), episodes.pop("last_horizon"))
        # At the first scan with no admissible plan left, before that hour's fills.
        until = {}
        for w, _, end in windows:
            first = end - (min(HORIZONS) - 1) * HOUR
            until[w] = first + HOUR if first.hour % 8 == 0 else first
        boundary = episodes.window.map(until)
        episodes["at_plan_expiry"] = episodes.opened.lt(boundary) & episodes.closed.ge(boundary)
    return episodes


def audit_entry_plans(episodes, forecasts, histories):
    """Post hoc unit holdings at the proposed horizon, independent of actual resizing."""
    indexed = {s: h.set_index("time") for s, h in histories.items()}
    primary = episodes.loc[episodes.policy.eq("joint")]
    chosen = forecasts.set_index(["symbol", "fill_ts"])
    rows = []
    for entry in primary.itertuples():
        h = indexed[entry.symbol]
        t = entry.opened
        k = int(entry.horizon)
        d = chosen.loc[(entry.symbol, t)]
        end = t + k * HOUR
        # Neither endpoint is a standard funding hour. Do not impute a fill
        # on a missing open or assume ordering for off-cycle boundary events.
        ends = h.loc[[t, end]]
        valid = not ends[["spot_missing", "perp_missing", "has_funding"]].any().any()
        flows = h.loc[t:end]
        events = flows[flows.has_funding]
        mark = events.funding_mark.fillna(events.M_open).fillna(events.F_open)
        s = h.at[t - HOUR, "S_close"]
        gap = ends.F_open - ends.S_open
        rows.append(dict(
            window=entry.window, symbol=entry.symbol, opened=t, horizon=k,
            planned_funding=d[f"funding_{k}h"], planned_convergence=d[f"convergence_{k}h"],
            opportunity=d[f"opportunity_{k}h"], round_trip=2*d.one_way,
            unit_funding=(events.fr @ mark) / s if valid else np.nan,
            unit_convergence=(gap.iloc[0] - gap.iloc[1]) / s if valid else np.nan,
            exited_early=entry.closed < end,
        ))
    return pd.DataFrame(rows)


def run(directory=None, *, mode="fixed"):
    if mode not in ("fixed", "watch", "joint"):
        raise ValueError("Unknown decision mode")
    watch, joint = mode != "fixed", mode == "joint"
    if directory is None:
        directory = OUT.parent / f"crypto_settlement_{mode}" if watch else DIRECTORY
    ctx, tier, histories, events, market_sources = prepare_market()
    if joint:
        fits = monthly_fits(histories, events, START, ctx["clock"][-1])
    forecasts, receipts = {}, []
    for sym in SYMBOLS:
        minutes, sources = premium_minutes(sym, START, ctx["clock"][-1])
        forecasts[sym] = premium_forecast(minutes, watch=watch)
        receipts.extend(sources)
    runs, recorded, coverage = [], [], []
    for window, start, end in WINDOWS:
        token, wire = ctx["token_h"].loc[start:end], ctx["wire"].loc[start:end]
        market = _build_realistic_panels(
            ctx, tier, "kr_fedwire", True, start, end, use_raw_funding_events=True)
        alternative = {sym: panel.copy() for sym, panel in market.items()}
        for sym, p in market.items():
            feasible = tier["feasible_schedules"]["kr_fedwire"][sym]
            rule = settlement_rule(p, forecasts[sym], token, "premium", watch=watch)
            last = settlement_rule(p, forecasts[sym], token, "last", watch=watch)
            if joint:
                coeff = fits[fits.symbol == sym]
                rule = holding_plans(rule, p, token, coeff)
                last = holding_plans(last, p, token, coeff)
            apply_signals(p, rule, feasible)
            apply_signals(alternative[sym], last, feasible)
            # Score only after the two executable paths are fixed.
            record = audit_payments(rule, p).assign(
                symbol=sym, window=window,
                feasible=feasible.loc[rule.index], wire_open=wire.loc[rule.index],
                last_enter_raw=last.enter_raw,
            )
            if joint:
                record["last_horizon"] = last.horizon
            recorded.append(record.rename_axis("fill_ts").reset_index())
            event_hours = p.index[p.funding_events.map(len).gt(0)]
            offsets = p.funding_events.loc[event_hours].map(lambda ticks: ticks[0][0])
            coverage.append(dict(window=window, symbol=sym, actual_events=len(event_hours),
                                 first_hour=int(start in event_hours),
                                 off_cycle=int((event_hours.hour % 8 != 0).sum()),
                                 delayed_ms_count=int(offsets.gt(0).sum()),
                                 max_offset_ms=offsets.max(),
                                 standard_slots=rule.target.nunique(), updates=len(rule),
                                 raw_entries=int(rule.enter_raw.sum()),
                                 allowed_entries=int(p.enter.sum()),
                                 wire_open_entries=int((p.enter & wire).sum())))
        primary = "joint" if joint else "premium"
        runs.append(compare_window(window, token, wire, histories, market, alternative, primary, "last"))
    tables = combine_windows(runs)
    forecasts = pd.concat(recorded, ignore_index=True)
    forecasts["lead_h"] = ((forecasts.target - forecasts.fill_ts) / HOUR).astype(int)
    errors = pd.concat([score(frame).assign(lead_h=lead)
                        for lead, frame in forecasts.groupby("lead_h")], ignore_index=True)
    tables.update(predictions=forecasts, errors=errors, coverage=pd.DataFrame(coverage),
                  entry_targets=entry_targets(tables["holdings"], forecasts),
                  cost_screen=cost_screen(forecasts),
                  premium_sources=pd.DataFrame(receipts), market_sources=market_sources)
    if joint:
        tables["monthly_fits"] = fits
        tables["entry_plans"] = audit_entry_plans(tables["entry_targets"], forecasts, histories)
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(directory / f"{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["fixed", "watch", "joint"], default="fixed")
    result = run(mode=parser.parse_args().mode)
    print(result["errors"].query("symbol == 'all'").to_string(index=False))
    for key in ("cost_screen", "performance", "paired", "attribution", "decision"):
        print(result[key].to_string(index=False))
