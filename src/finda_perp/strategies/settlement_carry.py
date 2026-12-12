"""Update the next standard USD-M payment from completed premium minutes only."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from finda_perp.strategies.net_carry import trade_costs

HOUR = timedelta(hours=1)
HORIZONS = (8, 16, 24)
OBSERVED_MINUTES = 420
# A minute close proxies samples 1..12, 13..24, ... within this funding cycle.
WEIGHTS = np.arange(1, 12 * OBSERVED_MINUTES + 1, dtype=float).reshape(-1, 12).sum(axis=1)


def premium_forecast(minutes: pd.Series, *, watch: bool = False) -> pd.DataFrame:
    """Assume the remaining samples have the weighted mean observed so far."""
    if minutes.empty or minutes.index[0] != minutes.index[0].floor("8h"):
        raise ValueError("Expected a UTC funding boundary")
    if len(minutes) % 480 or not minutes.index.equals(
        pd.date_range(minutes.index[0], periods=len(minutes), freq="min", tz="UTC")
    ):
        raise ValueError("Expected a continuous minute calendar with explicit gaps")
    chunks = minutes.to_numpy(dtype=float).reshape(-1, 480)
    updates = []
    for elapsed in (range(1, 8) if watch else (7,)):
        n = elapsed * 60
        prefix = chunks[:, :n]
        complete = np.isfinite(prefix).all(axis=1)
        premium = np.full(len(chunks), np.nan)
        premium[complete] = prefix[complete] @ WEIGHTS[:n] / WEIGHTS[:n].sum()
        rate = premium + np.clip(0.0001 - premium, -0.0005, 0.0005)
        fills = minutes.index[::480] + elapsed * HOUR
        # Close labels (not measured network receipt times).
        available = minutes.index[n-1::480] + timedelta(minutes=1, milliseconds=-1)
        updates.append(pd.DataFrame(dict(premium=premium, predicted_rate=rate, complete=complete,
                                         available_at=available), index=fills))
    return pd.concat(updates).sort_index()


def settlement_rule(panel: pd.DataFrame, forecasts: pd.DataFrame,
                    token_h: pd.Series, model: str, *, watch: bool = False) -> pd.DataFrame:
    """Do not look up whether the target settled until after both signals are final."""
    if model not in ("premium", "last"):
        raise ValueError("Unknown funding forecast")
    index = panel.index
    scan = index.hour % 8 > 0 if watch else index.hour % 8 == 7
    fills = index[scan & (index.floor("8h") + 8 * HOUR <= index[-1])]
    cycles = fills.floor("8h")
    f = forecasts.loc[fills].copy()
    p = panel.loc[fills]
    if not ((f.available_at <= p.decision_ts) & (p.decision_ts < fills)).all():
        raise ValueError("Unavailable premium or noncausal fill")
    # Count events only in completed hours of this cycle. An extra SOL payment
    # at the open or later cannot cancel a decision already made.
    events = panel.funding_events
    starts = events.loc[cycles]
    if not events.map(len).le(1).all():
        raise ValueError("Multiple settlements in one hour")
    count = events.map(len).groupby(index.floor("8h")).cumsum().shift(1).loc[fills]
    regular = starts.map(len).eq(1).to_numpy() & count.eq(1)
    last = pd.Series([x[0][1] if x else np.nan for x in starts], index=fills)
    valid = f.complete & regular
    prior_prices = panel.terminal_close_valid.shift(1).loc[fills].astype(bool)
    # The two models trade on common support. Rates are decimals per *one* payment.
    rate = (f.predicted_rate if model == "premium" else last).where(valid)
    opportunity, cost = trade_costs(p, token_h, hours=8)
    if not np.isfinite((opportunity + cost)[prior_prices]).all() or (cost[prior_prices] <= 0).any():
        raise ValueError("Invalid settlement costs")
    g = (rate * p.decision_mark / p.decision_spot - opportunity).where(prior_prices)
    return f.assign(
        decision_ts=p.decision_ts, target=cycles + 8 * HOUR, regular=regular,
        valid_price=prior_prices, last_rate=last, rate=rate, opportunity=opportunity,
        one_way=cost, g=g, enter_raw=g.gt(2 * cost), exit_raw=(~valid) | g.le(0),
    )


def realized_rates(decisions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Evaluation only. An unexpected extra payment is still booked by the raw ledger."""
    ticks = panel.funding_events.loc[decisions.target]
    return pd.Series([x[0][1] if x else np.nan for x in ticks], index=decisions.index)


def holding_plans(rule, panel, token_h, fits, *, window_end=None):
    """Value alternative exits at decision time; never optimize over realized returns."""
    if window_end is None:
        window_end = panel.index[-1]
    p = panel.loc[rule.index]
    coeff = fits.set_index("month").reindex(rule.index, method="ffill")
    if not ((coeff.last_event <= coeff.fit_cutoff) & (coeff.fit_cutoff <= p.decision_ts)
            & ((coeff.fit_cutoff + timedelta(milliseconds=1)).dt.month == rule.index.month)
            & ((coeff.fit_cutoff + timedelta(milliseconds=1)).dt.year == rule.index.year)).all():
        raise ValueError("Stale or unavailable monthly fit")
    phi = coeff.phi
    basis = ((p.decision_perp - p.decision_spot) / p.decision_spot).where(rule.valid_price)
    out = rule.assign(phi=phi, dar_rate=(phi * rule.last_rate).where(rule.rate.notna()),
                      fit_cutoff=coeff.fit_cutoff, basis=basis)
    cumulative = pd.Series(0., index=p.index)
    values = {}
    for j, k in enumerate(HORIZONS):
        eligible = (p.index + k * HOUR <= window_end) & rule.g.notna()
        opportunity, _ = trade_costs(p, token_h, hours=k)
        # First predictor replaces, rather than adds to, the DAR one-step estimate.
        cumulative += rule.rate * phi.pow(j)
        funding = cumulative * p.decision_mark / p.decision_spot
        convergence = coeff[f"intercept_{k}"] + coeff[f"slope_{k}"] * basis
        values[k] = (funding + convergence - opportunity).where(eligible)
        if not np.isfinite(values[k][eligible]).all():
            raise ValueError("Nonfinite expected holding value")
        out[f"funding_{k}h"] = funding.where(eligible)
        out[f"convergence_{k}h"] = convergence.where(eligible)
        out[f"opportunity_{k}h"] = opportunity.where(eligible)
        out[f"g_{k}h"] = values[k]
    table = pd.DataFrame(values)
    g = table.max(axis=1)
    best = table.fillna(-np.inf).idxmax(axis=1).where(g.notna())
    # Once even the shortest plan would cross the sample boundary, leave
    # existing holdings to the independent risk controls and terminal close.
    can_plan = p.index + min(HORIZONS) * HOUR <= window_end
    return out.rename(columns={"opportunity": "one_payment_opportunity",
                               "g": "one_payment_g"}).assign(
        horizon=best, g=g, enter_raw=g.gt(2 * rule.one_way),
        exit_raw=can_plan & (~rule.regular | ~rule.complete | g.le(0)))
