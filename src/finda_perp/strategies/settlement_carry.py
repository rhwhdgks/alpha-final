"""One USD-M funding forecast per standard 8h settlement, traded one hour ahead."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from finda_perp.strategies.net_carry import trade_costs

HOUR = timedelta(hours=1)
OBSERVED_MINUTES = 420
# A minute close proxies samples 1..12, 13..24, ... within this funding cycle.
WEIGHTS = np.arange(1, 12 * OBSERVED_MINUTES + 1, dtype=float).reshape(-1, 12).sum(axis=1)


def premium_forecast(minutes: pd.Series) -> pd.DataFrame:
    """Use only the first seven hours. Assume the last hour has the same weighted mean."""
    if minutes.empty or minutes.index[0] != minutes.index[0].floor("8h"):
        raise ValueError("Expected a UTC funding boundary")
    if len(minutes) % 480 or not minutes.index.equals(
        pd.date_range(minutes.index[0], periods=len(minutes), freq="min", tz="UTC")
    ):
        raise ValueError("Expected a continuous minute calendar with explicit gaps")
    chunks = minutes.to_numpy(dtype=float).reshape(-1, 480)[:, :OBSERVED_MINUTES]
    complete = np.isfinite(chunks).all(axis=1)
    premium = np.full(len(chunks), np.nan)
    premium[complete] = chunks[complete] @ WEIGHTS / WEIGHTS.sum()
    rate = premium + np.clip(0.0001 - premium, -0.0005, 0.0005)
    fills = minutes.index[::480] + 7 * HOUR
    # Close labels (not measured network receipt times).
    available = minutes.index[OBSERVED_MINUTES-1::480] + timedelta(minutes=1, milliseconds=-1)
    return pd.DataFrame(dict(premium=premium, predicted_rate=rate, complete=complete,
                             available_at=available), index=fills)


def settlement_rule(panel: pd.DataFrame, forecasts: pd.DataFrame,
                    token_h: pd.Series, model: str) -> pd.DataFrame:
    """Do not look up whether the target settled until after both signals are final."""
    if model not in ("premium", "last"):
        raise ValueError("Unknown funding forecast")
    index = panel.index
    fills = index[(index.hour % 8 == 7) & (index + HOUR <= index[-1])]
    f = forecasts.loc[fills].copy()
    p = panel.loc[fills]
    if not ((f.available_at <= p.decision_ts) & (p.decision_ts < fills)).all():
        raise ValueError("Unavailable premium or noncausal fill")
    # At each cutoff, only the 7 completed hours from the cycle start are observable.
    # In particular, no future SOL funding frequency or realized rate gates the trade.
    events = panel.funding_events
    starts = events.loc[fills - 7 * HOUR]
    if not events.map(len).le(1).all():
        raise ValueError("Multiple settlements in one hour")
    count = events.map(len).rolling(7).sum().shift(1).loc[fills]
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
        decision_ts=p.decision_ts, target=fills + HOUR, regular=regular,
        valid_price=prior_prices, last_rate=last, rate=rate, opportunity=opportunity,
        one_way=cost, g=g, enter_raw=g.gt(2 * cost), exit_raw=(~valid) | g.le(0),
    )


def realized_rates(decisions: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Evaluation only. An unexpected extra payment is still booked by the raw ledger."""
    ticks = panel.funding_events.loc[decisions.target]
    return pd.Series([x[0][1] if x else np.nan for x in ticks], index=decisions.index)
