"""Daily pooled direct forecasts for a unit spot long and an equal-size perpetual short.

All flows and fees are fractions of the spot price at decision time. Realized
targets describe an uninterrupted unit holding, never the managed account.
"""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

DAY = timedelta(days=1)
FEATURES = ["prior_funding", "basis"]
TARGETS = ["funding_24h", "convergence_24h"]
CUSTODY_H = float(np.expm1(np.log1p(0.0025) / 8760))


def daily_observations(history: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Use the prior close for features, and two *future* opens only for labels."""
    h = history.set_index("time")
    if h.empty or not h.index.equals(pd.date_range(h.index[0], h.index[-1], freq="h")):
        raise ValueError("Incomplete hourly market clock")
    slots = h.index[h.index.hour == 15]
    hours = pd.to_datetime(events.fundingTime_ms, unit="ms", utc=True).dt.floor("h")
    relevant = hours.between(h.index[0], h.index[-1])
    actual = pd.DatetimeIndex(hours[relevant])
    expected = h.index[h.has_funding.astype(bool)]
    if not actual.equals(expected) or (actual.hour == 15).any():
        raise ValueError("Missing, duplicate or ambiguous boundary settlement")
    rates = h.fr.loc[actual]
    if not np.isfinite(rates).all() or not np.allclose(
        rates, events.loc[relevant, "fundingRate"], rtol=0, atol=1e-14
    ):
        raise ValueError("Funding rates do not match the raw settlements")
    if not np.allclose(h.funding_mark.loc[actual], events.loc[relevant, "funding_mark_price"],
                       equal_nan=True, rtol=1e-12, atol=0):
        raise ValueError("Funding marks do not match the raw settlements")
    mark = h.funding_mark.fillna(h.M_open).fillna(h.F_open).loc[actual]
    if not np.isfinite(mark).all() or (mark <= 0).any():
        raise ValueError("Invalid funding mark")
    # [t-24h, t) contains the actual number of events, including short-interval SOL.
    cash = (rates * mark).reindex(h.index, fill_value=0.0)
    settled = cash.rolling(24).sum().shift().loc[slots]
    tradable = ~(h.spot_missing | h.perp_missing)
    spot = h.S_close.where(tradable).shift().loc[slots]
    premium = h.F_close.shift().loc[slots] - spot
    opening = (h.F_open - h.S_open).where(tradable).loc[slots]
    return pd.DataFrame({
        "prior_funding": settled / spot,
        "basis": premium / spot,
        "funding_24h": settled.shift(-1) / spot,
        "convergence_24h": (opening - opening.shift(-1)) / spot,
    }, index=slots)


def walk_forward(observations: pd.DataFrame, first: pd.Timestamp) -> pd.DataFrame:
    """Fit one shared two-output OLS each day; never train on today's opening price."""
    data = observations.sort_index(kind="stable")
    x = np.column_stack([np.ones(len(data)), data[FEATURES].to_numpy()])
    y = data[TARGETS].to_numpy()
    good_x = np.isfinite(x).all(axis=1)
    good_train = good_x & np.isfinite(y).all(axis=1)
    predicted = np.full_like(y, np.nan, dtype=float)
    sizes = np.zeros(len(data), dtype=int)
    # A label for day d needs the opening prices at d + 24h, not available at t-1ms
    # when d = t-24h. searchsorted(left) excludes the entire day across all symbols.
    for slot, group in data.groupby(level=0, sort=False).indices.items():
        if slot < first:
            continue
        end = data.index.searchsorted(slot - DAY, side="left")
        train = np.flatnonzero(good_train[:end])
        beta, _, rank, _ = np.linalg.lstsq(x[train], y[train], rcond=None)
        if rank != x.shape[1]:
            raise ValueError("Insufficient independent regressors")
        valid = group[good_x[group]]
        predicted[valid] = x[valid] @ beta
        sizes[group] = len(train)
    out = data.assign(pred_funding=predicted[:, 0], pred_convergence=predicted[:, 1], n_fit=sizes)
    out["decision_ts"] = out.index - timedelta(milliseconds=1)
    out["last_allowed_label_open"] = out.index - DAY
    return out.loc[first:]


def trade_costs(p: pd.DataFrame, token_h: pd.Series, hours: int) -> tuple[pd.Series, pd.Series]:
    """Opportunity cost over the decision interval and one-way execution cost per spot dollar."""
    s, f, m = p.decision_spot, p.decision_perp, p.decision_mark
    # Same unit margin as the common-capital planner, including the locked haircut.
    posted = (m / p.leverage + m - f).clip(lower=0) / 0.98
    r = token_h.loc[p.index]
    passive = np.expm1(hours * np.log1p(r))
    net = np.expm1(hours * np.log1p(r - CUSTODY_H))
    opportunity = passive + posted / s * (passive - net)
    # 2M is the ex ante reference perp notional. Actual costs depend on filled size.
    impact = 0.7 * p.vol_1h_prev * np.sqrt(2e6 / p.qvol_prev.clip(lower=1))
    one_way = p.spot_fee + 0.00005 + 0.5 * impact + (p.perp_fee + 0.00005 + impact) * f / s
    return opportunity, one_way


def net_rule(day: pd.DataFrame, market: pd.DataFrame, token_h: pd.Series) -> pd.DataFrame:
    """Screen with common OES economics; the ledger independently prices each fill."""
    opportunity, one_way = trade_costs(market.loc[day.index], token_h, hours=24)
    valid = day[FEATURES].notna().all(axis=1)
    if not np.isfinite((one_way + opportunity)[valid]).all() or (one_way[valid] <= 0).any():
        raise ValueError("Invalid cost or opportunity rate")
    g = (day.pred_funding + day.pred_convergence - opportunity).where(valid)
    # Closing now and closing in a day incur the same estimated exit cost.
    return day.assign(opportunity=opportunity, one_way=one_way, g=g,
                      enter_raw=g.gt(2 * one_way), exit_raw=g.le(0))


def apply_rule(panel: pd.DataFrame, daily: pd.DataFrame, feasible: pd.Series) -> None:
    """Replace the daily signal only. Risk exits remain hourly."""
    if not daily.index.equals(panel.index[panel.index.hour == 15]):
        raise ValueError("Decision calendar mismatch")
    apply_signals(panel, daily, feasible)


def apply_signals(panel: pd.DataFrame, decisions: pd.DataFrame, feasible: pd.Series) -> None:
    """Keep the hourly solvency constraint independent of the decision calendar."""
    allowed = feasible.loc[panel.index]
    panel["enter_raw"] = decisions.enter_raw.reindex(panel.index, fill_value=False)
    panel["exit_raw"] = decisions.exit_raw.reindex(panel.index, fill_value=False)
    panel["enter"] = panel.enter_raw & allowed
    panel["exit"] = panel.exit_raw | ~allowed
