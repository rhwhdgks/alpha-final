"""Monthly fits for the hourly scan. Use only the 180 days before the decision month."""
from datetime import timedelta

import numpy as np
import pandas as pd

from finda_perp.experiments.btc_funding_forecast import fit_dar_pairs
from finda_perp.strategies.settlement_carry import HORIZONS

LOOKBACK = timedelta(days=180)


def dar_month(raw, month):
    """Discard missing/short cycles before taking adjacent pairs, without bridging gaps."""
    start = month - LOOKBACK
    actual = pd.to_datetime(raw.fundingTime_ms, unit="ms", utc=True)
    if not actual.is_monotonic_increasing or actual.hasnans:
        raise ValueError("Expected ordered raw funding timestamps")
    # A rate pays for the interval ending at its timestamp. Check its own
    # predecessor, including the last timestamp before the training window.
    # A few milliseconds of posting delay do not change the scheduled hour.
    eight_hours = actual.dt.floor("h").diff().eq(timedelta(hours=8))
    valid = actual.ge(start) & actual.lt(month)
    stamps = actual[valid]
    rates = pd.Series(raw.fundingRate[valid].to_numpy(dtype=float), index=stamps)
    # A group must have exactly one event, in the first hour of the scheduled slot.
    by_cycle = rates.groupby(rates.index.floor("8h"))
    standard = stamps.dt.hour.mod(8).eq(0) & eight_hours[valid]
    clean = by_cycle.first().where(by_cycle.size().eq(1) & standard.groupby(stamps.dt.floor("8h")).all())
    grid = pd.date_range(start, month, freq="8h", inclusive="left")
    values = clean.reindex(grid).to_numpy() * 1e4
    use = np.isfinite(values[:-1]) & np.isfinite(values[1:])
    phi, omega, alpha = fit_dar_pairs(values[:-1][use], values[1:][use])
    if not np.isfinite([phi, omega, alpha]).all():
        raise ValueError("Nonfinite DAR coefficients")
    return dict(phi=phi, omega=omega, alpha=alpha, pairs=int(use.sum()), last_event=stamps.max())


def basis_month(histories, month):
    """Direct forecasts of open-to-open convergence per dollar at the preceding close."""
    grid = pd.date_range(month - LOOKBACK, month, freq="h", inclusive="left")
    data = []
    for h in histories.values():
        frame = h.loc[grid]
        if not frame.index.equals(grid):
            raise ValueError("Expected a full 180-day price clock")
        ok = ~(frame.spot_missing | frame.perp_missing)
        spot = frame.S_close.where(ok).shift()
        gap = (frame.F_open - frame.S_open).where(ok)
        data.append(pd.DataFrame({
            "lag": (frame.F_close - frame.S_close).where(ok).shift() / spot,
            **{k: (gap - gap.shift(-k)) / spot for k in HORIZONS},
        }))
    obs = pd.concat(data, ignore_index=True)
    fit = {}
    for k in HORIZONS:
        rows = obs[["lag", k]].dropna()
        x = np.column_stack([np.ones(len(rows)), rows.lag])
        coef, _, rank, _ = np.linalg.lstsq(x, rows[k].to_numpy(), rcond=None)
        if len(rows) <= 2 or rank != 2 or not np.isfinite(coef).all():
            raise ValueError("Insufficient independent basis observations")
        fit.update({f"intercept_{k}": coef[0], f"slope_{k}": coef[1], f"n_{k}": len(rows)})
    return fit


def monthly_fits(histories, events, first, last):
    markets = {s: h.set_index("time") for s, h in histories.items()}
    rows = []
    for month in pd.date_range(first, last, freq="MS"):
        basis = basis_month(markets, month)
        cutoff = month - timedelta(milliseconds=1)
        for sym, raw in events.items():
            rows.append(dict(month=month, symbol=sym, fit_cutoff=cutoff,
                             **dar_month(raw, month), **basis))
    return pd.DataFrame(rows)
