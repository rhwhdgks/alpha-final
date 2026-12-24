"""Discrete-time 8-hour non-overlapping AR(1) Bellman switching solver for funding carry.

Unlike the 7-day moving-average OU heuristic (whose overlapping average induces
mechanical autocorrelation rho(1) = 20/21 even under i.i.d. rates), this module
fits an expanding-window AR(1) directly to actual non-overlapping 8-hour
settlement funding rates f_t and solves the exact discrete-time average-reward
switching Bellman equation:

    G(x) = h(x) + E[clip(G(x'), -c, c) | x]

where x_t = f_t - r_8h is the 8-hour excess funding rate, h(x) = E[x' | x]
= mu + phi * (x - mu) is the expected next-settlement excess funding earned
when holding a 1-unit short across settlement t+1, and c is the one-way
switching cost per unit notional.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.special import ndtr, roots_legendre


@lru_cache(maxsize=None)
def _gl_rule(n: int):
    return roots_legendre(n)


def expected_cumulative_funding(f_now: float, mu: float, phi: float, horizons: int) -> float:
    """Closed-form E_t[sum_{j=1..H} f_{t+j}] for a stationary AR(1) process."""
    if horizons <= 0:
        return 0.0
    if not np.isfinite([f_now, mu, phi]).all() or abs(phi) >= 1.0:
        raise ValueError("Expected finite stationary AR(1) parameters (|phi| < 1)")
    return float(horizons * mu + (f_now - mu) * phi * (1.0 - phi**horizons) / (1.0 - phi))


def fit_expanding_ar1_monthly(
    timestamps: pd.Series | pd.DatetimeIndex,
    rates: pd.Series | np.ndarray,
    decision_times: pd.DatetimeIndex,
    *,
    min_days: int = 365,
    min_pairs: int = 500,
) -> pd.DataFrame:
    """Causal expanding-window AR(1) refitted at each UTC month start on strictly 8h pairs.

    For any decision time `t`, only settlements strictly before `t` (`ts < t`)
    belonging to the prior completed month boundary are used, guaranteeing zero
    lookahead and matching monthly refit discipline.
    """
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps, utc=True))
    f = np.asarray(rates, dtype=float)
    order = np.argsort(ts)
    ts = ts[order]
    f = f[order]
    dt_h = np.asarray((ts[1:] - ts[:-1]) / pd.Timedelta(hours=1), dtype=float)
    # Require BOTH the interval ending at ts[i-1] (so f[i-1] is an 8h funding rate, not a 2h/4h rate)
    # AND the interval ts[i] - ts[i-1] (so f[i] is an 8h funding rate) to be in [7.9, 8.1] hours.
    dt_prev = np.concatenate([[np.nan], dt_h[:-1]])
    valid_pair = (
        (dt_prev >= 7.9)
        & (dt_prev <= 8.1)
        & (dt_h >= 7.9)
        & (dt_h <= 8.1)
        & np.isfinite(f[:-1])
        & np.isfinite(f[1:])
    )
    pair_x = f[:-1][valid_pair]
    pair_y = f[1:][valid_pair]
    pair_ts = ts[1:][valid_pair]

    # Refit once per UTC calendar month at month open using strictly prior completed pairs.
    dec = pd.DatetimeIndex(decision_times)
    months = dec.tz_convert("UTC").tz_localize(None).to_period("M")
    unique_months = pd.Index(months.unique()).sort_values()
    month_fits: dict[pd.Period, tuple[float, float, float, int]] = {}
    for m in unique_months:
        cutoff = m.start_time.tz_localize("UTC")
        mask = pair_ts < cutoff
        n_obs = int(mask.sum())
        if n_obs < min_pairs or (cutoff - pair_ts[0]) < pd.Timedelta(days=min_days):
            month_fits[m] = (np.nan, np.nan, np.nan, n_obs)
            continue
        x = pair_x[mask]
        y = pair_y[mask]
        xm, ym = float(x.mean()), float(y.mean())
        vx = float(np.dot(x - xm, x - xm))
        if vx <= 0.0:
            month_fits[m] = (np.nan, np.nan, np.nan, n_obs)
            continue
        phi = float(np.dot(x - xm, y - ym) / vx)
        # Bound stationary persistence strictly inside (0, 0.995) for valid switching integral.
        if not np.isfinite(phi) or phi <= 1e-4 or phi >= 0.995:
            month_fits[m] = (np.nan, np.nan, np.nan, n_obs)
            continue
        a0 = ym - phi * xm
        mu = a0 / (1.0 - phi)
        resid = y - (a0 + phi * x)
        sd_eps = float(np.sqrt(np.dot(resid, resid) / max(n_obs - 2, 1)))
        month_fits[m] = (mu, phi, sd_eps, n_obs)

    rows = [month_fits[m] for m in months]
    return pd.DataFrame(rows, index=dec, columns=["mu", "phi", "sd_eps", "n_pairs"])


def _indep_residual(phi: float, drift: float, slope: float, bounds: np.ndarray, z: np.ndarray, value: np.ndarray) -> float:
    """Exact piecewise-linear Gaussian CDF/PDF boundary residual check."""
    lo, hi = bounds
    pts = np.r_[lo, z, hi]
    vals = np.r_[-1.0, value, 1.0]
    widths = np.diff(pts)
    if np.any(widths <= 0):
        raise ArithmeticError("Non-increasing AR(1) quadrature partition")
    slopes = np.diff(vals) / widths
    intercepts = vals[:-1] - slopes * pts[:-1]
    means = phi * bounds + drift
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    target = np.array([-1.0, 1.0])
    res = np.empty(2)
    for k, (b, m) in enumerate(zip(bounds, means)):
        u = pts - m
        cdf = ndtr(u)
        pdf = np.exp(-0.5 * u**2) * inv_sqrt_2pi
        i0 = np.diff(cdf)
        i1 = m * i0 - np.diff(pdf)
        interior = float(np.sum(intercepts * i0 + slopes * i1))
        tails = float(ndtr(m - hi) - ndtr(lo - m))
        res[k] = slope * b + tails + interior - target[k]
    return float(np.max(np.abs(res)))


def _solve_ar1(phi: float, drift: float, slope: float, n: int):
    nodes, weights = _gl_rule(n)
    bounds = np.zeros(2)
    target = np.array([-1.0, 1.0])
    for _ in range(60):
        lo, hi = bounds
        half = (hi - lo) / 2.0
        z = (hi + lo) / 2.0 + half * nodes
        mean = phi * np.r_[z, bounds] + drift
        delta = z[None, :] - mean[:, None]
        kernel = np.exp(-0.5 * delta**2) * (half * weights / np.sqrt(2.0 * np.pi))
        tails = ndtr(mean - hi) - ndtr(lo - mean)
        value = np.linalg.solve(np.eye(n) - kernel[:n], slope * z + tails[:n])
        residual = slope * bounds + tails[n:] + kernel[n:] @ value - target
        error = float(np.max(np.abs(residual)))
        if error < 1e-11:
            if (not lo < hi or np.any(np.diff(np.r_[-1.0, value, 1.0]) < -1e-9)
                    or not np.isfinite(value).all()):
                raise ArithmeticError("Nonmonotone AR(1) continuation value")
            indep = _indep_residual(phi, drift, slope, bounds, z, value)
            if not np.isfinite(indep) or indep > 1e-4:
                raise ArithmeticError("AR(1) quadrature missed transition probability mass")
            return bounds, error
        density = np.exp(-0.5 * (mean[n:, None] - bounds) ** 2) / np.sqrt(2.0 * np.pi)
        derivative = slope + phi * (density.sum(axis=1) + (kernel[n:] * delta[n:]) @ value)
        if np.any(derivative <= 0) or not np.isfinite(derivative).all():
            raise ArithmeticError("Invalid AR(1) value derivative")
        step = residual / derivative
        if step[1] - step[0] >= hi - lo:
            raise ArithmeticError("Reversed AR(1) boundaries")
        bounds -= step
    raise ArithmeticError("AR(1) boundary iteration did not converge")


def ar1_switching_bounds(
    phi: float, sd_eps: float, mu_excess: float, cost: float
) -> tuple[float, float, int, float, float]:
    """Return (exit_x, entry_x, order, change, residual/cost) for 8h excess funding x_t.

    Solves G(x) = mu_excess + phi * (x - mu_excess) + E[clip(G(x'), -cost, cost)]
    where x' | x ~ N(mu_excess + phi * (x - mu_excess), sd_eps^2).
    """
    if (not np.isfinite([phi, sd_eps, mu_excess, cost]).all()
            or not (0.0 < phi < 1.0) or sd_eps <= 0.0 or cost <= 0.0):
        raise ValueError("Expected finite stationary AR(1) inputs with 0 < phi < 1, sd_eps > 0, cost > 0")
    # Re-center at x0 where h(x0) = 0 -> x0 = -mu_excess * (1 - phi) / phi.
    # Let z = (x - x0) / sd_eps. Since (1 - phi) * mu_excess + phi * x0 = 0:
    # h(x) / cost = (phi * sd_eps / cost) * z, and
    # z' | z ~ N(phi * z - x0 / sd_eps, 1) = N(phi * z + (1 - phi) * mu_excess / (phi * sd_eps), 1).
    origin = mu_excess * (phi - 1.0) / phi
    drift = -origin / sd_eps
    slope = phi * sd_eps / cost
    previous = None
    for n in (12, 24, 48, 96, 192, 384):
        try:
            bounds, residual = _solve_ar1(phi, drift, slope, n)
        except (ArithmeticError, np.linalg.LinAlgError):
            previous = None
            continue
        out = origin + sd_eps * bounds
        if not np.isfinite(out).all() or not out[0] < out[1]:
            raise ArithmeticError("Collapsed or nonfinite AR(1) switching bounds")
        if previous is not None:
            change = float(np.max(np.abs(out - previous)))
            if change <= 1e-10:
                return float(out[0]), float(out[1]), n, change, residual
        previous = out
    raise ArithmeticError("Failed to verify AR(1) switching bounds across quadrature orders")
