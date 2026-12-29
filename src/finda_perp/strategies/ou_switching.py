"""Daily average-reward switching between no trade and one unit of OU carry.

At a given decision freeze the OU law and the one-way switching cost.
This model has neither a basis position nor a liquidation constraint.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.special import ndtr, roots_legendre

DAY = 1 / 365


def daily_flow(x, kappa, mu):
    """Integral of the conditional mean of an annualized OU flow over one day."""
    return mu * DAY - (x - mu) * np.expm1(-kappa * DAY) / kappa


@lru_cache(maxsize=None)
def _rule(n):
    return roots_legendre(n)


def _independent_boundary_residual(phi, drift, slope, bounds, z, value):
    """Integrate the piecewise-linear continuation value against the exact Gaussian kernel."""
    lo, hi = bounds
    pts = np.r_[lo, z, hi]
    vals = np.r_[-1.0, value, 1.0]
    widths = np.diff(pts)
    if np.any(widths <= 0):
        raise ArithmeticError("Non-increasing OU quadrature partition")
    slopes = np.diff(vals) / widths
    intercepts = vals[:-1] - slopes * pts[:-1]
    means = phi * bounds + drift
    inv_sqrt_2pi = 1.0 / np.sqrt(2.0 * np.pi)
    target = np.array([-1.0, 1.0])
    residuals = np.empty(2)
    for k, (b, m) in enumerate(zip(bounds, means)):
        u = pts - m
        cdf = ndtr(u)
        pdf = np.exp(-0.5 * u**2) * inv_sqrt_2pi
        i0 = np.diff(cdf)
        i1 = m * i0 - np.diff(pdf)
        interior = float(np.sum(intercepts * i0 + slopes * i1))
        tails = float(ndtr(m - hi) - ndtr(lo - m))
        residuals[k] = slope * b + tails + interior - target[k]
    return float(np.max(np.abs(residuals)))


def _solve(phi, drift, slope, n):
    """Solve in units of the transition SD about the zero of h, and cost units for G.

    On [lo, hi], D=G. Outside, D=-1 or +1. For a trial pair of boundaries
    solve that linear integral equation on Gauss-Legendre nodes. At the true
    boundaries the continuation values meet the tails, so moving an endpoint
    contributes zero to the first derivative of the integral (value matching).
    """
    nodes, weights = _rule(n)
    bounds = np.zeros(2)
    target = np.array([-1., 1.])
    for _ in range(60):
        lo, hi = bounds
        half = (hi - lo) / 2
        z = (hi + lo) / 2 + half * nodes
        mean = phi * np.r_[z, bounds] + drift
        delta = z[None, :] - mean[:, None]
        kernel = np.exp(-0.5 * delta**2) * (half * weights / np.sqrt(2 * np.pi))
        tails = ndtr(mean - hi) - ndtr(lo - mean)
        value = np.linalg.solve(np.eye(n) - kernel[:n], slope * z + tails[:n])
        residual = slope * bounds + tails[n:] + kernel[n:] @ value - target
        error = np.max(np.abs(residual))
        if error < 1e-11:
            if (not lo < hi or np.any(np.diff(np.r_[-1., value, 1.]) < -1e-9)
                    or not np.isfinite(value).all()):
                raise ArithmeticError("Nonmonotone OU continuation value")
            indep_error = _independent_boundary_residual(phi, drift, slope, bounds, z, value)
            if not np.isfinite(indep_error) or indep_error > 1e-4:
                raise ArithmeticError("OU quadrature missed transition probability mass")
            return bounds, error
        density = np.exp(-0.5 * (mean[n:, None] - bounds)**2) / np.sqrt(2 * np.pi)
        derivative = slope + phi * (density.sum(axis=1) + (kernel[n:] * delta[n:]) @ value)
        if np.any(derivative <= 0) or not np.isfinite(derivative).all():
            raise ArithmeticError("Invalid OU value derivative")
        step = residual / derivative
        # A very wide trial interval can overshoot. Never integrate a reversed interval.
        if step[1] - step[0] >= hi - lo:
            raise ArithmeticError("Reversed OU boundaries")
        bounds -= step
    raise ArithmeticError("OU boundary iteration did not converge")


def switching_bounds(kappa, sigma, mu, cost):
    """Return (exit, entry, quadrature order, boundary change, residual / cost).

    G = h + E[clip(G', -cost, cost)]. The current action can be revised every
    day. Both Gaussian tails are integrated analytically. Reject an unstable
    solution instead of truncating the observed signal or guessing a boundary.
    Agreement at successive quadrature orders is a diagnostic, not an error bound.
    """
    if not np.isfinite([kappa, sigma, mu, cost]).all() or min(kappa, sigma, cost) <= 0:
        raise ValueError("Expected finite OU inputs and positive speed, volatility and cost")
    phi = np.exp(-kappa * DAY)
    sd = sigma * np.sqrt(-np.expm1(-2 * kappa * DAY) / (2 * kappa))
    a = -np.expm1(-kappa * DAY) / kappa
    origin = mu * (1 - DAY / a)
    drift = kappa * mu * DAY / sd
    previous = None
    for n in (12, 24, 48, 96, 192, 384):
        try:
            bounds, residual = _solve(phi, drift, a * sd / cost, n)
        except (ArithmeticError, np.linalg.LinAlgError):
            previous = None
            continue
        bounds = origin + sd * bounds
        if not np.isfinite(bounds).all() or not bounds[0] < bounds[1]:
            raise ArithmeticError("Collapsed or nonfinite OU boundaries in original units")
        if previous is not None:
            change = np.max(np.abs(bounds - previous))
            if change <= 1e-8:
                return bounds[0], bounds[1], n, change, residual
        previous = bounds
    raise ArithmeticError("Failed to verify OU thresholds across quadrature orders")
