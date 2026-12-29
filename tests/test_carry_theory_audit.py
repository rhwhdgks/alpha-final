"""Unit tests for Track A: discrete 8h AR(1) Bellman switching and statistical inference suite."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr

from finda_perp.experiments.carry_theory_audit import (
    breakeven_funding_hurdle,
    circular_block_bootstrap,
    hansen_spa_wrc,
    newey_west_test,
)
from finda_perp.strategies.ar1_switching import (
    ar1_switching_bounds,
    expected_cumulative_funding,
    fit_expanding_ar1_monthly,
)


def test_expected_cumulative_funding_closed_form():
    # Exact geometric series sum for AR(1)
    f0, mu, phi, h = 0.0003, 0.0001, 0.7, 10
    expected = sum(mu + (f0 - mu) * (phi**j) for j in range(1, h + 1))
    assert expected_cumulative_funding(f0, mu, phi, h) == pytest.approx(expected, rel=1e-12)
    assert expected_cumulative_funding(f0, mu, phi, 0) == 0.0
    with pytest.raises(ValueError):
        expected_cumulative_funding(f0, mu, 1.0, 5)


@pytest.mark.parametrize("mu_ex", [0.0, 5e-5, -5e-5])
def test_ar1_switching_bounds_match_independent_value_iteration(mu_ex):
    phi, sd_eps, cost = 0.72, 1e-4, 8e-4
    lo, hi, _, change, residual = ar1_switching_bounds(phi, sd_eps, mu_ex, cost)
    assert change <= 1e-10 and residual < 1e-11
    x = np.linspace(-0.005, 0.005, 1001)
    mean = mu_ex + phi * (x - mu_ex)
    edges = np.r_[-np.inf, (x[1:] + x[:-1]) / 2.0, np.inf]
    p = np.diff(ndtr((edges[None, :] - mean[:, None]) / sd_eps), axis=1)
    h_flow = mean  # E[x' | x]
    flat = np.zeros(len(x))
    hold = np.zeros(len(x))
    for _ in range(400):
        w = p @ flat
        g = h_flow + p @ hold
        nf = np.maximum(w, g - cost)
        nh = np.maximum(w - cost, g)
        if np.max(np.abs((nh - nf) - (hold - flat))) < 1e-13:
            break
        flat, hold = nf, nh
    else:
        pytest.fail("Independent AR(1) value iteration did not converge")
    np.testing.assert_allclose([lo, hi], np.interp([-cost, cost], g - w, x), atol=1e-5)


def test_fit_expanding_ar1_monthly_is_strictly_causal():
    ts = pd.date_range("2024-01-01 00:00Z", periods=1500, freq="8h")
    rng = np.random.default_rng(7)
    rates = np.zeros(len(ts))
    for i in range(1, len(ts)):
        rates[i] = 0.00005 + 0.7 * (rates[i - 1] - 0.00005) + rng.normal(0, 0.0001)
    dec = pd.date_range("2025-02-01 01:00Z", periods=10, freq="8h")
    f1 = fit_expanding_ar1_monthly(ts, rates, dec, min_days=365, min_pairs=500)
    assert np.isfinite(f1[["mu", "phi", "sd_eps"]]).all().all()
    # Mutating any settlement at or after 2025-02-01 00:00Z must NOT alter Feb 2025 fits!
    rates_mut = rates.copy()
    rates_mut[ts >= pd.Timestamp("2025-02-01 00:00Z")] = 0.05
    f2 = fit_expanding_ar1_monthly(ts, rates_mut, dec, min_days=365, min_pairs=500)
    pd.testing.assert_frame_equal(f1, f2)
    # Millisecond-resolution timestamps (pandas 3.x default) must match nanosecond resolution identically.
    f_ms = fit_expanding_ar1_monthly(ts.as_unit("ms"), rates, dec.as_unit("ms"), min_days=365, min_pairs=500)
    np.testing.assert_allclose(f1[["mu", "phi", "sd_eps"]].to_numpy(), f_ms[["mu", "phi", "sd_eps"]].to_numpy(), rtol=0, atol=1e-15)


def test_breakeven_hurdle_and_statistical_tests():
    # r=4%, c=0.25%, b=5%, q=40% -> prep_drag = 0.2% + 0.2375% = 0.4375%, hurdle_on_q = 1.09375%
    # f*_nocost = 3.75% + 1.09375% = 4.84375%
    h = breakeven_funding_hurdle(0.04, 0.40, 0.01)
    assert h["f_star_nocost_pct"] == pytest.approx(4.84375)
    assert h["f_star_with_cost_pct"] == pytest.approx(5.84375)

    # Positive shift signal -> HAC t > 0, CBB CI > 0, Hansen SPA p small
    rng = np.random.default_rng(0)
    n = 365
    d_pos = 0.001 + rng.normal(0, 0.002, size=n)
    nw = newey_west_test(d_pos, lag=14)
    assert nw["t_stat"] > 5.0 and nw["p_one_sided"] < 1e-5
    cbb = circular_block_bootstrap(d_pos, np.zeros(n), block_days=30, n_boot=1000)
    assert cbb["cagr_ci_lo_pp"] > 0.0
    mat = np.column_stack([d_pos, -0.001 + rng.normal(0, 0.002, size=n)])
    spa = hansen_spa_wrc(mat, block_days=30, n_boot=500)
    assert spa["spa_p_consistent"] < 0.05
    assert spa["spa_p_lower"] <= spa["spa_p_consistent"] <= spa["spa_p_upper"]
    # All-negative matrix -> SPA p == 1.0
    neg = np.column_stack([-d_pos, -2.0 * d_pos])
    spa_neg = hansen_spa_wrc(neg, block_days=30, n_boot=500)
    assert spa_neg["best_t_stat"] == 0.0 and spa_neg["spa_p_consistent"] == 1.0
    assert spa_neg["spa_p_lower"] <= spa_neg["spa_p_consistent"] <= spa_neg["spa_p_upper"]
