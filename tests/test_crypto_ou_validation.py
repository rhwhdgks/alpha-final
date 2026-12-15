from datetime import timedelta

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from finda_perp.experiments.crypto_ou_validation import daily_decisions, realized_day, weekly_forecasts
from finda_perp.strategies.ou_switching import DAY, daily_flow, switching_bounds


def test_daily_flow_retains_level_and_mean_reverting_component():
    actual = daily_flow(.04, 27., .13)
    assert actual == pytest.approx(quad(lambda t: .13 - .09 * np.exp(-27 * t), 0, DAY)[0])
    assert daily_flow(.02, 25., .02) == pytest.approx(.02 / 365)


@pytest.mark.parametrize("mu", [0., .10, -.1])
def test_ou_boundaries_match_independent_normal_bin_value_iteration(mu):
    # Solve both state values separately on a fixed mesh, without the free-boundary solver.
    k, sigma, cost = 28., 3., .0012
    lo, hi, _, change, residual = switching_bounds(k, sigma, mu, cost)
    assert change <= 1e-8 and residual < 1e-11
    x = np.linspace(-.6, .6, 1001)
    phi = np.exp(-k / 365)
    sd = sigma * np.sqrt((1 - phi**2) / (2 * k))
    mean = mu + phi * (x - mu)
    edges = np.r_[-np.inf, (x[1:] + x[:-1]) / 2, np.inf]
    p = np.diff(ndtr((edges[None, :] - mean[:, None]) / sd), axis=1)
    h = mu / 365 + (x - mu) * (1 - phi) / k
    flat = long = np.zeros(len(x))
    for _ in range(300):
        wait = p @ flat
        hold = h + p @ long
        new_flat = np.maximum(wait, hold - cost)
        new_long = np.maximum(wait - cost, hold)
        if np.max(np.abs((new_long - new_flat) - (long - flat))) < 1e-13:
            break
        flat, long = new_flat, new_long
    else:
        pytest.fail("independent recursion did not converge")
    np.testing.assert_allclose([lo, hi], np.interp([-cost, cost], hold - wait, x), atol=4e-6)


def test_ou_switching_symmetry_scale_and_invalid_parameters():
    low, high, *_ = switching_bounds(27., 2., 0., .002)
    assert low == pytest.approx(-high)
    assert high > 27 * .002
    wide = switching_bounds(27., 2., 0., .004)
    assert wide[1] > high
    a = switching_bounds(27., 2., .1, .002)
    b = switching_bounds(27., 4., -.2, .004)
    np.testing.assert_allclose(b[:2], -2 * np.array(a[:2])[::-1])
    for bad in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            switching_bounds(27, bad, .1, .002)


def test_ou_switching_rejects_narrow_transition_false_convergence_and_collapsed_bounds():
    # Narrow transition SD relative to boundary width previously fooled 24/48-pt Gauss-Legendre.
    with pytest.raises(ArithmeticError):
        switching_bounds(27., 0.007, 0., 0.02)
    # Huge mean collapses lo and hi to identical floats in original units.
    with pytest.raises(ArithmeticError):
        switching_bounds(365., 1., 1e18, 0.001)


def test_daily_outcomes_are_signed_complete_and_use_the_rate_at_decision():
    grid = pd.date_range("2024-04-01 15:00Z", periods=30, freq="h")
    ticks = [()] * len(grid)
    ticks[1] = ((13, .001, 100.),)
    ticks[9] = ((0, -.0007, 130.),)
    ticks[17] = ((22, .0003, 105.),)
    ticks[25] = ((0, .99, 100.),)
    panel = pd.DataFrame(dict(funding_events=ticks, rf_h=1e-6), index=grid)
    panel.iloc[1:, 1] = .002
    score = realized_day(panel, grid[::24])
    assert score.iloc[0] == pytest.approx(.0006 - 24e-6)
    assert pd.isna(score.iloc[1])
    with pytest.raises(ValueError, match="calendar"):
        realized_day(panel.drop(grid[10]), grid[::24])
    panel.at[grid[0], "funding_events"] = ((15, .01, 100.),)
    assert realized_day(panel, grid[::24]).iloc[0] == pytest.approx(.0106 - 24e-6)
    panel.at[grid[0], "funding_events"] = ((0, .01, 100.),)
    with pytest.raises(ValueError, match="boundary"):
        realized_day(panel, grid[::24])


def test_forecasts_use_origin_fit_and_decisions_ignore_later_states():
    t = pd.date_range("2024-04-01 15:00Z", periods=8, freq="D")
    x = pd.Series([.1, -.2] * 4, index=t)
    signal = pd.DataFrame(dict(kappa=30., c_oneway=.001, band=.03,
                               enter_raw=x.gt(.03), exit_raw=x.le(-.03)))
    offset = timedelta(milliseconds=1)
    ctx = dict(ou_signals={"s": signal}, excess_funding={"s": x},
               ou_fits=pd.DataFrame(dict(kappa=30., sigma=3., mu=.04), index=t),
               base_panels={"s": pd.DataFrame(dict(decision_ts=t - offset), index=t)},
               ou_pairs=pd.DataFrame([dict(sym="s", avail_ts=t[-1]-offset, x0=.1, x1=-.2)]))
    first = daily_decisions(ctx, "s", t[0], t[-1])
    ctx["ou_fits"].loc[t[-1], "mu"] = -.5
    ctx["ou_pairs"].at[0, "x1"] = -.8
    x.iloc[-1] = -.8
    other = daily_decisions(ctx, "s", t[0], t[-1])
    pd.testing.assert_frame_equal(first.iloc[:-1], other.iloc[:-1])
    scores = weekly_forecasts(ctx, t[0], t[-1])
    assert scores.predicted_week.item() == pytest.approx(.04 + .06 * np.exp(-30 * 7 / 365))
