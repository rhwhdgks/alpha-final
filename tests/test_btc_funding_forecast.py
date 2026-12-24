from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.btc_funding_forecast import (
    HISTORY, MODELS, SPLIT, STEP, fit_dar1, forecast, score,
)

START = SPLIT - 3 * STEP
STOP = SPLIT + 3 * STEP


def _events():
    slots = pd.date_range(START - HISTORY * STEP, STOP, freq="8h", inclusive="left")
    return pd.DataFrame({
        "fundingTime_ms": slots.as_unit("ms").asi8 + 31,
        "fundingRate": np.sin(np.arange(len(slots))) * 0.0001,
    })


def test_forecast_uses_settled_rates_and_refits_on_target_month_boundary():
    events = _events()
    p = forecast(events, START, STOP)
    assert len(p) == 6
    assert (p.fitted_through <= p.available_at).all()
    assert (p.available_at <= p.decision_ts).all()
    assert (p.decision_ts < p.slot).all() and (p.slot <= p.settled_at).all()
    assert p.decision_ts[2] == pd.Timestamp("2024-03-31T14:59:59.999Z")
    assert p.fitted_through.nunique() == 2
    assert p.fitted_through[3] == p.settled_at[2]
    rates = events.fundingRate.to_numpy() * 1e4
    np.testing.assert_allclose(p["last"], rates[HISTORY - 1:-1])
    np.testing.assert_allclose(p.actual, rates[HISTORY:])
    assert p.mean_7d[0] == pytest.approx(rates[HISTORY - 21:HISTORY].mean())
    assert p.phi[3] == pytest.approx(fit_dar1(rates[3:HISTORY + 3])[0])


@pytest.mark.parametrize("k", [0, 2, 3, 4])
def test_changing_target_and_later_rates_cannot_change_forecast(k):
    raw = _events()
    original = forecast(raw, START, STOP)
    raw.loc[HISTORY + k:, "fundingRate"] += 0.01
    changed = forecast(raw, START, STOP)
    pd.testing.assert_frame_equal(
        original.drop(columns="actual").loc[:k], changed.drop(columns="actual").loc[:k]
    )
    assert changed["last"][k + 1] != original["last"][k + 1]


@pytest.mark.parametrize("bad", ["missing", "duplicate", "nan", "late"])
def test_no_filling_gaps_or_using_unsettled_rates(bad):
    raw = _events()
    if bad == "missing":
        raw = raw.drop(2)
    elif bad == "duplicate":
        raw = pd.concat([raw, raw.iloc[[HISTORY]]], ignore_index=True)
    elif bad == "nan":
        raw.loc[HISTORY, "fundingRate"] = np.nan
    else:
        raw.loc[HISTORY - 1, "fundingTime_ms"] += int(timedelta(hours=7).total_seconds() * 1000)
    with pytest.raises(ValueError):
        forecast(raw, START, STOP)


def test_constant_one_bp_and_zero_are_valid_observations():
    raw = _events()
    for value in (0.0, 1.0):
        raw["fundingRate"] = value / 1e4
        p = forecast(raw, START, STOP)
        np.testing.assert_allclose(p[list(MODELS)], value)
        assert (p.omega > 0).all() and (p.alpha >= 0).all()


def test_error_units_and_daily_subset():
    p = forecast(_events(), START, STOP)
    p["dar1"] = p.actual + [0, 0, 3, 0, 0, -3]
    s = score(p).query("model == 'dar1'")
    assert s.n.tolist() == [3, 1, 3, 1]
    np.testing.assert_allclose(s.mae_bp, [1, 3, 1, 3])
    np.testing.assert_allclose(s.rmse_bp, [np.sqrt(3), 3, np.sqrt(3), 3])


def test_dar_weights_change_with_the_lag_and_improve_quasi_likelihood():
    rng = np.random.default_rng(374)
    series = np.zeros(HISTORY)
    for i in range(1, HISTORY):
        lag = series[i - 1]
        series[i] = 0.55 * lag + rng.normal() * np.sqrt(0.1 + 0.5 * lag**2)
    phi, omega, alpha = fit_dar1(series)
    x, y = series[:-1], series[1:]
    variance = omega + alpha * x**2
    assert alpha > 0
    assert phi == pytest.approx(np.sum(x * y / variance) / np.sum(x**2 / variance))
    ar_phi = (x @ y) / (x @ x)
    ar_loss = 1 + np.log(np.mean((y - ar_phi * x)**2))
    dar_loss = np.mean(np.log(variance) + (y - phi * x)**2 / variance)
    assert dar_loss < ar_loss
