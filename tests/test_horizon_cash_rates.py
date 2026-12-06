import numpy as np
import pandas as pd
import pytest

from finda_perp.collateral.cash_policy import horizon_risk_rates, replenishment_hours


def test_review_horizon_through_weekends_and_wire_holidays():
    times = pd.to_datetime(["2026-05-15 19:00Z", "2026-05-18 19:00Z", "2026-05-22 19:00Z"])
    assert list(replenishment_hours(times)) == [54, 24, 78]


def test_missing_or_future_marks_cannot_enter_order_risk_budget():
    times = pd.date_range("2026-05-01", periods=520, tz="UTC", freq="h")
    marks = 100 + np.sin(np.arange(len(times)) / 5)
    baseline = horizon_risk_rates(times, marks)
    assert np.isnan(baseline[:481]).all()
    assert np.isfinite(baseline[481:]).all()
    marks[500:] *= 2
    shocked = horizon_risk_rates(times, marks)
    np.testing.assert_equal(baseline[:501], shocked[:501])
    assert shocked[501] > baseline[501]
    keep = np.arange(len(times)) != 489
    assert np.isnan(horizon_risk_rates(times[keep], marks[keep])[-1])
    with pytest.raises(ValueError):
        replenishment_hours(times[::-1])
