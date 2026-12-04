"""Unit tests for evaluation metrics and causal ①②④ crowding/orderflow/overlay modules."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from finda_perp.evaluation import (
    excess_sharpe,
    newey_west_tstat,
    paired_block_bootstrap_diff,
    shortfall_mcnemar_fisher,
)
from finda_perp.strategies.crowding import (
    compute_crowding_overlay_scale,
    compute_crowding_signal,
    compute_orderflow_imbalance,
)


def test_excess_sharpe_uses_excess_std():
    rf = np.linspace(0.0001, 0.0005, 50)
    assert np.isnan(excess_sharpe(rf, rf, periods_per_year=252.0))


def test_newey_west_and_mcnemar():
    rng = np.random.default_rng(7)
    x = 0.01 + rng.normal(0.0, 0.005, size=200)
    t_val, p_val = newey_west_tstat(x, lags=5)
    assert t_val > 10.0 and p_val < 1e-6

    b0 = np.array([True] * 21 + [False] * 24)
    b1 = np.array([True] * 6 + [False] * 39)
    res = shortfall_mcnemar_fisher(b0, b1)
    assert res["discordant_improved"] == 15
    assert res["p_mcnemar"] < 1e-4

    boot = paired_block_bootstrap_diff(x, np.zeros_like(x), block_size=5, n_boot=500, seed=1)
    assert boot["ci_low"] > 0.0 and boot["p_le_zero"] == 0.0


def test_crowding_neutrality_and_causal_overlay():
    rng = np.random.default_rng(123)
    dates = pd.date_range("2026-06-01", periods=60, freq="B")
    syms = [f"S{i}" for i in range(20)]
    prem = pd.DataFrame(rng.normal(0.0, 0.002, size=(60, 20)), index=dates, columns=syms)
    oi = pd.DataFrame(1000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.05, size=(60, 20)), axis=0)), index=dates, columns=syms)
    betas = pd.DataFrame(rng.uniform(0.6, 1.8, size=(60, 20)), index=dates, columns=syms)

    score, w = compute_crowding_signal(prem, oi, min_cross_section_n=15, quantile=0.20, betas_df=betas)
    active_w = w.iloc[1:]
    assert np.allclose(active_w.sum(axis=1), 0.0, atol=1e-8)
    assert np.allclose((active_w * betas.iloc[1:]).sum(axis=1), 0.0, atol=1e-8)
    assert np.allclose(active_w.abs().sum(axis=1), 1.0, atol=1e-8)

    scale = compute_crowding_overlay_scale(score, quantile_trigger=0.90, min_history=30, scale_on_trigger=0.50)
    assert (scale.iloc[:31] == 1.0).all().all()
    assert set(np.unique(scale.to_numpy())).issubset({0.5, 1.0})


def test_orderflow_imbalance_zero_volume_is_nan():
    imb = compute_orderflow_imbalance(pd.Series([60.0, 0.0, 20.0]), pd.Series([100.0, 0.0, 100.0]))
    assert math.isclose(float(imb.iloc[0]), 0.20, rel_tol=1e-9)
    assert np.isnan(imb.iloc[1])
    assert math.isclose(float(imb.iloc[2]), -0.60, rel_tol=1e-9)
