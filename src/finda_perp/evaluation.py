"""Statistical evaluation utilities: Newey-West HAC, Excess Sharpe, Paired Block Bootstrap, McNemar/Fisher."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np
from scipy import stats


def newey_west_tstat(x: np.ndarray, lags: int = 5) -> Tuple[float, float]:
    """Two-sided Newey-West HAC t-statistic and p-value for H0: E[x] = 0."""
    arr = np.asarray(x, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n < 5:
        return float("nan"), float("nan")
    m = float(arr.mean())
    u = arr - m
    var = float(np.dot(u, u) / n)
    for lag in range(1, min(lags, n - 1) + 1):
        w = 1.0 - lag / (lags + 1.0)
        var += 2.0 * w * float(np.dot(u[lag:], u[:-lag]) / n)
    se = math.sqrt(max(var, 0.0) / n)
    if se <= 1e-15:
        return (0.0, 1.0) if abs(m) <= 1e-15 else (math.copysign(float("inf"), m), 0.0)
    t_val = m / se
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=n - 1)))
    return float(t_val), p_val


def excess_sharpe(ret: np.ndarray, rf: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Annualized excess-return Sharpe ratio using std(ret - rf, ddof=1).

    Fixes the denominator bug (`ex.mean() / ret.std()`) audited in backtest.py.
    """
    r = np.asarray(ret, dtype=float)
    f = np.asarray(rf, dtype=float)
    ex = r - f
    ex = ex[np.isfinite(ex)]
    if len(ex) < 2:
        return float("nan")
    sd = float(ex.std(ddof=1))
    if sd <= 1e-15:
        return float("nan")
    return float((ex.mean() / sd) * math.sqrt(periods_per_year))


def paired_block_bootstrap_diff(
    series_a: np.ndarray,
    series_b: np.ndarray,
    block_size: int = 5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Paired circular block bootstrap for mean(series_a - series_b) on identical date blocks.

    Used to test ④ crowding_overlay vs fixed equal-exposure & vol-only benchmarks
    and paired collateral yield differences without cross-day independence assumptions.
    """
    a = np.asarray(series_a, dtype=float)
    b = np.asarray(series_b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    diff = a[mask] - b[mask]
    n = len(diff)
    if n < block_size or n < 5:
        return {"mean_diff": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "p_le_zero": float("nan")}

    rng = np.random.default_rng(seed)
    n_blocks = math.ceil(n / block_size)
    boot_means = np.empty(n_boot, dtype=float)
    for k in range(n_boot):
        starts = rng.integers(0, n, size=n_blocks)
        idx = np.concatenate([(np.arange(s, s + block_size) % n) for s in starts])[:n]
        boot_means[k] = diff[idx].mean()

    return {
        "mean_diff": float(diff.mean()),
        "ci_low": float(np.percentile(boot_means, 2.5)),
        "ci_high": float(np.percentile(boot_means, 97.5)),
        "p_le_zero": float((boot_means <= 0.0).mean()),
    }


def expected_shortfall_returns(returns: np.ndarray, alpha: float = 0.975) -> float:
    """Exact fixed-tail-mass Expected Shortfall (mean of worst `1 - alpha` tail fraction).

    Uses continuous linear interpolation of the fractional tail observation so ties at 0%
    and small sample sizes (e.g. n=66 weeks) never distort tail mass. Returns a signed return
    in raw decimal units (negative for losses).
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly in (0, 1)")
    arr = np.asarray(returns, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return float("nan")
    s = np.sort(arr)
    tail_mass = (1.0 - alpha) * n
    k_full = int(math.floor(tail_mass))
    frac = tail_mass - k_full
    if k_full <= 0:
        return float(s[0])
    if k_full >= n:
        return float(s.mean())
    weighted_sum = float(s[:k_full].sum()) + frac * float(s[k_full])
    return float(weighted_sum / tail_mass)


def shortfall_mcnemar_fisher(shortfall_baseline: np.ndarray, shortfall_policy: np.ndarray) -> dict:
    """Exact paired McNemar binomial test and Fisher exact test on binary shortfall arrays."""
    raw0 = np.asarray(shortfall_baseline)
    raw1 = np.asarray(shortfall_policy)
    if len(raw0) != len(raw1) or len(raw0) == 0:
        raise ValueError("Arrays must have equal non-zero length")
    # Reject NaN / non-binary values so NaN never silently casts to True under dtype=bool
    for name, raw in (("shortfall_baseline", raw0), ("shortfall_policy", raw1)):
        if raw.dtype == bool:
            continue
        if np.issubdtype(raw.dtype, np.floating) and not np.isfinite(raw).all():
            raise ValueError(f"{name} contains NaN or non-finite values")
        if not np.all(np.isin(raw, [True, False, 0, 1])):
            raise ValueError(f"{name} must contain strictly boolean/binary values")
    s0 = raw0.astype(bool)
    s1 = raw1.astype(bool)
    n = len(s0)
    k0, k1 = int(s0.sum()), int(s1.sum())
    _, p_fisher = stats.fisher_exact([[k0, n - k0], [k1, n - k1]])
    b = int((s0 & (~s1)).sum())
    c = int(((~s0) & s1).sum())
    p_mcnemar = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue) if (b + c) > 0 else 1.0
    return {
        "n_events": n,
        "k_baseline": k0,
        "k_policy": k1,
        "discordant_improved": b,
        "discordant_worsened": c,
        "p_fisher": float(p_fisher),
        "p_mcnemar": p_mcnemar,
    }
