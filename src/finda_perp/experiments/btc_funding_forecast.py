"""One-settlement BTC funding forecasts. This module never submits or simulates orders."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data/raw/crypto_arb/BTCUSDT_funding_raw.csv"
OUT = ROOT / "results/runs/btc_funding_forecast"
START = pd.Timestamp("2021-04-01", tz="UTC")
SPLIT = pd.Timestamp("2024-04-01", tz="UTC")
STOP = pd.Timestamp("2026-11-01", tz="UTC")
STEP = timedelta(hours=8)
HISTORY = 540  # 180 days of BTC settlements, hence 539 adjacent pairs
MODELS = ("last", "mean_7d", "ar1", "dar1")


def fit_dar1(history: np.ndarray) -> tuple[float, float, float]:
    """No intercept, bp units. Profile Gaussian quasi-likelihood over alpha / omega."""
    return fit_dar_pairs(history[:-1], history[1:])


def fit_dar_pairs(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit explicit adjacent pairs so removing short cycles never connects distant rates."""
    if len(x) != len(y) or len(x) <= 3 or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Insufficient or invalid DAR pairs")

    def profile(ratio: float) -> tuple[float, float, float, float]:
        # h = omega * scale. Conditional on the ratio, phi is weighted least squares.
        scale = 1.0 + ratio * x**2
        denom = np.sum(x**2 / scale)
        phi = np.sum(x * y / scale) / denom if denom else 0.0
        omega = max(float(np.mean((y - phi * x)**2 / scale)), 1e-14)
        loss = np.mean(np.log(scale)) + np.log(omega) + np.mean((y - phi * x)**2 / (omega * scale))
        return float(loss), float(phi), omega, ratio * omega

    opt = minimize_scalar(lambda z: profile(np.exp(z))[0], bounds=(-20, 20), method="bounded")
    if not opt.success or not np.isfinite(opt.fun):
        raise RuntimeError("DAR(1) fit failed")
    # Include the homoskedastic AR boundary and handle a constant history.
    _, phi, omega, alpha = min(profile(0.0), profile(np.exp(opt.x)), key=lambda fit: fit[0])
    return phi, omega, alpha


def forecast(raw: pd.DataFrame, start: pd.Timestamp = START, stop: pd.Timestamp = STOP) -> pd.DataFrame:
    """Forecast fixed 00/08/16 UTC slots using only already settled rates."""
    start, stop = start.tz_convert("UTC"), stop.tz_convert("UTC")
    if start >= stop or start != start.floor("8h") or stop != stop.floor("8h"):
        raise ValueError("Expected an ordered interval aligned to BTC settlement slots")
    slots = pd.date_range(start - HISTORY * STEP, stop, freq=STEP, inclusive="left")
    settled = pd.to_datetime(raw.fundingTime_ms, unit="ms", utc=True, errors="raise")
    if settled.isna().any():
        raise ValueError("Missing settlement timestamp")
    inputs = pd.DataFrame({
        "settled": settled, "rate_bp": pd.to_numeric(raw.fundingRate, errors="raise") * 1e4,
    }).set_index(settled.dt.floor("8h")).sort_index()
    inputs = inputs.loc[slots[0]:slots[-1]]
    if not inputs.index.equals(slots) or not np.isfinite(inputs.rate_bp).all():
        raise ValueError("Expected one finite BTC rate per 8h slot including warmup")
    # Set the cutoff from the scheduled slot, never the realized millisecond offset.
    cutoffs = slots[HISTORY:] - timedelta(hours=1, milliseconds=1)
    timestamps = pd.DatetimeIndex(inputs.settled)
    if (timestamps[HISTORY - 1:-1] > cutoffs).any() or (cutoffs >= timestamps[HISTORY:]).any():
        raise ValueError("Settlement is unavailable at the forecast cutoff")

    rates = inputs.rate_bp.to_numpy(dtype=float)
    rows = []
    for i, cutoff in enumerate(cutoffs, start=HISTORY):
        target = slots[i]
        if i == HISTORY or target.month != slots[i - 1].month:
            sample = rates[i - HISTORY:i]
            fitted_through = timestamps[i - 1]
            phi, omega, alpha = fit_dar1(sample)
            # Same lag and refit schedule, constant conditional variance.
            ar_phi = np.linalg.lstsq(sample[:-1, None], sample[1:], rcond=None)[0].item()
        last = rates[i - 1]
        rows.append({
            "slot": target, "decision_ts": cutoff, "available_at": timestamps[i - 1],
            "fitted_through": fitted_through, "settled_at": timestamps[i],
            "last": last, "mean_7d": rates[i - 21:i].mean(), "ar1": ar_phi * last,
            "dar1": phi * last, "actual": rates[i],
            "phi": phi, "omega": omega, "alpha": alpha,
        })
    return pd.DataFrame(rows)


def score(panel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for window, mask in (("Stress", panel.slot < SPLIT), ("Main", panel.slot >= SPLIT)):
        for target, subset in (("all", mask), ("16:00", mask & panel.slot.dt.hour.eq(16))):
            part = panel.loc[subset]
            if part.empty:
                continue
            for model in MODELS:
                error = part[model] - part.actual
                rows.append({
                    "window": window, "target_utc": target, "model": model, "n": len(part),
                    "mae_bp": error.abs().mean(), "rmse_bp": np.sqrt((error**2).mean()),
                })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    panel = forecast(pd.read_csv(RAW, usecols=["fundingTime_ms", "fundingRate"]))
    metrics = score(panel)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT / "forecasts_bp.csv", index=False)
    metrics.to_csv(OUT / "errors_bp.csv", index=False)
    print(metrics.to_string(index=False))
