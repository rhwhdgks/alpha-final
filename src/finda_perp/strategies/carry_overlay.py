"""Carry overlay for a completed session. Callers assign its later decision/fill time."""

import numpy as np
import pandas as pd

from finda_perp.strategies.crowding import _cs_zscore, compute_crowding_overlay_scale


def carry_crowding_scales(
    premium: pd.DataFrame, oi_qty: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return score, exposure multiplier and P90 coverage for each asset/session.

    Missing features or fewer than 30 prior valid scores leave the baseline
    position unchanged. The coverage mask keeps these fallback rows auditable.
    Both z-scores use the same contemporaneously observable cross-section.
    """
    if not premium.index.equals(oi_qty.index) or not premium.columns.equals(oi_qty.columns):
        raise ValueError("Premium and contract OI must share session and symbol axes")
    if (
        not premium.index.is_monotonic_increasing
        or not premium.index.is_unique
        or not premium.columns.is_unique
    ):
        raise ValueError("Expected distinct symbols and distinct chronological sessions")
    delta = np.log(oi_qty.where((oi_qty > 0) & np.isfinite(oi_qty))).diff()
    both = np.isfinite(premium) & np.isfinite(delta)
    z_premium = premium.where(both).apply(_cs_zscore, axis=1)
    z_oi = delta.where(both).apply(_cs_zscore, axis=1)
    score = (z_premium + z_oi) * 0.5
    valid = score.notna() & (score.notna().cumsum().shift(1, fill_value=0) >= 30)
    return score, compute_crowding_overlay_scale(score), valid
