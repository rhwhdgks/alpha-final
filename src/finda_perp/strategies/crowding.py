"""① Cross-Sectional Leverage Crowding, ② Orderflow Imbalance, and ④ Dynamic Leverage Overlay.

Follows strict causal data contracts (`available_at <= decision_ts`):
  - Uses contract-quantity OI (`sum_open_interest`), NOT USD notional OI
  - Pre-registered crowding score: C_i = 0.5 * (z_cs(premium_i) + z_cs(dlog_oi_qty_i))
  - Enforces dollar neutrality (sum w = 0), gross normalization (sum |w| = 1), optional beta neutrality
  - ④ Overlay halves exposure when |C_i| exceeds own trailing 90th percentile (strictly lagged)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _cs_zscore(row: pd.Series) -> pd.Series:
    valid = row.dropna()
    if len(valid) < 3:
        return pd.Series(np.nan, index=row.index)
    sd = float(valid.std(ddof=1))
    if sd <= 1e-12:
        return pd.Series(np.nan, index=row.index)
    return (row - float(valid.mean())) / sd


def compute_crowding_signal(
    premium_df: pd.DataFrame,
    oi_qty_df: pd.DataFrame,
    min_cross_section_n: int = 15,
    quantile: float = 0.20,
    betas_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute ① crowding score C_{t,i} and target L/S weights w_{t,i} (short top, long bottom).

    Inputs must be aligned on regular-hours close timestamps (index = dates, columns = symbols).
    Caller must shift weights by 1 bar (`available_at <= decision_ts < fill_ts`) before applying returns.
    """
    if not (0.0 < quantile <= 0.5):
        raise ValueError("quantile must be in (0, 0.5] so long and short buckets never overlap")
    oi_clean = oi_qty_df.where(oi_qty_df > 0.0)
    dlog_oi = np.log(oi_clean).diff()

    common_idx = premium_df.index.intersection(dlog_oi.index)
    common_cols = premium_df.columns.intersection(dlog_oi.columns)
    prem = premium_df.loc[common_idx, common_cols]
    goi = dlog_oi.loc[common_idx, common_cols]

    z_prem = prem.apply(_cs_zscore, axis=1)
    z_oi = goi.apply(_cs_zscore, axis=1)
    score = 0.5 * (z_prem + z_oi)

    weights = pd.DataFrame(0.0, index=common_idx, columns=common_cols)
    for dt_idx in common_idx:
        s = score.loc[dt_idx].dropna()
        if len(s) < min_cross_section_n:
            continue
        k = min(max(1, int(np.floor(len(s) * quantile))), len(s) // 2)
        if k < 1:
            continue
        ranked = s.sort_values()
        longs = ranked.index[:k]
        shorts = ranked.index[-k:]
        w = pd.Series(0.0, index=common_cols)
        w.loc[longs] = 0.5 / len(longs)
        w.loc[shorts] = -0.5 / len(shorts)

        if betas_df is not None and dt_idx in betas_df.index:
            b = betas_df.loc[dt_idx, common_cols].reindex(w.index)
            active = w != 0.0
            if active.sum() >= 4 and b[active].notna().all():
                # Project active weights orthogonal to [1, beta] while preserving dollar neutrality
                A = np.vstack([np.ones(int(active.sum())), b[active].to_numpy(dtype=float)])
                w_act = w[active].to_numpy(dtype=float)
                proj = A.T @ np.linalg.pinv(A @ A.T) @ (A @ w_act)
                w_adj = w_act - proj
                gross = float(np.abs(w_adj).sum())
                if gross > 1e-8:
                    w.loc[active] = w_adj / gross
                else:
                    w[:] = 0.0
        weights.loc[dt_idx] = w

    return score, weights


def compute_orderflow_imbalance(
    taker_buy_quote_vol: pd.Series,
    total_quote_vol: pd.Series,
) -> pd.Series:
    """② Perp orderflow imbalance I = (2 * sum(B) - sum(V)) / sum(V); NaN when V <= 0."""
    v = total_quote_vol.astype(float)
    b = taker_buy_quote_vol.astype(float)
    out = (2.0 * b - v) / v
    return out.where(v > 0.0, np.nan)


def compute_crowding_overlay_scale(
    crowding_score_df: pd.DataFrame,
    quantile_trigger: float = 0.90,
    min_history: int = 30,
    scale_on_trigger: float = 0.50,
) -> pd.DataFrame:
    """④ Strictly causal crowding risk overlay: halve exposure when |C_{t,i}| > trailing P90(|C_{<t,i}|).

    Threshold is computed using expanding history strictly PRIOR to t (`shift(1)`).
    """
    abs_c = crowding_score_df.abs()
    thresh = abs_c.expanding(min_periods=min_history).quantile(quantile_trigger).shift(1)
    triggered = abs_c > thresh
    scale = pd.DataFrame(1.0, index=crowding_score_df.index, columns=crowding_score_df.columns)
    scale = scale.where(~triggered, scale_on_trigger)
    return scale
