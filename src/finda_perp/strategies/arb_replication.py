"""③ Market-Neutral Perpetual-Spot Carry: He, Manela, Ross & von Wachter (2026) Stage 1 Replication.

Cleanly adapted from 곽수진's verified replication (`BTC Low SR 4.29 vs 4.30`, `ETH 5.57 vs 5.83`)
with audit fixes from gpt-6.2-sol:
  - Uses excess-return std (`ex.std(ddof=1)`) for Sharpe ratio
  - Reports both paper-convention active-hour scaling and full-capital hourly Sharpe
  - Explicitly separates signal determination at `t` from execution at `t+1` (`shift(1)`)
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from finda_perp.evaluation import excess_sharpe

HOURS_PER_YEAR = 8760.0
KAPPA_ANN = 1.0 * 1095.0
GAMMA_ANN = 0.0005 * 1095.0
IOTA_ANN = 0.0001 * 1095.0

FEE_TIERS: Dict[str, Tuple[float, float]] = {
    "zero": (0.0, 0.0),
    "low": (0.000225, 0.000018),
    "medium": (0.00045, 0.000072),
    "high": (0.000675, 0.000144),
}


def compute_rho(
    spot_close: pd.Series,
    perp_close: pd.Series,
    cash_rate_ann: pd.Series,
    kappa: float = KAPPA_ANN,
    gamma: float = GAMMA_ANN,
    iota: float = IOTA_ANN,
) -> pd.Series:
    """Annualized no-arbitrage deviation rho (He et al. 2026 Eq. 17)."""
    return kappa * (perp_close - spot_close) / perp_close + np.sign(iota - cash_rate_ann) * gamma - cash_rate_ann


def replicate_he_et_al(
    df: pd.DataFrame,
    tier: str = "low",
    long_only: bool = False,
) -> Tuple[dict, pd.Series]:
    """Stage 1 notional-unit replication of He et al. (2026) random-maturity arbitrage.

    Expects columns: `S` (spot close), `F` (perp close), `fr` (hourly funding rate),
    `rf` (annualized risk-free rate), `r` (annualized borrow/cash rate), `rho`.
    """
    if tier not in FEE_TIERS:
        raise ValueError(f"Unknown fee tier: {tier}")
    c_s, c_f = FEE_TIERS[tier]
    c_rt = 2.0 * (c_s + c_f)
    threshold = KAPPA_ANN * c_rt

    rho = df["rho"].to_numpy(dtype=float)
    raw_pos = np.zeros(len(df), dtype=float)
    p = 0.0
    for i in range(len(df)):
        if p == 0.0:
            if rho[i] > threshold:
                p = 1.0
            elif rho[i] < -threshold and not long_only:
                p = -1.0
        elif p == 1.0 and rho[i] <= 0.0:
            p = 0.0
        elif p == -1.0 and rho[i] >= 0.0:
            p = 0.0
        raw_pos[i] = p

    # Strictly causal: signal formed at bar t close executes for bar t+1 return
    pos = pd.Series(raw_pos, index=df.index).shift(1).fillna(0.0)
    r_s = df["S"].pct_change().fillna(0.0)
    r_f = df["F"].pct_change().fillna(0.0)
    carry = df["fr"] * (df["F"] / df["S"]) - df["r"] / HOURS_PER_YEAR
    gross = pos * (r_s - r_f + carry)
    trades = pos.diff().abs().fillna(0.0)
    ret = gross - trades * (c_s + c_f)

    rf_h = df["rf"] / HOURS_PER_YEAR
    wealth = (1.0 + ret).cumprod()
    n_hrs = max(len(ret), 1)
    ann_ret_pct = float((wealth.iloc[-1] ** (HOURS_PER_YEAR / n_hrs) - 1.0) * 100.0)
    mdd_pct = float(((wealth / wealth.cummax()) - 1.0).min() * 100.0)

    sr_full = excess_sharpe(ret.to_numpy(), rf_h.to_numpy(), periods_per_year=HOURS_PER_YEAR)
    # Include exit-fee bars (`trades > 0`) so normal closing fees are never dropped from active-hour Sharpe
    active_mask = (pos != 0.0) | (trades > 0.0)
    active_frac = float((pos != 0.0).mean())
    active_eval_frac = float(active_mask.mean())
    if active_mask.sum() > 2:
        ex_act = (ret - rf_h)[active_mask].to_numpy()
        sd_act = float(ex_act.std(ddof=1))
        sr_active = float((ex_act.mean() / sd_act) * math.sqrt(HOURS_PER_YEAR * active_eval_frac)) if sd_act > 1e-15 else float("nan")
    else:
        sr_active = float("nan")

    summary = {
        "tier": tier,
        "long_only": long_only,
        "AnnRet_pct": round(ann_ret_pct, 2),
        "Sharpe_FullCapital": round(sr_full, 2) if np.isfinite(sr_full) else float("nan"),
        "Sharpe_ActiveHours": round(sr_active, 2) if np.isfinite(sr_active) else float("nan"),
        "MaxDD_pct": round(mdd_pct, 2),
        "Active_pct": round(active_frac * 100.0, 2),
        "Entries": int(((pos != 0.0) & (pos.shift(1).fillna(0.0) == 0.0)).sum()),
        "OpenAtEnd": bool(pos.iloc[-1] != 0.0),
    }
    return summary, ret
