"""Exact margin buffer, asymmetric leverage upper bounds, and collateral availability invariants."""
from __future__ import annotations

import math


def required_margin_ratio(adverse_move: float, mmr: float, direction: int) -> float:
    """Exact required effective initial margin ratio (M_eff / N_entry) to survive an adverse move.

    Under isolated linear perpetual contracts where maintenance margin applies to
    mark-to-market notional at the stressed price P_stress = P_entry * (1 - direction * a):
      - Short (direction = -1): price rises by `a` -> required ratio = a + mmr * (1 + a)
      - Long  (direction = +1): price drops by `a` -> required ratio = a + mmr * (1 - a)

    Note: replaces the symmetric approximation `a + mmr` with exact isolated-margin algebra.
    """
    if direction not in (-1, 1):
        raise ValueError("direction must be +1 (long) or -1 (short)")
    if not (math.isfinite(adverse_move) and math.isfinite(mmr)):
        raise ValueError("adverse_move and mmr must be finite")
    if adverse_move < 0.0 or mmr < 0.0:
        raise ValueError("adverse_move and mmr must be non-negative")
    if direction == 1 and adverse_move >= 1.0:
        return 1.0
    if direction == -1:
        return adverse_move + mmr * (1.0 + adverse_move)
    return adverse_move + mmr * (1.0 - adverse_move)


def max_safe_leverage_short(mae_quantile: float, mmr: float, safety_mult: float = 1.0) -> float:
    """Exact maximum isolated leverage L for a SHORT perp surviving `c * MAE` adverse rally."""
    if not (math.isfinite(mae_quantile) and math.isfinite(mmr) and math.isfinite(safety_mult)):
        raise ValueError("mae_quantile, mmr, and safety_mult must be finite")
    a = safety_mult * mae_quantile
    req = required_margin_ratio(a, mmr, direction=-1)
    return 1.0 / req if req > 0.0 else float("inf")


def max_safe_leverage_long(mae_quantile: float, mmr: float, safety_mult: float = 1.0) -> float:
    """Exact maximum isolated leverage L for a LONG perp surviving `c * MAE` adverse drop."""
    if not (math.isfinite(mae_quantile) and math.isfinite(mmr) and math.isfinite(safety_mult)):
        raise ValueError("mae_quantile, mmr, and safety_mult must be finite")
    a = safety_mult * mae_quantile
    req = required_margin_ratio(a, mmr, direction=+1)
    return 1.0 / req if req > 0.0 else float("inf")


def instant_available_collateral(
    exchange_cash: float,
    pledged_token_value: float,
    haircut: float,
    approved_credit_cap: float,
    recognized_unrealized_pnl: float = 0.0,
) -> float:
    """Immediate usable collateral invariant A_a for liquidation & entry checks.

    A_a = exchange_cash + min((1 - h) * V_pledged, approved_credit_cap) + uPnL.
    External unpledged tokens and in-transit wires MUST NOT be included until settled.
    """
    if not (0.0 <= haircut < 1.0):
        raise ValueError("haircut must be in [0, 1)")
    if pledged_token_value < 0.0 or approved_credit_cap < 0.0:
        raise ValueError("pledged_token_value and approved_credit_cap must be non-negative")
    oes_credit = min((1.0 - haircut) * pledged_token_value, approved_credit_cap)
    return exchange_cash + oes_credit + recognized_unrealized_pnl
