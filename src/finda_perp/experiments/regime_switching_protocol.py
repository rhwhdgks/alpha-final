"""Frozen prospective-only protocol for M2 Causal Regime-Switching Meta-Ledger.

PURPOSE & STATISTICAL GUARDRAIL:
  This module freezes the 3-state operational regime-switching protocol BEFORE
  prospective forward tracking begins (`PROSPECTIVE_ONLY = True`). Because the
  2021-04 .. 2026-10 historical window has already been inspected across earlier
  funding/carry studies, this protocol MUST NOT be tuned or claimed as an
  out-of-sample backtest discovery on historical data.

THREE OPERATIONAL STATES (eliminating preparation-cost double counting):
  1. PASSIVE_USYC:
       100% USYC, 0% cash buffer, 0bp OES custody fee. Default state when the
       crypto funding regime does not cover USYC yield + switching hurdle.
  2. WAITING_OES:
       (1 - b_t*) USYC + b_t* cash buffer under OES custody, armed for OU carry
       entries. Preparation cost (cash drag + OES custody) accrues ONLY in
       WAITING_OES and ACTIVE_OU_CARRY, never in PASSIVE_USYC.
  3. ACTIVE_OU_CARRY:
       OU cost-amortized carry overlay (`ou_cost_amort`) + Krestenko Fedwire
       `AlphaL` leverage/solvency policy on top of OES USYC collateral.

STRICT CAUSALITY RULES (all day `d` decisions depend strictly on `<= d - 1`):
  - Trailing 30-day equal-weight mean annualized funding rate is shifted by 1 day (`shift(1)`).
  - USYC yield and `has_open_carry_position` snapshot are ALSO shifted by 1 day (`shift(1)`),
    preventing any same-day close-position look-ahead.
  - Missing/NaN spread days reset consecutive confirmation counters rather than carrying stale state.
  - Input index MUST be a contiguous UTC daily calendar (`freq="D"`).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


PROSPECTIVE_ONLY: bool = True
PROTOCOL_VERSION: str = "1.0.1-frozen"
FORWARD_START_UTC: str = "2026-12-24T00:00:00+00:00"


class MetaState(str, Enum):
    PASSIVE_USYC = "PASSIVE_USYC"
    WAITING_OES = "WAITING_OES"
    ACTIVE_OU_CARRY = "ACTIVE_OU_CARRY"


@dataclass(frozen=True)
class RegimeSwitchingSpec:
    funding_lookback_days: int = 30
    enter_hurdle_ann: float = 0.0200          # +200 bp/yr over net USYC yield
    exit_hurdle_ann: float = 0.0050           # +50 bp/yr over net USYC yield (150bp hysteresis)
    enter_confirm_days: int = 7               # 7 consecutive UTC days above enter hurdle
    exit_confirm_days: int = 14               # 14 consecutive UTC days below exit hurdle
    settlement_delay_fedwire_days: int = 1    # Next open Fedwire business day settlement
    one_way_switch_cost_bp: float = 0.0       # Circle USYC mint/redeem 0bp <= $1M/day; set >0 if > $1M/day
    oes_custody_bp_ann: float = 25.0          # Accrues ONLY in WAITING_OES & ACTIVE_OU_CARRY
    passive_custody_bp_ann: float = 0.0       # Zero OES custody fee in PASSIVE_USYC
    passive_cash_buffer: float = 0.0          # 0% cash buffer in PASSIVE_USYC


FROZEN_REGIME_SPEC = RegimeSwitchingSpec()


def evaluate_daily_regime_states(
    daily_mean_funding_apr: pd.Series,
    daily_usyc_apr: pd.Series,
    fedwire_open_day: pd.Series,
    has_open_carry_position: pd.Series | None = None,
    spec: RegimeSwitchingSpec = FROZEN_REGIME_SPEC,
    forward_start_utc: str = FORWARD_START_UTC,
) -> pd.DataFrame:
    """Strictly causal daily state machine for prospective forward logging.

    Decision at day `d` uses ONLY completed prior-day observations through `d - 1`
    (`shift(1)` applied to funding, USYC yield, AND `has_open_carry_position`).
    Pending OES arming/disarming transitions settle only on Fedwire-open days after
    `settlement_delay_fedwire_days`, and record daily custody and switching fee accruals.
    """
    idx = daily_mean_funding_apr.index
    if (
        not isinstance(idx, pd.DatetimeIndex)
        or not len(idx)
        or idx.tz is None
        or str(idx.tz) != "UTC"
        or not idx.is_unique
        or not (idx == idx.normalize()).all()
        or not idx.equals(pd.date_range(idx[0], periods=len(idx), freq="D", tz="UTC"))
    ):
        raise ValueError("Inputs must share a contiguous UTC midnight daily DatetimeIndex")
    if not idx.equals(daily_usyc_apr.index) or not idx.equals(fedwire_open_day.index):
        raise ValueError("All daily inputs must share an identical DatetimeIndex")
    if fedwire_open_day.isna().any():
        raise ValueError("fedwire_open_day cannot contain NaN")
    if has_open_carry_position is None:
        has_open_lag = pd.Series(False, index=idx, dtype=bool)
    else:
        if not idx.equals(has_open_carry_position.index):
            raise ValueError("has_open_carry_position index mismatch")
        if has_open_carry_position.isna().any():
            raise ValueError("has_open_carry_position cannot contain NaN")
        # Strictly causal: day `d` sees prior-day completed end-of-day position snapshot only
        has_open_lag = has_open_carry_position.astype(bool).shift(1, fill_value=False)

    # Strictly causal prior-day trailing averages (day d sees <= d - 1 only)
    f_roll = (
        daily_mean_funding_apr.astype(float)
        .rolling(spec.funding_lookback_days, min_periods=spec.funding_lookback_days)
        .mean()
        .shift(1)
    )
    y_lag = daily_usyc_apr.astype(float).shift(1)
    spread = f_roll - y_lag
    fwd_ts = pd.Timestamp(forward_start_utc)

    state = MetaState.PASSIVE_USYC
    consec_above = 0
    consec_below = 0
    pending_target: MetaState | None = None
    pending_fedwire_left = 0

    rows = []
    for d in idx:
        in_prosp = bool(d >= fwd_ts)
        fw_open = bool(fedwire_open_day.loc[d])
        open_pos = bool(has_open_lag.loc[d])
        sp = float(spread.loc[d]) if pd.notna(spread.loc[d]) else float("nan")
        switch_cost_today = 0.0

        # Strictly enforce PROSPECTIVE_ONLY: pre-start history may warm up the 30-day rolling funding
        # mean, but MUST NEVER execute state transitions, arm OES, or accrue switching/custody costs.
        if PROSPECTIVE_ONLY and not in_prosp:
            rows.append(
                {
                    "date_utc": d,
                    "in_prospective_window": False,
                    "prior_30d_spread_apr": sp,
                    "fedwire_open": fw_open,
                    "prior_day_open_position": open_pos,
                    "state": MetaState.PASSIVE_USYC.value,
                    "oes_custody_active": False,
                    "oes_custody_fee_bp_day": 0.0,
                    "switch_cost_bp_day": 0.0,
                    "pending_target": "",
                }
            )
            continue

        # Settle pending transfer if Fedwire is open and delay has elapsed
        if pending_target is not None and fw_open:
            pending_fedwire_left -= 1
            if pending_fedwire_left <= 0:
                if pending_target == MetaState.PASSIVE_USYC and open_pos:
                    # Never disarm OES while prior-day snapshot shows an open carry position
                    pending_fedwire_left = 1
                else:
                    if pending_target != state:
                        switch_cost_today = float(spec.one_way_switch_cost_bp)
                    state = pending_target
                    pending_target = None
                    consec_above = 0
                    consec_below = 0

        effective_state = MetaState.ACTIVE_OU_CARRY if (state != MetaState.PASSIVE_USYC and open_pos) else state
        oes_active = effective_state != MetaState.PASSIVE_USYC
        custody_bp_day = (spec.oes_custody_bp_ann if oes_active else spec.passive_custody_bp_ann) / 365.0

        # Update consecutive confirmation counters; NaN resets counters rather than preserving stale runs
        if pd.isna(sp):
            consec_above = 0
            consec_below = 0
        elif sp > spec.enter_hurdle_ann:
            consec_above += 1
            consec_below = 0
        elif sp < spec.exit_hurdle_ann:
            consec_below += 1
            consec_above = 0
        else:
            consec_above = 0
            consec_below = 0

        # Queue new transition if none is pending
        if pending_target is None:
            if state == MetaState.PASSIVE_USYC and consec_above >= spec.enter_confirm_days:
                pending_target = MetaState.WAITING_OES
                pending_fedwire_left = max(1, int(spec.settlement_delay_fedwire_days))
            elif state == MetaState.WAITING_OES and (not open_pos) and consec_below >= spec.exit_confirm_days:
                pending_target = MetaState.PASSIVE_USYC
                pending_fedwire_left = max(1, int(spec.settlement_delay_fedwire_days))

        rows.append(
            {
                "date_utc": d,
                "in_prospective_window": in_prosp,
                "prior_30d_spread_apr": sp,
                "fedwire_open": fw_open,
                "prior_day_open_position": open_pos,
                "state": effective_state.value,
                "oes_custody_active": oes_active,
                "oes_custody_fee_bp_day": round(custody_bp_day, 6),
                "switch_cost_bp_day": round(switch_cost_today, 4),
                "pending_target": pending_target.value if pending_target is not None else "",
            }
        )
    return pd.DataFrame(rows).set_index("date_utc")
