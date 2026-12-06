"""Order-time inputs for US equity spot/perpetual carry on the common capital ledger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments.equity_carry_overlay import START, invested_equity_symbols
from finda_perp.strategies.equity_carry_sim import (
    HOURS_PER_YEAR,
    EquityCarryConfig,
    compute_equity_vol_cap_schedule,
    load_equity_carry_panel,
    next_equity_settlement_time,
)


def load_equity_inputs(end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Build VolOnly inputs indexed by the beginning of each UTC mark bar.

    At the opening of a US closing-auction bar, decision prices are the last
    published stock close and the current opening futures trade and mark. The
    two submitted quantities fill at the end of that bar, after funding and
    the intrabar mark-high check. Off-session stock valuation uses the last
    published close. Off-session stock execution prices remain missing.

    Aggregate funding includes special dividend adjustments. The exact ordered
    event list is supplied for liquidation checks around individual payments.
    The ordinary ex-date stock dividend is a separate receivable.
    """
    end = pd.Timestamp(end)
    if end.tzinfo is None or end < START or end != end.floor("h"):
        raise ValueError("end must be a timezone-aware hourly bar at or after the study start")
    end = end.tz_convert("UTC")
    expected = pd.date_range(START, end, freq="h")
    cfg = EquityCarryConfig(leverage=4.0, use_vol_cap=True)
    panels = {}
    for symbol in invested_equity_symbols():
        history = load_equity_carry_panel(symbol).set_index("time")
        vol = compute_equity_vol_cap_schedule(
            history,
            k_sigma=cfg.vol_k_sigma,
            mmr=cfg.mmr,
            vol_window_hours=cfg.vol_window_hours,
            min_periods=cfg.vol_min_periods,
            l_max=cfg.vol_l_max,
        )
        history["decision_leverage"] = pd.Series(vol, index=history.index).shift(1)
        history["decision_spot"] = history.S_mtm.shift(1)
        source = history.loc[START:end]
        if not source.index.equals(expected):
            raise ValueError(f"Incomplete hourly equity grid for {symbol}")
        auction = source.is_us_close
        signal = source.ann_fr_7d_lag
        available = source.index.to_series()
        fill = (available + pd.Timedelta(hours=1)).where(auction)
        out = pd.DataFrame(index=source.index)
        out["spot"] = source.S_close_obs
        out["perp"] = source.F_close
        out["perp_value"] = source.F_close
        out["mark"] = source.M_close
        out["spot_value"] = source.S_mtm
        out["decision_spot"] = source.decision_spot
        out["decision_perp"] = source.F_open
        out["decision_mark"] = out["mark_open"] = source.M_open
        out["mark_high"] = source.M_high
        out["funding_cash_per_short_unit"] = source.fr_usd_per_unit
        out["funding_events"] = source.funding_events
        out["dividend_per_unit"] = source.dividend * (1.0 - cfg.dividend_withholding)
        out["enter"] = auction & signal.gt(cfg.enter_ann_fr)
        out["exit"] = auction & signal.le(cfg.exit_ann_fr)
        out["trade"] = auction
        out["rebalance"] = auction
        out["leverage"] = source.decision_leverage
        out["spot_fee"] = cfg.spot_fee
        out["perp_fee"] = cfg.perp_fee
        out["mmr"] = cfg.mmr
        out["liq_spot_fee"] = cfg.taker_spot_liq + cfg.liq_slip
        out["rf_h"] = source.dtb3 / HOURS_PER_YEAR
        out["is_us_close"] = auction
        out["decision_ts"] = available.where(auction)
        out["fill_ts"] = fill
        out["settlement_ts"] = fill.map(next_equity_settlement_time, na_action="ignore")
        out["dividend_pay_ts"] = (available + pd.Timedelta(days=cfg.div_pay_delay_days)).where(
            out.dividend_per_unit.gt(0)
        )
        if (
            not np.isfinite(
                out.loc[auction, ["spot", "perp", "mark", "decision_perp", "decision_spot", "decision_mark"]]
            )
            .all()
            .all()
        ):
            raise ValueError(f"Incomplete auction price for {symbol}")
        panels[symbol] = out
    return panels
