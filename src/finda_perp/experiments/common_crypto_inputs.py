"""Hourly crypto inputs for the common-capital, order-time carry ledger."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.crypto_carry_overlay import (
    SYMBOLS,
    _extend_crypto_panels,
    _repair_missing_study_marks,
)
from finda_perp.strategies.arb_replication import (
    FEE_TIERS,
    HOURS_PER_YEAR,
    KAPPA_ANN,
    compute_rho,
)
from finda_perp.strategies.carry_sim import compute_vol_only_leverage_schedule


def load_crypto_inputs(end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """Expose observed open fills, pre-fill funding and post-fill OHLC risk/valuation.

    The index identifies the hourly bar open. Entry, exit and leverage use the
    previous Binance bar's final observation. `trade` and `rebalance` indicate
    eligible opens; elapsed time since the account's last resize, pending spot
    liquidation, cooldown, Fedwire and spendable cash depend on account state.
    A short carried into the bar receives its opening funding event. An opening
    fill cannot collect that event. Test mark_open before fills and mark_high
    after them. The comparable crypto sleeve values the short at perp_value
    (the traded close); mark is the separately observed closing mark.
    """
    start = pd.Timestamp("2026-05-16", tz="UTC")
    end = pd.to_datetime(end, utc=True)
    if end < start or end != end.floor("h"):
        raise ValueError("Expected an hourly bar start in the crypto study window")
    clock = pd.date_range(start, end, freq="h", name="time")
    histories = load_asset_panels()
    if set(histories) != set(SYMBOLS):
        raise FileNotFoundError("Missing crypto price/funding panel")
    _extend_crypto_panels(histories, end)
    spot_fee, perp_fee = FEE_TIERS["low"]
    threshold = KAPPA_ANN * 2 * (spot_fee + perp_fee)
    result = {}
    for symbol, history in histories.items():
        history, _ = _repair_missing_study_marks(history, symbol, start - pd.Timedelta(hours=1), end)
        history = history.set_index("time")
        window = history.loc[start:end]
        if not window.index.equals(clock):
            raise ValueError(f"Incomplete hourly grid for {symbol}")
        prices = window[["S_open", "S_close", "F_open", "F_close", "M_open", "M_high", "M_close"]]
        if not (np.isfinite(prices) & prices.gt(0)).all().all():
            raise ValueError(f"Missing trade or mark price for {symbol}")
        funding = window.has_funding
        settled = window.loc[funding, ["funding_mark", "fr"]]
        if not np.isfinite(settled).all().all() or not settled.funding_mark.gt(0).all():
            raise ValueError(f"Invalid funding settlement for {symbol}")
        if not np.isfinite(window.dtb3).all():
            raise ValueError(f"Missing risk-free observation for {symbol}")

        rho = compute_rho(window.S_close, window.F_close, window.dtb3).shift(1)
        leverage = (
            pd.Series(
                compute_vol_only_leverage_schedule(history, k_sigma=5.0, l_max=4.0),
                index=history.index,
            )
            .shift(1)
            .loc[clock]
        )
        result[symbol] = pd.DataFrame(
            {
                "decision_ts": clock - pd.Timedelta(milliseconds=1),
                "fill_ts": clock,
                "decision_spot": history.S_close.shift(1).loc[clock],
                "decision_perp": history.F_close.shift(1).loc[clock],
                "decision_mark": history.M_close.shift(1).loc[clock],
                "spot": window.S_open,
                "perp": window.F_open,
                "mark": window.M_close,
                "mark_open": window.M_open,
                "mark_high": window.M_high,
                "spot_value": window.S_close,
                "perp_value": window.F_close,
                "funding_cash_per_short_unit": (settled.funding_mark * settled.fr).reindex(
                    clock, fill_value=0.0
                ),
                "dividend_per_unit": 0.0,
                "enter": rho.gt(threshold),
                "exit": rho.le(0),
                "trade": True,
                "rebalance": True,
                "fill_at_close": False,
                "leverage": leverage,
                "spot_fee": spot_fee,
                "perp_fee": perp_fee,
                "mmr": 0.005,
                "rf_h": window.dtb3 / HOURS_PER_YEAR,
            },
            index=clock,
        )
    return result
