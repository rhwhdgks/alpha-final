"""Compare 0%, 2% and 5% cash targets on the common VolOnly/BUIDL idle-yield ledger.

Run with `python -m finda_perp.experiments.common_capital_buffer_audit`.
Writes results/runs/common_capital_carry/volonly_idle_only_buffer_audit.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments import common_capital_carry as carry
from finda_perp.strategies.common_capital import simulate_common_capital

OUTPUT = carry.OUT / "volonly_idle_only_buffer_audit.csv"


def run() -> Path:
    equities = carry.load_equity_inputs(carry.END)
    panels = {**carry.load_crypto_inputs(carry.END), **equities}
    closes = carry._calendar(equities)
    clock = next(iter(equities.values())).index
    timestamps = pd.Series(clock)
    token = carry.buidl_hourly_return(clock)
    wire_open = pd.Series(carry.build_fedwire_hourly_mask(timestamps), index=clock)
    rows = []
    for buffer in (0.0, 0.02, 0.05):
        book, _ = simulate_common_capital(panels, set(equities), token, wire_open, buffer=buffer, cap=0.15)
        balances = book[["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]]
        np.testing.assert_allclose(balances.sum(axis=1, skipna=False), book.nav, rtol=0, atol=1e-12)
        _, periods = carry._performance(book.nav, closes, book.rf_h, "volonly", "BUIDL")
        for period in periods:
            start = period["start_close"] - carry.HOUR
            stop = period["end_close"] - carry.HOUR
            hourly_nav = book.nav.loc[start:stop]
            # Cash spot uses its last official close between US equity auctions,
            # while the perp is revalued hourly; this path is not executable NAV.
            hourly_drawdown = hourly_nav / hourly_nav.cummax() - 1
            flows = book.loc[(book.index > start) & (book.index <= stop)]
            rows.append(
                {
                    "buffer_pct": buffer * 100,
                    "period": period["period"],
                    "period_ret": period["period_return_pct"],
                    "close_mdd": period["close_mdd_pct"],
                    "hourly_mdd": hourly_drawdown.min() * 100,
                    "margin_shortfall_hours": int((flows.margin_shortfall > 1e-12).sum()),
                    **carry._diagnostics(book, start, stop),
                }
            )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUT, index=False)
    return OUTPUT


if __name__ == "__main__":
    print(run())
