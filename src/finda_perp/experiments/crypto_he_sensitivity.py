"""Replay three He entry rules with unchanged AlphaL exits and execution costs."""
from __future__ import annotations

from itertools import product

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_conference_validation import (
    BINANCE_MMR_BRACKETS,
    _build_realistic_panels,
    _summarize_onledger_run,
    prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS, END, HOURS_PER_YEAR, OUT, START, prepare_crypto_context,
)
from finda_perp.strategies.arb_replication import FEE_TIERS, KAPPA_ANN
from finda_perp.strategies.common_capital import simulate_common_capital


def _entry_rule(rho: pd.Series, cost: pd.Series, mode: str) -> pd.Series:
    fee = sum(FEE_TIERS["low"])
    one_way = {"base": fee, "floor": fee + 0.0001, "impact2m": cost}[mode]
    return (rho.index.hour == 15) & rho.gt(2 * KAPPA_ANN * one_way).fillna(False)


def run_he_sensitivity() -> pd.DataFrame:
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    windows = [
        ("Main", pd.Timestamp("2024-04-01 00:00Z"), END),
        ("Stress", START, pd.Timestamp("2024-03-31 23:00Z")),
    ]
    rows = []
    for window, start, end in windows:
        token = ctx["token_h"].loc[start:end]
        wire = ctx["wire"].loc[start:end]
        years = len(token) / HOURS_PER_YEAR
        passive = ((1.0 + token).prod() ** (1.0 / years) - 1.0) * 100.0
        for clock, mode in product(("hour_pre_open", "raw_ms_offset"), ("base", "floor", "impact2m")):
            panels = _build_realistic_panels(
                ctx, tiered, "kr_fedwire", True, start, end, signal_mode="he_daily",
                use_raw_funding_events=clock == "raw_ms_offset",
            )
            for symbol, panel in panels.items():
                rho = ctx["he_signals"][symbol].loc[start:end, "rho"]
                cost = ctx["ou_signals"][symbol].loc[start:end, "c_oneway"]
                raw = _entry_rule(rho, cost, mode)
                enter = raw & tiered["feasible_schedules"]["kr_fedwire"][symbol].loc[start:end]
                if mode == "base":
                    pd.testing.assert_series_equal(panel.enter_raw, raw, check_names=False)
                    pd.testing.assert_series_equal(panel.enter, enter, check_names=False)
                else:
                    panel["enter_raw"] = raw
                    panel["enter"] = enter
            book, orders = simulate_common_capital(
                panels, set(), token, wire, buffer=0.05, cap=0.25,
                margin_haircut=0.02, margin_yield_on=True, margin_yield_equities=True,
                custody_fee_hourly=float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR)),
                rebalance_deadband=0.20, emergency_deleverage_on=True,
                mmr_brackets=BINANCE_MMR_BRACKETS, aum_usd=10e6,
                on_ledger_impact_aum=10e6, impact_y=0.7,
                release_collateral_to_token_when_wire_closed=True,
            )
            np.testing.assert_allclose(book[ACCT_COLS].sum(axis=1), book.nav, rtol=0, atol=1e-9)
            row = _summarize_onledger_run(
                book, orders, None, years, passive, window, "Krestenko_Fedwire_AlphaL"
            )
            rows.append({
                "period": window, "ordering": clock, "mode": mode,
                "raw": sum(p.enter_raw.sum() for p in panels.values()),
                **{k: row[k] for k in (
                    "active_pct", "n_entries", "oes_onledger10m_cagr_pct", "passive_cagr_pct",
                    "liqs", "total_cost_pct", "ann_turnover_x", "mdd_onledger10m_pct",
                )},
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = run_he_sensitivity()
    OUT.mkdir(parents=True, exist_ok=True)
    results.to_csv(OUT / "crypto_onledger_he_entry_sensitivity.csv", index=False)
    print(results.to_string(index=False))
