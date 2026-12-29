"""Continuously target matched spot-long/perp-short positions under the existing risk policy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_conference_validation import (
    _assert_raw_signal_identity, _build_realistic_panels, _fixed_order_attribution,
    _funding_attribution, _summarize_onledger_run, prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    HOURS_PER_YEAR, OUT, _paired_block_bootstrap, prepare_crypto_context,
)
from finda_perp.experiments.crypto_net_carry import WINDOWS, holding_periods, replay
from finda_perp.strategies.net_carry import CUSTODY_H

DIRECTORY = OUT.parent / "crypto_simple_carry"
POLICY = "Krestenko_Fedwire_AlphaL"
SIGNAL = "simple_carry"


def carry_panels(ctx, tiered, start, end):
    panels = _build_realistic_panels(
        ctx, tiered, "kr_fedwire", True, start, end,
        signal_mode=SIGNAL, use_raw_funding_events=True,
    )
    _assert_raw_signal_identity(panels, ctx, start, end, signal_mode=SIGNAL)
    return panels


def run_window(ctx, tiered, window, start, end):
    token = ctx["token_h"].loc[start:end]
    wire = ctx["wire"].loc[start:end]
    panels = carry_panels(ctx, tiered, start, end)
    base, usdt_orders = replay(panels, token, wire, oes=False)
    book, orders = replay(panels, token, wire, oes=True)
    return summarize(window, token, base, usdt_orders, book, orders)


def summarize(window, token, base, usdt_orders, book, orders, custody_h=CUSTODY_H):
    if not base.index.equals(token.index) or not book.index.equals(token.index):
        raise ValueError("Mismatched ledger and yield hours")
    years = len(token) / HOURS_PER_YEAR
    passive = (1 + token).cumprod()
    # Freeze USDT orders and principal. Interest never funds a subsequent trade here.
    fixed = base.nav + ((base.idle_accrual_base + base.margin_accrual_base) * (token - custody_h)).cumsum()
    nav = pd.DataFrame(dict(usdt=base.nav, fixed=fixed, oes=book.nav, passive=passive))
    cagr = 100 * (nav.iloc[-1] ** (1 / years) - 1)
    attr = _fixed_order_attribution(base, token, custody_h, years, window, POLICY)
    np.testing.assert_allclose(cagr.fixed, attr["full_oes_fixed_path_cagr_pct"], rtol=0, atol=0.005)
    summary = _summarize_onledger_run(book, orders, base, years, cagr.passive, window, POLICY)
    summary.update(
        fixed_cagr_pct=cagr.fixed, fixed_vs_usdt_pp=cagr.fixed - cagr.usdt,
        usdt_liqs=usdt_orders.kind.eq("liquidation").sum(),
        usdt_mdd_pct=100 * (base.nav / base.nav.cummax().clip(lower=1) - 1).min(),
    )
    funding = _funding_attribution(book, token, window, SIGNAL, POLICY, 1e7, allow_zero_exposure=True)
    paired = [
        dict(window=window, comparison=f"oes_vs_{label}", block_days=days,
             **_paired_block_bootstrap(book.nav, nav[label], orders, other_orders,
                                       block_days=days, cagr_decimals=6))
        for label, other_orders in (("passive", orders.iloc[:0]), ("usdt", usdt_orders))
        for days in (5, 30)
    ]
    holdings = pd.concat([
        holding_periods(o).assign(collateral=arm)
        for arm, o in (("usdt", usdt_orders), ("oes", orders))
    ], ignore_index=True)
    return {
        "performance": pd.DataFrame([summary]),
        "attribution": pd.DataFrame([attr]),
        "funding": pd.DataFrame([funding]),
        "paired": pd.DataFrame(paired),
        "holdings": holdings.assign(window=window),
        "nav": nav.assign(window=window).rename_axis("hour_utc").reset_index(),
    }


def run(directory=DIRECTORY):
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    runs = [run_window(ctx, tiered, *spec) for spec in WINDOWS if spec[0] in ("Main", "Stress")]
    directory.mkdir(parents=True, exist_ok=True)
    tables = {}
    for key in runs[0]:
        tables[key] = pd.concat([result[key] for result in runs], ignore_index=True)
        tables[key].to_csv(directory / f"{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    results = run()
    for name in ("performance", "attribution", "funding", "paired"):
        print(results[name].to_string(index=False))
