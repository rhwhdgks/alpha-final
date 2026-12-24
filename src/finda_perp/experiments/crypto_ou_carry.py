"""Replay the single funding benchmark with the existing OU signal and collateral policy."""
from __future__ import annotations

import pandas as pd

from finda_perp.experiments.crypto_conference_validation import (
    _assert_raw_signal_identity, _build_realistic_panels, _fixed_order_attribution,
    _summarize_onledger_run, prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    HOURS_PER_YEAR, OUT, _paired_block_bootstrap, prepare_crypto_context,
)
from finda_perp.experiments.crypto_net_carry import WINDOWS, holding_periods, replay
from finda_perp.strategies.net_carry import CUSTODY_H

DIRECTORY = OUT.parent / "crypto_ou_carry"
SIGNAL = "ou_cost_amort"
POLICY = "Krestenko_Fedwire_AlphaL"


def run_window(ctx, tiered, window, start, end):
    token = ctx["token_h"].loc[start:end]
    wire = ctx["wire"].loc[start:end]
    panels = _build_realistic_panels(
        ctx, tiered, "kr_fedwire", True, start, end,
        signal_mode=SIGNAL, use_raw_funding_events=True,
    )
    _assert_raw_signal_identity(panels, ctx, start, end, signal_mode=SIGNAL)
    base, _ = replay(panels, token, wire, oes=False)
    book, orders = replay(panels, token, wire, oes=True)
    years = len(token) / HOURS_PER_YEAR
    passive = (1 + token).cumprod()
    summary = _summarize_onledger_run(
        book, orders, base, years, (passive.iloc[-1] ** (1 / years) - 1) * 100, window, POLICY,
    )
    # Interest attribution freezes the zero-yield balances. The OES replay can resize.
    attribution = _fixed_order_attribution(base, token, CUSTODY_H, years, window, POLICY)
    holdings = holding_periods(orders)
    opened = pd.to_datetime(holdings.opened, utc=True)
    summary.update(
        entry_days=opened.dt.normalize().nunique(),
        entry_months=opened.dt.strftime("%Y-%m").nunique(),
    )
    paired = [
        dict(window=window, block_days=days, **_paired_block_bootstrap(
            book.nav, passive, orders, orders.iloc[:0], block_days=days, cagr_decimals=6))
        for days in (5, 30)
    ]
    nav = pd.DataFrame({"usdt": base.nav, "oes": book.nav, "passive": passive})
    return {
        "performance": pd.DataFrame([summary]),
        "attribution": pd.DataFrame([attribution]),
        "holdings": holdings.assign(window=window),
        "paired_vs_passive": pd.DataFrame(paired),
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
    for name in ("performance", "attribution", "paired_vs_passive"):
        print(results[name].to_string(index=False))
