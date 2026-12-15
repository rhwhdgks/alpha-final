"""Measure the cost of waiting in Treasury tokens and the incremental P&L of carry."""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from finda_perp.collateral.token_reports import COMMON, START, STOP, hourly_returns, load_reports
from finda_perp.experiments.crypto_conference_validation import prepare_tiered_krestenko_schedules
from finda_perp.experiments.crypto_dynamic_collateral import HOURS_PER_YEAR, OUT, prepare_crypto_context
from finda_perp.experiments.crypto_net_carry import replay
from finda_perp.experiments.crypto_simple_carry import carry_panels, summarize

DIRECTORY = OUT.parent / "crypto_token_carry"
WINDOWS = (("usyc_launch", START, ("USYC",)), ("common", COMMON, ("USYC", "BUIDL")))
# Binance platform service fee is zero. External custody and recognition are scenarios.
# Retain the previous 25 bp and 2% assumptions, then vary one at a time.
TERMS = ((25, 2), (0, 2), (25, 0), (25, 5))


def custodian_hourly(bp):
    return np.expm1(np.log1p(bp / 1e4) / HOURS_PER_YEAR)


def waiting_nav(panels, token, wire, custody_h):
    """Keep the same cash target and transfer calendar, but send no paired orders."""
    flat = {symbol: panel.assign(enter_raw=False, exit_raw=False, enter=False, exit=False)
            for symbol, panel in panels.items()}
    book, orders = replay(flat, token, wire, oes=True, custody_h=custody_h)
    if len(orders) or book.crypto_short.ne(0).any() or book.margin_accrual_base.ne(0).any():
        raise AssertionError("Waiting benchmark opened a position")
    np.testing.assert_allclose(book.nav, book.cash + book.token, rtol=0, atol=1e-12)
    return book.nav


def waiting_comparison(strategy, passive, buffered, waiting):
    """All paths start at one. Report differences in cumulative percentage points."""
    if not all(strategy.index.equals(path.index) for path in (passive, buffered, waiting)):
        raise ValueError("Waiting and strategy horizons must match")
    cash_cost = 100 * (passive.iloc[-1] - buffered.iloc[-1])
    custody_cost = 100 * (buffered.iloc[-1] - waiting.iloc[-1])
    gain = 100 * (strategy.iloc[-1] - waiting.iloc[-1])
    net = 100 * (strategy.iloc[-1] - passive.iloc[-1])
    np.testing.assert_allclose(gain - cash_cost - custody_cost, net, rtol=0, atol=1e-10)
    return dict(buffered_cum_pct=100 * (buffered.iloc[-1] - 1),
                waiting_cum_pct=100 * (waiting.iloc[-1] - 1),
                buffer_cost_pp=cash_cost, custody_cost_pp=custody_cost,
                preparation_cost_pp=cash_cost + custody_cost,
                oes_vs_waiting_pp=gain, oes_vs_passive_pp=net)


def calculate(ctx, tiered, reports, start, window, names, terms=TERMS):
    end = STOP - pd.Timedelta(hours=1)
    wire = ctx["wire"].loc[start:end]
    clock = pd.date_range(start, end, freq="h")
    if not wire.index.equals(clock):
        raise ValueError("Incomplete market window")
    panels = carry_panels(ctx, tiered, start, end)
    # One USDT replay per window, shared by every token and every custody assumption.
    base, baseline_orders = replay(panels, pd.Series(0., index=clock), wire, oes=False)
    for name in names:
        token = hourly_returns(reports[name], clock)
        # No posted principal while waiting. A haircut has no effect on either control.
        waiting = {fee: waiting_nav(panels, token, wire, custodian_hourly(fee))
                   for fee in sorted({0} | {fee for fee, _ in terms})}
        for fee, haircut in terms:
            custody_h = custodian_hourly(fee)
            book, orders = replay(panels, token, wire, haircut=haircut / 100, custody_h=custody_h)
            tables = summarize(window, token, base, baseline_orders, book, orders, custody_h)
            nav = tables["nav"].set_index("hour_utc").drop(columns="window")
            total = (nav.iloc[-1] - 1) * 100
            net = token - custody_h
            fixed_idle = (base.idle_accrual_base * net).sum()
            fixed_margin = (base.margin_accrual_base * net).sum()
            np.testing.assert_allclose((total.fixed - total.usdt) / 100, fixed_idle + fixed_margin,
                                       atol=1e-12, rtol=0)
            np.testing.assert_allclose(book.idle_yield + book.margin_yield,
                                       (book.idle_accrual_base + book.margin_accrual_base) * net,
                                       atol=1e-12, rtol=0)
            summary = dict(
                window=window, start_utc=start, end_exclusive_utc=STOP, days=len(token) // 24,
                buffer_pct=5.0, initial_nav_usd=10_000_000.0,
                reports=int(token.ne(0).sum()), **total.add_suffix("_cum_pct"),
                fixed_vs_usdt_pp=total.fixed - total.usdt,
                oes_vs_usdt_pp=total.oes - total.usdt,
                **waiting_comparison(book.nav, nav.passive, waiting[0], waiting[fee]),
                fixed_idle_bp=fixed_idle * 1e4, fixed_margin_bp=fixed_margin * 1e4,
                usdt_liqs=int(base.liquidations.sum()), oes_liqs=int(book.liquidations.sum()),
                oes_mdd_pct=(book.nav / book.nav.cummax().clip(lower=1) - 1).min() * 100,
                oes_funding_pct=book.funding.sum() * 100, oes_trading_cost_pct=book.fees.sum() * 100,
                oes_net_yield_pct=(book.idle_yield + book.margin_yield).sum() * 100,
            )
            tables["period"] = pd.DataFrame([summary])
            tables["nav"]["token_return"] = token.to_numpy()
            tables["nav"]["buffered"] = waiting[0].to_numpy()
            tables["nav"]["waiting"] = waiting[fee].to_numpy()
            tags = dict(token=name, external_custody_bp=fee, haircut_pct=haircut)
            yield {key: df.assign(**tags) for key, df in tables.items()}


def run(directory=DIRECTORY):
    feeds, sources = load_reports()
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    pieces = defaultdict(list)
    for label, start, names in WINDOWS:
        for result in calculate(ctx, tiered, feeds, start, label, names):
            for key, frame in result.items():
                pieces[key].append(frame)
    tables = {key: pd.concat(parts, ignore_index=True) for key, parts in pieces.items()}
    tables["sources"] = sources
    tables["reports"] = pd.concat([f.assign(token=name) for name, f in feeds.items()], ignore_index=True)
    directory.mkdir(exist_ok=True, parents=True)
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    print(run()["period"].to_string(index=False))
