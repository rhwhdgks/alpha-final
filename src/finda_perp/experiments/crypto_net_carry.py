"""Run the fixed daily net-carry specification in audit log §15; no parameter search."""
from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments import carry_november_data as nov
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.crypto_conference_validation import (
    BINANCE_MMR_BRACKETS, _build_realistic_panels, _fixed_order_attribution,
    _summarize_onledger_run, prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS, END, HOURS_PER_YEAR, OUT, START, SYMBOLS, _paired_block_bootstrap,
    prepare_crypto_context,
)
from finda_perp.strategies.arb_replication import FEE_TIERS
from finda_perp.strategies.common_capital import simulate_common_capital
from finda_perp.strategies.net_carry import (
    CUSTODY_H, DAY, apply_rule, daily_observations, net_rule, walk_forward,
)

DIRECTORY = OUT.parent / "crypto_net_carry"
WINDOWS = (
    ("Main", pd.Timestamp("2024-04-01", tz="UTC"), END),
    ("Stress", START, pd.Timestamp("2024-03-31 23:00Z")),
    ("November", nov.START, nov.CLOCK[-1]),
)


def holding_periods(orders):
    """One episode per symbol from successful entry until the short is fully closed."""
    active = {}
    rows = []
    for o in orders.itertuples():
        if o.kind in ("rejected", "unwind"):
            continue
        if o.kind == "enter":
            if o.symbol in active or o.short_target <= 0:
                raise ValueError("Duplicate or empty entry")
            active[o.symbol] = o.fill_ts
        elif o.short_before > 0 and o.short_target == 0:
            entry = active.pop(o.symbol)
            rows.append((o.symbol, entry, o.fill_ts, o.kind, (o.fill_ts - entry).total_seconds() / 3600))
    if active:
        raise ValueError("Open inventory after terminal close")
    return pd.DataFrame(rows, columns=["symbol", "opened", "closed", "reason", "hours"])


def replay(panels, token, wire, oes=True, fee_tier="low", *, haircut=0.02, custody_h=CUSTODY_H):
    market = panels
    if fee_tier != "low":
        sf, pf = FEE_TIERS[fee_tier]
        market = {s: p.assign(spot_fee=sf, perp_fee=pf) for s, p in panels.items()}
    book, orders = simulate_common_capital(
        market, set(), token if oes else token * 0, wire, buffer=0.05, cap=0.25,
        margin_haircut=haircut if oes else 0, margin_yield_on=oes,
        custody_fee_hourly=custody_h if oes else 0, rebalance_deadband=0.20,
        emergency_deleverage_on=True, mmr_brackets=BINANCE_MMR_BRACKETS,
        aum_usd=1e7, on_ledger_impact_aum=1e7, impact_y=0.7,
        release_collateral_to_token_when_wire_closed=oes,
    )
    np.testing.assert_allclose(book[ACCT_COLS].sum(axis=1), book.nav, rtol=0, atol=1e-9)
    planned = orders[orders.kind.isin(["enter", "exit", "resize", "emergency_deleverage"])]
    if not (planned.decision_ts < planned.fill_ts).all():
        raise ValueError("Noncausal execution")
    return book, orders


def forecast_errors(day, end):
    # Do not score a target that crosses the end of its reporting window.
    valid = day.loc[day.index + DAY <= end].dropna(
        subset=["pred_funding", "pred_convergence", "funding_24h", "convergence_24h"])
    funding = valid.funding_24h
    basis = valid.convergence_24h
    for leg, realized, estimate, naive in (
        ("funding", funding, valid.pred_funding, valid.prior_funding),
        ("basis", basis, valid.pred_convergence, 0.0),
        ("gross", funding + basis, valid.pred_funding + valid.pred_convergence, valid.prior_funding),
    ):
        for model, pred in (("pooled", estimate), ("prior_funding_no_convergence", naive)):
            error = (pred - realized) * 1e4
            yield dict(leg=leg, model=model, n=len(error), mae_bp=error.abs().mean(),
                       rmse_bp=np.sqrt((error**2).mean()))


def prepare_market():
    histories, events, sources = nov.with_november(load_asset_panels())
    ctx = prepare_crypto_context(end=nov.CLOCK[-1], histories=histories, raw_events=events)
    tier = prepare_tiered_krestenko_schedules(ctx, histories=histories)
    return ctx, tier, histories, events, sources


def prepare():
    ctx, tier, histories, events, sources = prepare_market()
    obs = pd.concat([daily_observations(histories[s], events[s]).assign(symbol=s) for s in SYMBOLS])
    forecasts = walk_forward(obs, START)
    return ctx, tier, forecasts, sources, histories


def funding_by_source(panels, histories, orders, book):
    """Reconcile net-carry funding by the price used, with quantities fixed.

    The replay records liquidation and opening orders at the same timestamp.
    Without a liquidation-phase identifier we cannot disambiguate those cases.
    """
    if orders.kind.eq("liquidation").any():
        # Preserve the performance report even when this auxiliary attribution
        # cannot distinguish a gap liquidation from a post-payment liquidation.
        return pd.DataFrame([dict(source="unresolved_liquidation",
                                  events=sum(p.funding_events.map(len).sum() for p in panels.values()),
                                  held=np.nan, funding_nav=book.funding.sum(), at_perp_open_nav=np.nan)])
    pieces = []
    for sym, panel in panels.items():
        h = histories[sym].set_index("time").loc[panel.index]
        events = h[h.has_funding]
        ticks = panel.funding_events.loc[events.index]
        ts = events.index + pd.to_timedelta([t[0][0] for t in ticks], unit="ms")
        # At offset zero the ledger pays before opening trades. For later events
        # the same bar's opening trades (including partial reductions) have filled.
        filled = orders[(orders.symbol == sym) & ~orders.kind.isin(["rejected", "unwind"])]
        qty = np.zeros(len(ts))
        if not filled.empty:
            fills = pd.DatetimeIndex(filled.fill_ts)
            if not fills.is_monotonic_increasing:
                raise ValueError("Unsorted fill clock")
            qty = np.r_[0., filled.short_target.to_numpy()][fills.searchsorted(ts, side="left")]
        price = np.array([t[0][2] for t in ticks])
        source = np.where(events.funding_mark.notna(), "settlement",
                          np.where(events.M_open.notna(), "mark_open", "perp_open"))
        flow = qty * events.fr * price
        pieces.append(pd.DataFrame(dict(source=source, held=qty > 0, flow=flow,
                                        perp_price_flow=qty * events.fr * events.F_open)))
    detail = pd.concat(pieces)
    np.testing.assert_allclose(detail.flow.sum(), book.funding.sum(), rtol=0, atol=1e-10)
    return detail.groupby("source").agg(events=("held", "size"), held=("held", "sum"),
                                        funding_nav=("flow", "sum"),
                                        at_perp_open_nav=("perp_price_flow", "sum")).reset_index()


def original_holds(common, token, wire, window):
    """Descriptive duration check under the original hourly ordering, outside model selection."""
    for signal in ("zero_cross", "he_daily", "ou_cost_amort"):
        panels = _build_realistic_panels(*common, signal_mode=signal)
        _, orders = replay(panels, token, wire)
        yield holding_periods(orders).assign(window=window, policy=signal)


def compare_window(window, token, wire, histories, net, alternative, primary, control):
    """Apply identical portfolio, attribution and inference rules at either cadence."""
    rows, paired, episodes = [], [], []
    years = len(token) / HOURS_PER_YEAR
    passive = (1 + token).cumprod()
    annualize = window != "November"
    exponent = 1 / years if annualize else 1.0
    benchmark = (passive.iloc[-1]**exponent - 1) * 100
    base, _ = replay(net, token, wire, oes=False)
    attr = _fixed_order_attribution(base, token, CUSTODY_H, years, window, primary)
    net_income = (base.idle_accrual_base + base.margin_accrual_base) @ (token - CUSTODY_H)
    fixed = dict(
        window=window, unit="CAGR" if annualize else "cumulative",
        passive_pct=benchmark, usdt_pct=(base.nav.iloc[-1]**exponent - 1) * 100,
        fixed_yield_pct=((base.nav.iloc[-1] + net_income)**exponent - 1) * 100,
        **{k: attr[k] for k in ("idle_yield_cum_bp", "margin_yield_cum_bp", "margin_share_pct")},
    )
    navs = {"passive": passive, "usdt": base.nav}
    for name, panels, fee in ((primary, net, "low"), (control, alternative, "low"), ("medium", net, "medium")):
        book, orders = replay(panels, token, wire, fee_tier=fee)
        navs[name] = book.nav
        if name == primary and not orders.empty:
            entries = orders[orders.kind == "enter"]
            for trade in entries.itertuples():
                if not panels[trade.symbol].at[trade.fill_ts, "enter"]:
                    raise AssertionError("Entry without a signal")
        stats = _summarize_onledger_run(book, orders, None, years, 0, window, name)
        holds = holding_periods(orders)
        episodes.append(holds.assign(window=window, policy=name))
        pnl = (book.nav.iloc[-1]**exponent - 1) * 100
        rows.append(dict(
            window=window, policy=name, unit="CAGR" if annualize else "cumulative",
            return_pct=pnl, passive_pct=benchmark, excess_pp=pnl - benchmark,
            mdd_pct=stats["mdd_onledger10m_pct"], liquidations=stats["liqs"],
            entries=len(holds), over_24h=holds.hours.gt(24).sum(), median_days=holds.hours.median()/24,
            terminal=holds.reason.eq("terminal").sum(), active_pct=stats["active_pct"],
            fees_cum_pct=stats["total_cost_pct"], turnover_annual_x=stats["ann_turnover_x"],
            funding_cum_pct=100*book.funding.sum(),
        ))
        if name == primary:
            sources = funding_by_source(panels, histories, orders, book).assign(window=window)
        if name == primary and annualize:
            for block in (30, 5):
                compare = _paired_block_bootstrap(
                    book.nav, passive, orders, orders.iloc[:0], block_days=block, cagr_decimals=6)
                paired.append(dict(window=window, block=block, **compare))
    path = pd.DataFrame(navs).assign(window=window).rename_axis("hour_utc").reset_index()
    return dict(performance=pd.DataFrame(rows), paired=pd.DataFrame(paired),
                attribution=pd.DataFrame([fixed]), funding_sources=sources, nav=path,
                holdings=pd.concat([e for e in episodes if not e.empty] or episodes[:1], ignore_index=True))


def combine_windows(runs):
    tables = {}
    for key in runs[0]:
        frames = [r[key] for r in runs if not r[key].empty]
        tables[key] = pd.concat(frames, ignore_index=True) if frames else runs[0][key]
    result, intervals = tables["performance"], tables["paired"]
    lower = intervals.loc[intervals.window == "Main", "cagr_ci_lo_pp"]
    gate = (len(lower) == 2 and lower.gt(0).all()
            and result.loc[(result.window == "Main") & (result.policy == "medium"), "excess_pp"].item() > 0)
    tables["decision"] = pd.DataFrame([{"candidate_for_forward_test": gate}])
    return tables


def run(directory=DIRECTORY):
    ctx, tier, forecasts, sources, histories = prepare()
    diagnostics, signals, original, runs = [], [], [], []
    for window, start, end in WINDOWS:
        token = ctx["token_h"].loc[start:end]
        wire = ctx["wire"].loc[start:end]
        # All arms use the exact same event ordering, leverage constraints and calendar.
        common = (ctx, tier, "kr_fedwire", True, start, end)
        ou = _build_realistic_panels(*common, signal_mode="ou_cost_amort", use_raw_funding_events=True)
        net = _build_realistic_panels(*common, use_raw_funding_events=True)
        days = forecasts.loc[start:end].copy()
        days.loc[days.index + DAY > end, ["funding_24h", "convergence_24h"]] = np.nan
        for sym, panel in net.items():
            daily = net_rule(days[days.symbol == sym], panel, token)
            apply_rule(panel, daily, tier["feasible_schedules"]["kr_fedwire"][sym])
            signals.append(daily.assign(window=window).rename_axis("fill_ts").reset_index())
        diagnostics.extend(dict(window=window, **item) for item in forecast_errors(days, end))
        runs.append(compare_window(window, token, wire, histories, net, ou, "net_carry", "ou"))
        if window != "November":
            original.extend(original_holds(common, token, wire, window))
    tables = combine_windows(runs)
    tables.update(predictions=pd.concat(signals), errors=pd.DataFrame(diagnostics),
                  sources=sources, original_hourly_holdings=pd.concat(original))
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in tables.items():
        frame.to_csv(directory / f"{key}.csv", index=False)
    return tables


if __name__ == "__main__":
    tables = run()
    for key in ("performance", "paired", "attribution", "errors", "decision"):
        print(tables[key].to_string(index=False))
