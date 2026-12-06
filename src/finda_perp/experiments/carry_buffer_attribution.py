"""Compare funded VolOnly buffer paths on common clocks and attribute the NAV change."""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_carry_overlay import run_crypto
from finda_perp.experiments.carry_robustness_and_empirical import load_empirical_rwa_hourly
from finda_perp.experiments.equity_carry_overlay import run_equity
from finda_perp.experiments.joint_carry_overlay import (
    CLOCK,
    ROOT,
    portfolio_rows,
    summarize_sleeves,
)

OUT = ROOT / "results" / "runs" / "carry_buffer_attribution_conference"
LEGACY_OUT = ROOT / "results" / "runs" / "carry_buffer_attribution"


def evaluate(start_bar, end_bar, buffer, *, include_soxl=False):
    crypto, _ = run_crypto(collateral="BUIDL", buffer=buffer, end=end_bar)
    equity, _ = run_equity(collateral="BUIDL", buffer=buffer, end=end_bar, include_soxl=include_soxl)
    closes = pd.DatetimeIndex(equity.loc[equity.is_us_close, "time"].unique()).sort_values()
    closes = closes[closes >= start_bar]
    if len(closes) < 2 or closes[0] != start_bar or closes[-1] != end_bar:
        raise ValueError("The measurement endpoints must be US close bars")
    components = []
    for market, frame in (("crypto", crypto), ("equity", equity)):
        subset = frame[frame.policy == "volonly"].copy()
        subset["weight"] = 0.5 / subset.symbol.nunique()
        if market == "crypto":
            subset["cum_dividends"] = 0.0
        components.append(subset)
    book = pd.concat(components).set_index(["time", "symbol"]).sort_index()
    weights = book.weight.unstack().iloc[0]
    day = portfolio_rows(book, closes, weights, "combined")
    elapsed = (end_bar - start_bar).total_seconds() / 86400
    summary = summarize_sleeves(day, "combined", "volonly", "BUIDL", buffer, elapsed)

    # Each scenario has its own opening NAV after warm-up or the prior measurement window.
    start = book.xs(start_bar, level="time")
    finish = book.xs(end_bar, level="time")
    opening = float(start.nav.dot(weights))
    if not np.isfinite(opening) or opening <= 0:
        raise ValueError("Invalid opening NAV")
    held = book.loc[book.index.get_level_values("time") > start_bar]
    per_asset = pd.DataFrame(index=weights.index)
    per_asset["market"] = start.market
    per_asset["net_bp"] = (finish.nav - start.nav) * weights / opening * 10000
    interest = held.idle_yield.groupby(level="symbol").sum()
    per_asset["idle_bp"] = interest * weights / opening * 10000
    per_asset["other_net_bp"] = per_asset.net_bp - per_asset.idle_bp
    for source, column in (("cum_funding_pnl", "funding_bp"), ("cum_dividends", "dividends_bp"),
                           ("cum_fees", "fees_bp")):
        if start[source].isna().any() or finish[source].isna().any():
            raise ValueError(f"Missing ledger counter: {source}")
        per_asset[column] = (finish[source] - start[source]) * weights / opening * 10000
    per_asset["residual_bp"] = (
        per_asset.other_net_bp - per_asset.funding_bp - per_asset.dividends_bp + per_asset.fees_bp
    )
    per_asset["liquidations"] = held.liquidated.groupby(level="symbol").sum().astype(int)
    if not np.isclose(per_asset.net_bp.sum(), summary["period_ret_pct"] * 100, atol=1e-8):
        raise ValueError("Asset contributions do not reconcile to the portfolio return")
    if per_asset.liquidations.sum() != summary["liqs"]:
        raise ValueError("Liquidation counts do not reconcile")

    hours = pd.date_range(start_bar + pd.Timedelta(hours=1), end_bar, freq="h")
    rates = load_empirical_rwa_hourly("BUIDL_eth", pd.Series(hours))
    if not np.isfinite(rates).all():
        raise ValueError("Missing passive BUIDL rate")
    passive_bp = 10000 * np.expm1(np.log1p(rates / 8760).sum())
    for column in ("idle_bp", "other_net_bp", "funding_bp", "dividends_bp", "fees_bp", "residual_bp"):
        summary[column] = per_asset[column].sum()
    summary.update(opening_nav=opening, passive_bp=passive_bp)
    day["buffer"] = buffer

    # Contributions at a single simultaneous peak use the same hourly NAV denominator.
    capital = (held.nav * held.weight).groupby(level="time").sum()
    shortage = (held.shortfall_amount * held.weight).groupby(level="time").sum() / capital
    peak_bar = shortage.idxmax()
    peak = held.xs(peak_bar, level="time").copy()
    for column in ("shortfall_amount", "idle_bal", "ex_cash", "unsettled_cash", "broker_cash"):
        peak[column + "_pct_nav"] = 100 * peak[column] * peak.weight / capital.loc[peak_bar]
    peak = peak.filter(like="_pct_nav").assign(bar_start=peak_bar).reset_index()
    if not np.isclose(peak.shortfall_amount_pct_nav.sum(), summary["peak_margin_shortfall_pct"]):
        raise ValueError("Peak contributions do not match the daily report")

    details = [column for column in book if column.startswith("liquidation_")]
    events = held.loc[held.liquidated.astype(bool), ["market", *details]].copy()
    prev_nav = book.nav.groupby(level="symbol").shift()
    events["extra_margin_pct_prior_sleeve_nav"] = (
        100 * events.liquidation_extra_margin / prev_nav.reindex(events.index)
    )
    for ts, symbol in events.index:
        if events.loc[(ts, symbol), "market"] != "equity":
            continue
        history = book.xs(symbol, level="symbol")
        prior = history[(history.index < ts) & history.is_us_close.eq(True)]
        rejected = prior.order_rejected.eq(True)
        # Consecutive rejected closes immediately preceding the liquidation.
        last_other = prior.index[~rejected]
        streak = prior.loc[rejected] if last_other.empty else prior.loc[rejected & (prior.index > last_other[-1])]
        events.loc[(ts, symbol), "previous_rejected_closes"] = len(streak)
        if not streak.empty:
            # Timestamps label the opening of the hour ending at the equity close.
            known_at = streak.index[0] + pd.Timedelta(hours=1)
            events.loc[(ts, symbol), "first_rejection_lead_hours"] = (ts - known_at).total_seconds() / 3600
    return summary, {
        "assets": per_asset.reset_index(), "daily": day, "peak": peak,
        "events": events.reset_index().rename(columns={"time": "bar_start"}),
    }


def main(*, include_soxl=False):
    periods = {
        "primary": (pd.Timestamp("2026-05-18 19:00Z"), CLOCK[-1]),
        "extension": (CLOCK[-1], pd.Timestamp("2026-11-20 20:00Z")),
    }
    summaries = []
    tables = {name: [] for name in ("assets", "daily", "peak", "events")}
    for period, (start, end) in periods.items():
        for buffer in (0.0, 0.02, 0.05):
            summary, detail = evaluate(start, end, buffer, include_soxl=include_soxl)
            summaries.append(dict(period=period, **summary))
            for name, frame in detail.items():
                tables[name].append(frame.assign(period=period, buffer=buffer))
    out = LEGACY_OUT if include_soxl else OUT
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out / "totals.csv", index=False)
    for name, frames in tables.items():
        pd.concat(frames, ignore_index=True).to_csv(out / f"{name}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-soxl", action="store_true", help="Reproduce the legacy 11-equity sample.")
    main(include_soxl=parser.parse_args().include_soxl)
