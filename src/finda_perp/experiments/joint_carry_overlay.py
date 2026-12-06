"""Reproduce the crypto/equity carry policy and collateral comparison from cached panels."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib

import numpy as np
import pandas as pd

from finda_perp.evaluation import excess_sharpe
from finda_perp.experiments.carry_p0_2x2 import load_aave_hourly_series
from finda_perp.experiments.carry_robustness_and_empirical import load_empirical_rwa_hourly
from finda_perp.experiments.equity_carry_and_shared_pool import (
    _cagr_from_ret,
    _consistent_es95,
    _mdd_from_ret,
    _us_close_daily_snapshot,
    build_shared_pool_comparison,
    paired_pool_collateral_interaction,
)

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "runs" / "joint_carry_overlay_ex_soxl"
LEGACY_OUT = ROOT / "results" / "runs" / "joint_carry_overlay"
POLICIES = ("fixed4", "volonly", "crowding", "fixed_matched", "vol_matched")
SCENARIOS = (("BUIDL", 0.02), ("USDT", 0.02), ("BUIDL", 0.0), ("BUIDL", 0.05), ("USYC", 0.02))
MARKETS = ("crypto", "equity")
CLOCK = pd.date_range("2026-05-16 00:00", "2026-10-30 19:00", freq="h", tz="UTC")


def portfolio_rows(book, clocks, weights, market):
    """Value self-financing buy-and-hold sleeves and freeze opening shorts for margin stress."""

    def wide(column):
        return book[column].unstack("symbol").loc[:, weights.index]

    nav = wide("nav")
    capital = nav.mul(weights).sum(axis=1)
    exposure = (wide("short_to_nav") * nav).mul(weights).sum(axis=1) / capital
    marks = wide("mark_close")
    qty = wide("short_qty").mul(weights)
    liq_counts = wide("liquidated").astype(int).sum(axis=1)
    shortages = wide("shortfall_amount").mul(weights).sum(axis=1) / capital
    exchange_cash = wide("ex_cash").mul(weights).sum(axis=1) / capital
    rf = wide("rf_h")
    if rf.isna().any().any() or (rf.max(axis=1) - rf.min(axis=1)).abs().max() > 1e-10:
        raise ValueError("Risk-free return differs between sleeves on the common clock")
    rows = []
    for start, end, close_ts in zip(clocks[:-1], clocks[1:], clocks[1:] + pd.Timedelta(hours=1)):
        hours = (capital.index > start) & (capital.index <= end)
        active = qty.loc[start] > 0.0
        price = marks.loc[start:end, active]
        # Positive values mean a simultaneous adverse move on the prior close's short book.
        stress = np.nan
        if np.isfinite(price.to_numpy()).all() and (price > 0).all().all():
            adverse = (price - price.iloc[0]).mul(qty.loc[start, active]).sum(axis=1)
            stress = max(0.0, float(adverse.max())) / capital.loc[start]
        rows.append(
            {
                "market": market,
                "end": close_ts,
                "ret": capital.loc[end] / capital.loc[start] - 1.0,
                "rf": (1.0 + rf.loc[hours].iloc[:, 0]).prod() - 1.0,
                "frozen_short_stress": stress,
                "liquidations": int(liq_counts.loc[hours].sum()),
                "avg_short_to_nav": exposure.loc[hours].mean(),
                "hours": int(hours.sum()),
                "avg_exchange_cash": exchange_cash.loc[hours].mean(),
                "max_unfunded_margin": shortages.loc[hours].max(),
            }
        )
    frame = pd.DataFrame(rows)
    idle_interest = wide("idle_yield").mul(weights).sum(axis=1).cumsum().reindex(clocks)
    frame["idle_yield_pct_initial"] = idle_interest.diff().iloc[1:].to_numpy() * 100
    return frame


def compare_paired(daily, calendar_days, block_len):
    """Sample identical contiguous session blocks for returns, loss tails and adverse mark moves."""
    n = len(daily[(daily.policy == "crowding") & (daily.market == "combined")])
    blocks = np.random.default_rng(42).integers(0, n, size=(2000, (n + block_len - 1) // block_len))
    ix = ((blocks[:, :, None] + np.arange(block_len)) % n).reshape(len(blocks), -1)[:, :n]
    rows = []
    for market in (*MARKETS, "combined"):
        group = daily[daily.market == market]
        pairs = (("crowding", "fixed_matched"), ("crowding", "vol_matched"), ("volonly", "fixed4"))
        for treatment, policy in pairs:
            a = group[group.policy == treatment].set_index("end").sort_index()
            b = group[group.policy == policy].set_index("end").sort_index()
            if not a.index.equals(b.index):
                raise ValueError("Paired comparisons require identical session endpoints")
            # Missing synchronous marks suspend the adoption decision; never impute an adverse move.
            x, y = a.ret.to_numpy(), b.ret.to_numpy()
            k = max(1, int(0.05 * len(x)))

            def lower_tail(values):
                return np.partition(values, k - 1, axis=-1)[..., :k].mean(axis=-1)

            sample = ix
            exposure_diff = np.average(a.avg_short_to_nav - b.avg_short_to_nav, weights=a.hours) * 100
            diffs = {
                "net_ann_mean_pp": (
                    (x - y).mean() * len(x) * 365 / calendar_days,
                    (x - y)[sample].mean(axis=1) * len(x) * 365 / calendar_days,
                ),
                "ES95_reduction_pp": (
                    lower_tail(x) - lower_tail(y),
                    lower_tail(x[sample]) - lower_tail(y[sample]),
                ),
            }
            move = (b.frozen_short_stress - a.frozen_short_stress).to_numpy()
            diffs["short_stress_reduction_pp"] = (move.mean(), move[sample].mean(axis=1))
            for metric, (point, boot) in diffs.items():
                lo, hi = np.quantile(boot, [0.025, 0.975]) * 100
                rows.append(
                    dict(
                        market=market,
                        treatment=treatment,
                        control=policy,
                        metric=metric,
                        delta=100 * point,
                        ci_low=lo,
                        ci_high=hi,
                        n_sessions=len(x),
                        block_len=block_len,
                        short_to_nav_diff_pp=exposure_diff,
                        tail_sessions=k,
                        missing_stress_sessions=int(np.isnan(move).sum()),
                    )
                )
    return rows


def summarize_sleeves(day, market, policy, collateral, buffer, days):
    """Period returns and balance-sheet diagnostics with their original denominators."""
    r = day.ret.to_numpy()
    return dict(
        market=market,
        policy=policy,
        collateral=collateral,
        buffer=buffer,
        cagr_pct=_cagr_from_ret(r, days),
        period_ret_pct=100 * (np.prod(1 + r) - 1),
        sharpe=excess_sharpe(r, day.rf.to_numpy(), 252),
        liqs=day.liquidations.sum(),
        ES95_pct=_consistent_es95(r),
        close_mdd_pct=_mdd_from_ret(r),
        mean_short_stress_pct=day.frozen_short_stress.mean(skipna=False) * 100,
        stress_missing=int(day.frozen_short_stress.isna().sum()),
        short_to_nav_pct=np.average(day.avg_short_to_nav, weights=day.hours) * 100,
        avg_exchange_cash_pct=np.average(day.avg_exchange_cash, weights=day.hours) * 100,
        peak_margin_shortfall_pct=day.max_unfunded_margin.max() * 100,
        idle_yield_pct_initial=day.idle_yield_pct_initial.sum(),
    )


def fixed_path_interest(books, weights, rates):
    """Post interest on a zero-yield reference ledger without reinvesting the cashflow."""

    def earned(column, hourly_rate):
        balances = books[column].unstack("symbol").loc[rates.index, weights.index]
        return 100 * (balances.mul(weights).sum(axis=1) * hourly_rate).sum()

    idle = earned("idle_accrual_base", rates["token"])
    margin = earned("margin_accrual_base", rates["token"])
    return dict(
        no_yield=0.0,
        idle_only_pct_initial=idle,
        margin_only_pct_initial=margin,
        both_pct_initial=idle + margin,
        aave_idle_pct_initial=earned("idle_accrual_base", rates["aave"]),
        idle_share_pct=100 * idle / (idle + margin) if idle + margin else np.nan,
    )


def scenario_study(extension=False, *, include_soxl=False):
    from finda_perp.experiments.crypto_carry_overlay import SYMBOLS, run_crypto
    from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols, run_equity

    clock = CLOCK
    scenarios = SCENARIOS
    invested = {"crypto": list(SYMBOLS), "equity": list(invested_equity_symbols(include_soxl))}
    if extension:
        clock = pd.date_range(CLOCK[0], "2026-11-20 20:00:00+00:00", freq="h")
        scenarios = (("BUIDL", 0.02),)
    out_dir = LEGACY_OUT if include_soxl else OUT
    if extension:
        out_dir = out_dir / "november"
    out_dir.mkdir(parents=True, exist_ok=True)
    performance, bootstrap, splits, daily_tables, architectures, pool_paths = [], [], [], [], [], {}
    diagnostics = {}
    for collateral, buffer in scenarios:
        print(f"Running {collateral} with buffer {buffer:.0%}", flush=True)
        c, cd = run_crypto(collateral=collateral, buffer=buffer, end=clock[-1])
        e, ed = run_equity(collateral=collateral, buffer=buffer, end=clock[-1], include_soxl=include_soxl)
        key = f"{collateral}_{buffer:.0%}"
        diagnostics[key] = {"crypto": cd, "equity": ed}
        all_books = pd.concat([c, e], ignore_index=True)
        if set(all_books.market) != set(MARKETS) or set(all_books.policy) != set(POLICIES):
            raise ValueError("Missing market or policy in hourly study")
        sizes = all_books.groupby(["market", "policy", "symbol"], observed=True).size()
        if len(sizes) != sum(map(len, invested.values())) * len(POLICIES) or not (sizes == len(clock)).all():
            raise ValueError("Incomplete hourly sleeves")
        clocks = pd.DatetimeIndex(e.loc[e.is_us_close, "time"].drop_duplicates()).sort_values()
        market_closes = e[e.is_us_close].groupby(["policy", "symbol"], observed=True)["time"]
        if any(not clocks.equals(pd.DatetimeIndex(ts.sort_values())) for _, ts in market_closes):
            raise ValueError("Equity sleeve close calendars disagree")
        if len(clocks) < 2 or clocks[0].date().isoformat() != "2026-05-18" or clocks[-1] != clock[-1]:
            raise ValueError("Unexpected equity close coverage")
        pool_clocks = clocks
        if extension:
            clocks = clocks[clocks >= CLOCK[-1]]
        days = (clocks[-1] - clocks[0]).total_seconds() / 86400
        rate_label = "USYC_bsc" if collateral == "USYC" else "BUIDL_eth"
        token_rate = pd.Series(load_empirical_rwa_hourly(rate_label, pd.Series(clock)) / 8760, index=clock)
        if not np.isfinite(token_rate).all():
            raise ValueError("Missing daily collateral APY")
        token_growth = (1 + token_rate).cumprod().reindex(pool_clocks)
        pool_ir = (
            token_growth.pct_change().fillna(0) if collateral != "USDT" else pd.Series(0.0, index=pool_clocks)
        )
        if collateral == "USDT":
            factor = token_rate.loc[(token_rate.index > clocks[0]) & (token_rate.index <= clocks[-1])]
            aave_rate = load_aave_hourly_series(pd.Series(factor.index)) / 8760
            if not np.isfinite(aave_rate).all():
                raise ValueError("Missing Aave rate for fixed-path comparison")
            attribution_rates = pd.DataFrame({"token": factor, "aave": aave_rate}, index=factor.index)
        tables = []
        for policy in POLICIES:
            select = all_books[all_books.policy == policy]
            books = select.set_index(["time", "symbol"]).sort_index()
            by_market = {m: sorted(select.loc[select.market == m, "symbol"].unique()) for m in MARKETS}
            if any(set(by_market[m]) != set(invested[m]) for m in MARKETS):
                raise ValueError("Investment universe mismatch in policy ledgers")
            if books.index.has_duplicates or not books.index.get_level_values("time").unique().equals(clock):
                raise ValueError("Unexpected timestamp grid")
            if (
                books[
                    [
                        "nav",
                        "short_to_nav",
                        "short_qty",
                        "shortfall_amount",
                        "idle_yield",
                        "idle_accrual_base",
                        "margin_accrual_base",
                        "liquidated",
                    ]
                ]
                .isna()
                .any()
                .any()
                or (books.nav <= 0).any()
            ):
                raise ValueError("Missing ledger fields or insolvent sleeve")
            weights = {m: pd.Series(1 / len(syms), index=syms) for m, syms in by_market.items()}
            weights["combined"] = pd.concat([weights[m] * 0.5 for m in MARKETS])
            for market, w in weights.items():
                day = portfolio_rows(books, clocks, w, market).assign(
                    policy=policy, collateral=collateral, buffer=buffer
                )
                tables.append(day)
                performance.append(summarize_sleeves(day, market, policy, collateral, buffer, days))
                if collateral == "USDT":
                    split = fixed_path_interest(books, w, attribution_rates)
                    splits.append(dict(market=market, policy=policy, buffer=buffer, **split))
            rf_daily = tables[-1].rf.to_numpy()  # common close-to-close risk-free path
            snapshots = {}
            close_lookup = dict(zip(pool_clocks, pool_clocks))
            for market, symbols in by_market.items():
                snapshots[market] = {}
                for symbol in symbols:
                    sleeve = books.xs(symbol, level="symbol")
                    snap = _us_close_daily_snapshot(sleeve.reset_index(), pool_clocks, close_lookup)
                    # Preserve initial sleeve capital from May 16 in both silo calculations.
                    snap["nav"] = sleeve.nav.loc[pool_clocks]
                    snapshots[market][symbol] = snap
            paths, diag = build_shared_pool_comparison(
                pool_clocks,
                snapshots["crypto"],
                snapshots["equity"],
                pool_ir,
                shared_buf=buffer,
                require_equity_transit_data=True,
                signal_lag_sessions=1,
            )
            diagnostics[key].setdefault("pool", {})[policy] = diag
            for name, (r, util) in paths.items():
                if extension:
                    r = r[-(len(clocks) - 1) :]
                    # The pool helper's mean utilization covers its entire continuous history.
                    util = np.nan
                if name == "Separate_Silos_50_50" and not np.allclose(r, tables[-1].ret, rtol=0, atol=2e-14):
                    raise ValueError("Shared-study silo and directly combined sleeve returns disagree")
                architectures.append(
                    dict(
                        collateral=collateral,
                        buffer=buffer,
                        policy=policy,
                        architecture=name,
                        cagr_pct=_cagr_from_ret(r, days),
                        sharpe=excess_sharpe(r, rf_daily, 252),
                        mdd_pct=_mdd_from_ret(r),
                        ES95_pct=_consistent_es95(r),
                        avg_deployed_pct=util,
                    )
                )
                if buffer == 0.02 and not extension:
                    pool_paths[(collateral, policy, name)] = r
        ds = pd.concat(tables, ignore_index=True)
        daily_tables.append(ds)
        if collateral == "BUIDL" and buffer == 0.02 and not extension:
            for block_len in (3, 5, 10):
                bootstrap.extend(compare_paired(ds, days, block_len))
    interaction = []
    n = len(clocks) - 1
    if not extension:
        for policy in POLICIES:
            shared, separate = "Dynamic_Shared_Pool", "Separate_Silos_50_50"
            effect = paired_pool_collateral_interaction(
                pool_paths["BUIDL", policy, shared],
                pool_paths["BUIDL", policy, separate],
                pool_paths["USDT", policy, shared],
                pool_paths["USDT", policy, separate],
                days,
            )
            interaction.append(
                dict(
                    policy=policy,
                    interaction_pp=effect["interaction_cagr_pp"],
                    ci_low=effect["paired_percentile_ci95_pp"][0],
                    ci_high=effect["paired_percentile_ci95_pp"][1],
                )
            )
    outputs = dict(
        performance=pd.DataFrame(performance),
        paired=pd.DataFrame(bootstrap),
        collateral_2x2=pd.DataFrame(splits),
        architectures=pd.DataFrame(architectures),
        pool_interaction=pd.DataFrame(interaction),
        daily=pd.concat(daily_tables, ignore_index=True),
    )
    outputs = {name: table for name, table in outputs.items() if not table.empty}
    for name, table in outputs.items():
        table.to_csv(out_dir / f"{name}.csv", index=False)
    manifest = {
        "invested_symbols": invested,
        "equity_crowding_measurement_symbols": ed["crowding_measurement_symbols"],
        "include_soxl": include_soxl,
        "sessions": n,
        "calendar_days": days,
        "hourly_bars_per_sleeve": len(clock),
        "diagnostics": diagnostics,
        "csv_sha256": {
            name: hashlib.sha256((out_dir / f"{name}.csv").read_bytes()).hexdigest() for name in outputs
        },
    }
    if not extension:
        primary = outputs["paired"].query("block_len == 5 and treatment == 'crowding'")
        manifest["crowding_adoption"] = {
            market: bool(len(rows) == 6 and (rows.ci_low > 0).all())
            for market, rows in primary.groupby("market")
        }
    raw = ROOT / "data" / "raw"
    patterns = (
        "crypto_arb/*_hourly_panel_*.csv",
        "crypto_arb/fred_dtb3.csv",
        "legacy_ps/binance_single_stock_carry/*.csv",
        "equity_crowding/hourly/*.gz",
        "equity_crowding/oi_close/*.csv",
        "equity_crowding/universe_meta.json",
        "rwa/aave_core_usdc_daily_2y.csv",
        "rwa/defillama_rwa_yields_daily.csv",
    )
    manifest["upstream_sha256"] = {
        path.relative_to(raw).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for pattern in patterns
        for path in sorted(raw.glob(pattern))
    }
    source = ROOT / "src" / "finda_perp"
    manifest["source_sha256"] = {
        path.relative_to(source).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(source.rglob("*.py"))
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        )
    )
    print(f"Results saved in {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-soxl", action="store_true", help="Reproduce the original 16-sleeve investment universe.")
    args = parser.parse_args()
    scenario_study(include_soxl=args.include_soxl)
    scenario_study(extension=True, include_soxl=args.include_soxl)
