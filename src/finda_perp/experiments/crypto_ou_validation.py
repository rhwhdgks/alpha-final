"""Post-selection audit of the frozen OU benchmark. See audit log section 25."""
from __future__ import annotations

from datetime import timedelta

import numpy as np
import pandas as pd

from finda_perp.experiments.crypto_conference_validation import (
    _assert_raw_signal_identity, _build_realistic_panels, _summarize_onledger_run,
    prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    HOURS_PER_YEAR, OUT, _paired_block_bootstrap, prepare_crypto_context,
)
from finda_perp.experiments.crypto_net_carry import WINDOWS, holding_periods, replay
from finda_perp.experiments.crypto_ou_carry import SIGNAL
from finda_perp.strategies.net_carry import apply_signals
from finda_perp.strategies.ou_switching import DAY, daily_flow, switching_bounds

DIRECTORY = OUT.parent / "crypto_ou_validation"
WEEK = timedelta(days=7)
MS = timedelta(milliseconds=1)


def daily_decisions(ctx, symbol, start, end):
    """Only information already used to form the existing daily signal is available."""
    old = ctx["ou_signals"][symbol].loc[start:end]
    df = old.loc[old.index.hour == 15].copy()
    fits = ctx["ou_fits"].loc[df.index]
    np.testing.assert_array_equal(df.kappa, fits.kappa)
    df[["mu", "sigma"]] = fits[["mu", "sigma"]]
    df["x"] = ctx["excess_funding"][symbol].loc[df.index]
    df["decision_ts"] = ctx["base_panels"][symbol].decision_ts.loc[df.index]
    if not (df.decision_ts == df.index - MS).all():
        raise ValueError("Unexpected daily decision timestamp")
    if not np.isfinite(df[["x", "kappa", "mu", "sigma", "c_oneway"]]).all().all():
        raise ValueError("Incomplete decision state")
    np.testing.assert_allclose(df.band, df.kappa * df.c_oneway, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(df.enter_raw, df.x > df.band)
    np.testing.assert_array_equal(df.exit_raw, df.x <= -df.band)
    for prefix, means in (("dp", df.mu), ("zero_mu", np.zeros(len(df)))):
        values = [switching_bounds(k, s, m, c)
                  for k, s, m, c in zip(df.kappa, df.sigma, means, df.c_oneway)]
        columns = [f"{prefix}_{v}" for v in ("lower", "upper", "order", "change", "residual")]
        df[columns] = pd.DataFrame(values, index=df.index, columns=columns)
        for side in ("lower", "upper"):
            if (df.x.sub(df[f"{prefix}_{side}"]).abs() <= df[f"{prefix}_change"]).any():
                raise ArithmeticError("Cannot resolve a trading decision at quadrature precision")
        df[f"{prefix}_enter"] = df.x > df[f"{prefix}_upper"]
        df[f"{prefix}_exit"] = df.x <= df[f"{prefix}_lower"]
    df["predicted_day"] = daily_flow(df.x, df.kappa, df.mu)
    return df.assign(symbol=symbol).rename_axis("fill_ts")


def weekly_forecasts(ctx, start, end):
    """Match every completed weekly pair to the expanding fit available at its start."""
    pairs = ctx["ou_pairs"].copy()
    pairs["finish"] = pairs.avail_ts + MS
    pairs["origin"] = pairs.finish - WEEK
    pairs = pairs.loc[(pairs.origin >= start) & (pairs.finish <= end)]
    out = pairs.join(ctx["ou_fits"], on="origin", validate="many_to_one")
    if not np.isfinite(out[["mu", "kappa", "sigma", "x0", "x1"]]).all().all():
        raise ValueError("Missing weekly state or fit")
    for symbol, group in out.groupby("sym"):
        x = ctx["excess_funding"][symbol]
        np.testing.assert_allclose(group.x0, x.loc[group.origin], rtol=0, atol=1e-14)
        np.testing.assert_allclose(group.x1, x.loc[group.finish], rtol=0, atol=1e-14)
    out["predicted_week"] = out.mu + np.exp(-out.kappa * 7 * DAY) * (out.x0 - out.mu)
    return out


def realized_day(panel, dates):
    """Score signed rates only, holding the decision-time Treasury rate fixed."""
    events = panel.funding_events
    if not events.index.equals(pd.date_range(events.index[0], events.index[-1], freq="h")):
        raise ValueError("Incomplete hourly funding calendar")
    if events.loc[dates].map(lambda ticks: any(offset == 0 for offset, _, _ in ticks)).any():
        raise ValueError("Funding at daily trade boundary requires explicit ordering")
    rates = events.map(lambda ticks: sum(r for _, r, _ in ticks)).astype(float)
    # [t, t+24h) includes every raw offset within its corresponding hour.
    total = rates.rolling(24, min_periods=24).sum().shift(-23)
    return total.loc[dates] - 24 * panel.rf_h.loc[dates]


def state_diagnostic(daily):
    """Post-hoc check: does the fitted one-day conditional variance describe the rolling state?"""
    following = daily.groupby("symbol").x.shift(-1)
    k = daily.kappa
    expected = daily.mu + (daily.x - daily.mu) * np.exp(-k * DAY)
    variance = daily.sigma**2 * (-np.expm1(-2 * k * DAY)) / (2 * k)
    ok = following.notna()
    return dict(n=ok.sum(), model_rms_sd_pp=100 * np.sqrt(variance[ok].mean()),
                realized_rmse_pp=100 * np.sqrt(((following[ok] - expected[ok])**2).mean()),
                different_from_zero_mu=(daily.dp_enter.ne(daily.zero_mu_enter)
                                        | daily.dp_exit.ne(daily.zero_mu_exit)).sum())


def errors(actual, forecast, prior, horizon, factor):
    if not len(actual) or not np.isfinite(np.array([actual, forecast, prior])).all():
        raise ValueError("Cannot compare forecasts on incomplete targets")
    for name, prediction in (("ou", forecast), ("unchanged", prior)):
        err = (prediction - actual) * factor
        yield dict(target=horizon, model=name, n=len(err), mae=err.abs().mean(),
                   rmse=np.sqrt((err**2).mean()), bias=err.mean())


def run_window(ctx, tiered, window, start, end):
    token, wire = ctx["token_h"].loc[start:end], ctx["wire"].loc[start:end]
    years = len(token) / HOURS_PER_YEAR
    passive = (1 + token).cumprod()
    reference = (passive.iloc[-1] ** (1 / years) - 1) * 100
    panels = _build_realistic_panels(ctx, tiered, "kr_fedwire", True, start, end,
                                     signal_mode=SIGNAL, use_raw_funding_events=True)
    _assert_raw_signal_identity(panels, ctx, start, end, signal_mode=SIGNAL)
    decisions, alternative = {}, {}
    for symbol, panel in panels.items():
        d = daily_decisions(ctx, symbol, start, end)
        decisions[symbol] = d
        changed = panel.copy()
        rule = d[["dp_enter", "dp_exit"]].rename(columns={"dp_enter": "enter_raw", "dp_exit": "exit_raw"})
        apply_signals(changed, rule, tiered["feasible_schedules"]["kr_fedwire"][symbol])
        alternative[symbol] = changed
    # Freeze both paths before attaching any future outcomes.
    books, orders, reports, holds = {}, {}, [], []
    for name, market in (("band", panels), ("bellman", alternative)):
        book, trades = replay(market, token, wire)
        books[name], orders[name] = book.nav, trades
        stats = _summarize_onledger_run(book, trades, None, years, reference, window, name)
        periods = holding_periods(trades)
        if len(periods) != stats["n_entries"]:
            raise ValueError("Unmatched position")
        reports.append(dict(stats, entry_days=pd.to_datetime(periods.opened, utc=True).dt.normalize().nunique()))
        holds.append(periods.assign(policy=name))
    books["passive"], orders["passive"] = passive, orders["band"].iloc[:0]
    paired = [
        dict(comparison=f"bellman_minus_{name}", block_days=b, **_paired_block_bootstrap(
            books["bellman"], books[name], orders["bellman"], orders[name], block_days=b, cagr_decimals=6))
        for name in ("band", "passive") for b in (5, 30)
    ]
    for symbol, d in decisions.items():
        d["actual_day"] = realized_day(panels[symbol], d.index)
    daily = pd.concat(decisions.values()).reset_index()
    eligible = daily.fill_ts + timedelta(hours=24) <= end + timedelta(hours=1)
    day = daily.loc[eligible]
    weekly = weekly_forecasts(ctx, start, end)
    scores = [
        *errors(day.actual_day, day.predicted_day, day.x * DAY, "day_bp", 1e4),
        *errors(weekly.x1, weekly.predicted_week, weekly.x0, "weekly_annual_pp", 100),
    ]
    counts = []
    for name, lower, upper, enter, exit_ in (
        ("band", -daily.band, daily.band, daily.enter_raw, daily.exit_raw),
        ("zero_mu", daily.zero_mu_lower, daily.zero_mu_upper, daily.zero_mu_enter, daily.zero_mu_exit),
        ("bellman", daily.dp_lower, daily.dp_upper, daily.dp_enter, daily.dp_exit),
    ):
        counts.append(dict(rule=name, n=len(daily), median_lower_pct=lower.median()*100,
                           median_upper_pct=upper.median()*100, enter=enter.sum(), exit=exit_.sum(),
                           different_entry=enter.ne(daily.enter_raw).sum(),
                           different_exit=exit_.ne(daily.exit_raw).sum(),
                           different_action=(enter.ne(daily.enter_raw) | exit_.ne(daily.exit_raw)).sum()))
    tables = dict(daily=daily, weekly=weekly, forecast_errors=pd.DataFrame(scores),
                  posthoc_state=pd.DataFrame([state_diagnostic(daily)]),
                  boundaries=pd.DataFrame(counts), performance=pd.DataFrame(reports),
                  paired=pd.DataFrame(paired), holdings=pd.concat(holds, ignore_index=True),
                  nav=pd.DataFrame(books).rename_axis("hour_utc").reset_index())
    return {key: table.assign(window=window) for key, table in tables.items()}


def run(directory=DIRECTORY):
    ctx = prepare_crypto_context()
    tiered = prepare_tiered_krestenko_schedules(ctx)
    runs = [run_window(ctx, tiered, *spec) for spec in WINDOWS if spec[0] in ("Main", "Stress")]
    tables = {key: pd.concat([run[key] for run in runs], ignore_index=True) for key in runs[0]}
    directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    results = run()
    for key in ("boundaries", "forecast_errors", "performance", "paired"):
        print(results[key].to_string(index=False))
