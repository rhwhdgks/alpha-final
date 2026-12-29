"""Run the common-cash spot/perpetual carry book over the continuous US close window.

Run with `python -m finda_perp.experiments.common_capital_carry`. Timestamps in
hourly books label the start of an hourly bar; reported session dates use the
actual New York closing auction at its end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.evaluation import excess_sharpe
from finda_perp.experiments.carry_robustness_and_empirical import (
    load_empirical_rwa_hourly,
)
from finda_perp.experiments.common_crypto_inputs import load_crypto_inputs
from finda_perp.experiments.common_equity_inputs import load_equity_inputs
from finda_perp.experiments.crypto_carry_overlay import (
    _daily_crypto_features,
    fetch_crypto_archives,
)
from finda_perp.experiments.equity_carry_overlay import equity_session_crowding
from finda_perp.strategies.arb_replication import HOURS_PER_YEAR
from finda_perp.strategies.carry_overlay import carry_crowding_scales
from finda_perp.strategies.carry_sim import build_fedwire_hourly_mask

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "runs" / "common_capital_carry"
END = pd.Timestamp("2026-11-20 20:00", tz="UTC")
HOUR = pd.Timedelta("1h")


def _crowding_inputs(crypto: dict, equity: dict, clock: pd.DatetimeIndex) -> dict:
    """The prior-session crowding signal scales paired capital at existing decision times."""
    end = clock[-1]
    days = pd.date_range(pd.Timestamp("2026-03-01", tz="UTC"), end.normalize(), freq="D")
    manifest = fetch_crypto_archives(end=end.date().isoformat())
    premium, oi, _ = _daily_crypto_features(manifest, days)
    _, crypto_scale, _ = carry_crowding_scales(premium, oi)
    equity_scale, _ = equity_session_crowding(end)
    scales = {}
    # run_crypto maps day D's score to D+1 decision bars. Its first eligible
    # fill is 01:00 UTC on D+1, since the simulator consumes the previous bar.
    crypto_session = (clock - HOUR).normalize() - pd.Timedelta(days=1)
    for symbol, panel in crypto.items():
        sizes = crypto_scale[symbol].reindex(crypto_session).to_numpy()
        scales[symbol] = panel.assign(leverage=4.0, deployment_scale=sizes)
    # Equity uses the most recent completed US auction observable at this
    # bar's opening. Today's closing print cannot affect today's own order.
    for symbol, panel in equity.items():
        sizes = equity_scale[symbol + "USDT"].reindex(clock, method="ffill").fillna(1.0)
        scales[symbol] = panel.assign(leverage=4.0, deployment_scale=sizes)
    if any(not panel.deployment_scale.isin([0.5, 1.0]).all() for panel in scales.values()):
        raise ValueError("Invalid crowding deployment scale or unmatched feature date")
    return scales


def buidl_hourly_return(clock: pd.DatetimeIndex) -> pd.Series:
    """Invert the provider's daily compounded APY to a one-hour effective rate."""
    annual = load_empirical_rwa_hourly("BUIDL_eth", pd.Series(clock))
    if not np.isfinite(annual).all() or (annual <= -1).any():
        raise ValueError("Invalid annual BUIDL yield")
    return pd.Series(np.expm1(np.log1p(annual) / HOURS_PER_YEAR), index=clock)


def _calendar(equities: dict[str, pd.DataFrame]) -> pd.DatetimeIndex:
    calendars = [panel.index[panel.is_us_close] for panel in equities.values()]
    closes = calendars[0]
    if any(not closes.equals(rest) for rest in calendars[1:]):
        raise ValueError("Equity closing calendars disagree")
    if len(closes) != 131 or closes[0].date().isoformat() != "2026-05-18" or closes[-1] != END:
        raise ValueError("Expected the complete May 18 to November 20 close window")
    return closes


def _performance(
    nav: pd.Series,
    closes: pd.DatetimeIndex,
    rf: pd.Series,
    strategy: str,
    collateral: str,
) -> tuple[pd.DataFrame, list[dict]]:
    """Compute close-based performance from the single continuous hourly NAV."""
    sampled = nav.loc[closes]
    if not np.isfinite(sampled).all() or (sampled <= 0).any():
        raise ValueError("Non-finite or exhausted close NAV")
    dates = closes + HOUR
    daily = pd.DataFrame(
        {"close_ts": dates, "nav": sampled.to_numpy(), "rf_index": (1 + rf).cumprod().loc[closes].to_numpy()}
    )
    daily["return"] = daily.nav.pct_change()
    daily["rf"] = daily.rf_index.pct_change()
    daily["strategy"] = strategy
    daily["collateral"] = collateral
    periods = []
    for period, (start, stop) in {"full": (0, 130), "through_oct": (0, 115), "nov": (115, 130)}.items():
        window = daily.iloc[start : stop + 1]
        days = window.iloc[1:]
        ratio = window.nav.iloc[-1] / window.nav.iloc[0]
        if not np.isclose((1 + days["return"]).prod(), ratio, atol=1e-12, rtol=0):
            raise ArithmeticError("Compounded close returns disagree with starting and ending NAV")
        periods.append(
            {
                "strategy": strategy,
                "collateral": collateral,
                "period": period,
                "start_close": dates[start],
                "end_close": dates[stop],
                "sessions": stop - start,
                "start_nav": window.nav.iloc[0],
                "end_nav": window.nav.iloc[-1],
                "period_return_pct": (ratio - 1) * 100,
                "close_mdd_pct": (window.nav / window.nav.cummax() - 1).min() * 100,
                "excess_sharpe": excess_sharpe(days["return"], days.rf, 252),
            }
        )
    return daily, periods


def _paired_intervals(daily: pd.DataFrame) -> pd.DataFrame:
    """Paired circular bootstrap of full-window period returns, in percentage points."""
    buidl = daily[daily.collateral.eq("BUIDL")].pivot(index="close_ts", columns="strategy", values="return")
    returns = buidl.iloc[1:]
    if len(returns) != 130 or not np.isfinite(returns).all().all():
        raise ValueError("Expected 130 finite matched US close return intervals")
    n, block_len, draws = len(returns), 5, 10000
    starts = np.random.default_rng(42).integers(n, size=(draws, int(np.ceil(n / block_len))))
    indices = ((starts[:, :, None] + np.arange(block_len)) % n).reshape(draws, -1)[:, :n]
    rows = []
    for benchmark in ("token_only", "fixed4"):
        vol = 1 + returns.volonly.to_numpy()
        ref = 1 + returns[benchmark].to_numpy()
        diffs = (vol[indices].prod(axis=1) - ref[indices].prod(axis=1)) * 100
        low, high = np.percentile(diffs, [2.5, 97.5])
        rows.append(
            {
                "strategy": "volonly",
                "benchmark": benchmark,
                "collateral": "BUIDL",
                "block_sessions": block_len,
                "draws": draws,
                "seed": 42,
                "observed_pp": 100 * (vol.prod() - ref.prod()),
                "ci95_low_pp": low,
                "ci95_high_pp": high,
            }
        )
    return pd.DataFrame(rows)


def _diagnostics(book: pd.DataFrame, start: pd.Timestamp, stop: pd.Timestamp) -> dict:
    # Economic flows after the starting close and through the ending close.
    flows = book.loc[(book.index > start) & (book.index <= stop)]
    # Use completed-bar inventories at the left edge of each hourly interval.
    holdings = book.loc[(book.index >= start) & (book.index < stop)]
    liquid = holdings.crypto_short.gt(0)
    equity = holdings.equity_short.gt(0)
    first_nav = book.at[start, "nav"]
    diag = {
        "hours": len(holdings),
        "crypto_held_hours": int(liquid.sum()),
        "equity_held_hours": int(equity.sum()),
        "both_held_hours": int((liquid & equity).sum()),
        "liquidations": int(flows.liquidations.sum()),
        "rejections": int(flows.rejections.sum()),
        "peak_unfunded_target_margin_pct": (flows.margin_shortfall / flows.nav).max() * 100,
        "peak_end_underfunded_target_margin_pct": (flows.end_underfunded_target_margin / flows.nav).max() * 100,
        "end_underfunded_hours": int((flows.end_underfunded_target_margin > 1e-12).sum()),
    }
    for key in (
        "crypto_deployed",
        "equity_deployed",
        "crypto_short",
        "equity_short",
        "cash",
        "token",
        "unsettled",
        "broker",
        "dividends_due",
    ):
        ratio = holdings[key] / holdings.nav
        diag[f"mean_{key}_pct"] = 100 * ratio.mean()
    for key in ("fees", "funding", "idle_yield", "dividends"):
        diag[f"{key}_bp_start_nav"] = 10_000 * flows[key].sum() / first_nav
    return diag


def _fixed_order_cells(book, token_rate, periods, policy):
    """Attribute simple interest off-ledger on one zero-yield execution path."""
    if (
        not book.index.equals(token_rate.index)
        or book.idle_yield.ne(0).any()
        or ("margin_yield" in book.columns and book.margin_yield.ne(0).any())
    ):
        raise ValueError("Fixed-order attribution requires an aligned zero-yield book")
    bases = book[["idle_accrual_base", "margin_accrual_base", "equity_margin_accrual_base"]]
    if not np.isfinite(bases).all().all() or (bases < -1e-12).any().any():
        raise ValueError("Invalid collateral accrual balance")
    earnings = bases.mul(token_rate, axis=0)
    rows = []
    for period in periods:
        start, end = period["start_close"] - HOUR, period["end_close"] - HOUR
        elapsed = (book.index > start) & (book.index <= end)
        start_nav = book.at[start, "nav"]
        idle, margin, equity_margin = earnings.loc[elapsed].sum().to_numpy() / start_nav
        baseline = book.at[end, "nav"] / start_nav - 1
        for has_idle, has_margin in ((False, False), (True, False), (False, True), (True, True)):
            i = idle if has_idle else 0.0
            m = margin if has_margin else 0.0
            rows.append(
                {
                    "strategy": policy,
                    "period": period["period"],
                    "start_close": period["start_close"],
                    "end_close": period["end_close"],
                    "hours": int(elapsed.sum()),
                    "idle_yield_on": has_idle,
                    "margin_yield_on": has_margin,
                    "idle_interest_bp": i * 10000,
                    "margin_interest_bp": m * 10000,
                    "equity_margin_interest_bp": equity_margin * 10000 if has_margin else 0.0,
                    "crypto_margin_interest_bp": (margin - equity_margin) * 10000 if has_margin else 0.0,
                    "total_interest_bp": (i + m) * 10000,
                    "period_return_pct": (baseline + i + m) * 100,
                    "mean_idle_pct_start_nav": bases.loc[elapsed, "idle_accrual_base"].mean()
                    / start_nav
                    * 100,
                    "mean_posted_pct_start_nav": bases.loc[elapsed, "margin_accrual_base"].mean()
                    / start_nav
                    * 100,
                }
            )
    return rows


def run(output: Path = OUT) -> pd.DataFrame:
    from finda_perp.strategies.common_capital import simulate_common_capital

    crypto = load_crypto_inputs(END)
    equities = load_equity_inputs(END)
    panels = {**crypto, **equities}
    if len(crypto) != 5 or len(equities) != 10 or len(panels) != 15 or "SOXL" in panels:
        raise ValueError("Unexpected common-capital investment universe")
    closes = _calendar(equities)
    first = next(iter(panels.values()))
    clock = first.index
    rf = first.rf_h
    for symbol, panel in panels.items():
        if not panel.index.equals(clock) or not np.allclose(panel.rf_h, rf, rtol=0, atol=1e-12):
            raise ValueError(f"{symbol} disagrees with common time or risk-free grid")
    timestamps = pd.Series(clock)
    token = buidl_hourly_return(clock)
    wire = pd.Series(build_fedwire_hourly_mask(timestamps), index=clock)
    no_yield = pd.Series(0.0, index=clock)
    output.mkdir(parents=True, exist_ok=True)
    daily, records = _performance((1 + token).cumprod(), closes, rf, "token_only", "BUIDL")
    all_daily = [daily]
    fixed_order = []
    policy_inputs = {
        "volonly": panels,
        "fixed4": {symbol: panel.assign(leverage=4.0) for symbol, panel in panels.items()},
        "crowding": _crowding_inputs(crypto, equities, clock),
    }
    for policy, collateral in (
        ("volonly", "BUIDL"),
        ("fixed4", "BUIDL"),
        ("crowding", "BUIDL"),
        ("volonly", "USDT"),
        ("fixed4", "USDT"),
        ("crowding", "USDT"),
    ):
        inputs = policy_inputs[policy]
        rate = token if collateral == "BUIDL" else no_yield
        book, orders = simulate_common_capital(inputs, set(equities), rate, wire, buffer=0.02, cap=0.15)
        if not book.index.equals(clock):
            raise ValueError("Hourly capital ledger does not span all study bars")
        cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]
        if not np.isfinite(book[cols + ["nav"]]).all().all():
            raise ValueError("Non-finite balance in common capital book")
        np.testing.assert_allclose(book[cols].sum(axis=1), book.nav, rtol=0, atol=1e-10)
        daily, periods = _performance(book.nav, closes, rf, policy, collateral)
        if collateral == "USDT":
            fixed_order.extend(_fixed_order_cells(book, token, periods, policy))
        for row in periods:
            row.update(_diagnostics(book, row["start_close"] - HOUR, row["end_close"] - HOUR))
        records.extend(periods)
        all_daily.append(daily)
        stem = f"{policy}_{collateral.lower()}"
        book.rename_axis("bar_open_ts").to_csv(output / f"{stem}_hourly.csv")
        orders.to_csv(output / f"{stem}_orders.csv", index=False)
    pd.DataFrame(fixed_order).to_csv(output / "fixed_order_yield.csv", index=False)
    session_nav = pd.concat(all_daily, ignore_index=True)
    session_nav.to_csv(output / "session_nav.csv", index=False)
    _paired_intervals(session_nav).to_csv(output / "paired_bootstrap.csv", index=False)
    result = pd.DataFrame(records)
    result.to_csv(output / "summary.csv", index=False)

    # On-ledger OES collateral contract sensitivity (haircut, custody fee, equity margin eligibility, +1h crypto lag, equity-only)
    custody_25bp_h = float(np.expm1(np.log1p(0.0025) / HOURS_PER_YEAR))
    oes_specs = [
        ("volonly", "BUIDL_OnLedger_0h_0bp_All15", panels, set(equities), 0.0, True, True, 0.0, 0),
        ("fixed4", "BUIDL_OnLedger_0h_0bp_All15", policy_inputs["fixed4"], set(equities), 0.0, True, True, 0.0, 0),
        ("crowding", "BUIDL_OnLedger_0h_0bp_All15", policy_inputs["crowding"], set(equities), 0.0, True, True, 0.0, 0),
        ("volonly", "BUIDL_OES_0h_25bp_All15", panels, set(equities), 0.0, True, True, custody_25bp_h, 0),
        ("volonly", "BUIDL_OES_2h_25bp_All15", panels, set(equities), 0.02, True, True, custody_25bp_h, 0),
        ("fixed4", "BUIDL_OES_2h_25bp_All15", policy_inputs["fixed4"], set(equities), 0.02, True, True, custody_25bp_h, 0),
        ("crowding", "BUIDL_OES_2h_25bp_All15", policy_inputs["crowding"], set(equities), 0.02, True, True, custody_25bp_h, 0),
        ("volonly", "BUIDL_OES_2h_25bp_CryptoMarginOnly", panels, set(equities), 0.02, True, False, custody_25bp_h, 0),
        ("volonly", "BUIDL_OnLedger_0h_0bp_CryptoLag1h", panels, set(equities), 0.0, True, True, 0.0, 1),
        ("volonly", "BUIDL_OnLedger_0h_0bp_EquityOnly10", equities, set(equities), 0.0, True, True, 0.0, 0),
    ]
    passive_full = float(result.loc[result.strategy.eq("token_only") & result.period.eq("full"), "period_return_pct"].iloc[0])
    passive_net25_nav = (1 + (token - custody_25bp_h)).cumprod()
    _, passive_net25_periods = _performance(passive_net25_nav, closes, rf, "token_only", "BUIDL_net25bp")
    passive_net25_full = float(next(r for r in passive_net25_periods if r["period"] == "full")["period_return_pct"])
    oes_rows = []
    oes_daily_map: dict[tuple[str, str], pd.Series] = {}
    for pol, label, inp, eq_set, hcut, my_on, my_eq, c_h, c_lag in oes_specs:
        bk, ords = simulate_common_capital(
            inp,
            eq_set,
            token,
            wire,
            buffer=0.02,
            cap=0.15,
            margin_haircut=hcut,
            margin_yield_on=my_on,
            margin_yield_equities=my_eq,
            custody_fee_hourly=c_h,
            crypto_fill_lag_bars=c_lag,
        )
        cols = ["cash", "token", "spot_value", "margin", "haircut_lock", "unsettled", "broker", "dividends_due"]
        np.testing.assert_allclose(bk[cols].sum(axis=1), bk.nav, rtol=0, atol=1e-10)
        d_oes, p_oes = _performance(bk.nav, closes, rf, pol, label)
        full_p = next(r for r in p_oes if r["period"] == "full")
        start_b, stop_b = full_p["start_close"] - HOUR, full_p["end_close"] - HOUR
        diag_o = _diagnostics(bk, start_b, stop_b)
        h_nav = bk.nav.loc[start_b:stop_b]
        hourly_mdd = float((h_nav / h_nav.cummax() - 1).min() * 100.0)
        first_nav_o = bk.at[start_b, "nav"]
        flows_o = bk.loc[(bk.index > start_b) & (bk.index <= stop_b)]
        matched_passive = passive_net25_full if c_h > 0 else passive_full
        oes_rows.append(
            {
                "strategy": pol,
                "scenario": label,
                "haircut_pct": hcut * 100.0,
                "custody_fee_bp_ann": round(c_h * HOURS_PER_YEAR * 10_000.0, 1),
                "equity_margin_eligible": my_eq,
                "crypto_fill_lag_h": c_lag,
                "period_return_pct": full_p["period_return_pct"],
                "premium_vs_passive_pp": full_p["period_return_pct"] - passive_full,
                "passive_matched_custody_pct": matched_passive,
                "premium_vs_matched_passive_pp": full_p["period_return_pct"] - matched_passive,
                "close_mdd_pct": full_p["close_mdd_pct"],
                "hourly_mdd_pct": hourly_mdd,
                "excess_sharpe": full_p["excess_sharpe"],
                "margin_yield_bp_start_nav": float(flows_o.margin_yield.sum() / first_nav_o * 10_000.0),
                "mean_haircut_lock_pct": float((bk.loc[(bk.index >= start_b) & (bk.index < stop_b), "haircut_lock"] / bk.loc[(bk.index >= start_b) & (bk.index < stop_b), "nav"]).mean() * 100.0),
                **diag_o,
            }
        )
        oes_daily_map[(pol, label)] = d_oes.set_index("close_ts")["nav"]
    pd.DataFrame(oes_rows).to_csv(output / "oes_sensitivity.csv", index=False)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUT, help="Directory for hourly books, order logs and summary"
    )
    args = parser.parse_args()
    summary = run(args.output)
    print(
        summary[
            [
                "strategy",
                "collateral",
                "period",
                "period_return_pct",
                "close_mdd_pct",
                "excess_sharpe",
                "liquidations",
            ]
        ].to_string(index=False)
    )
