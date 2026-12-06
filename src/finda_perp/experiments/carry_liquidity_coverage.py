"""Historical price-only coverage of a frozen short on the fixed-zero BUIDL VolOnly book."""
from __future__ import annotations

import json
from statistics import NormalDist

import numpy as np
import pandas as pd

from finda_perp.collateral.cash_policy import replenishment_hours
from finda_perp.experiments.crypto_carry_overlay import (
    _extend_crypto_panels, _repair_missing_study_marks, load_asset_panels, run_crypto,
)
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols, run_equity
from finda_perp.experiments.joint_carry_overlay import ROOT
from finda_perp.strategies.equity_carry_sim import EQUITY_CARRY_DIR

HOUR = pd.offsets.Hour()
END_BAR = pd.Timestamp("2026-11-20 20:00Z")
SPLIT_DECISION = pd.Timestamp("2026-10-30 19:00Z")
OUT = ROOT / "results" / "runs" / "carry_liquidity_coverage"


def evaluate_symbol(positions, marks, decisions, hours, symbol, market):
    # Positions and OHLC are stamped with the opening hour of each completed bar.
    marks = marks.asfreq("h").where(lambda x: np.isfinite(x) & (x > 0))
    sigma = marks.M_close.pct_change(fill_method=None).rolling(480, min_periods=480).std(ddof=1)
    rows = []
    for t, horizon in zip(decisions, hours):
        prior = t - HOUR
        qty = positions.at[prior]
        main = t < SPLIT_DECISION
        end_limit = (SPLIT_DECISION if main else END_BAR) + HOUR
        end = t + int(horizon) * HOUR
        mark = marks.M_close.get(prior, np.nan)
        vol = sigma.get(prior, np.nan)
        row = dict(symbol=symbol, market=market, period="primary" if main else "november",
                   decision=t, end=end, hours=horizon, prior_short_qty=qty, starting_mark=mark,
                   sigma_h=vol, budget_rate=np.nan, adverse_rate=np.nan, exceeded=np.nan)
        if not np.isfinite(qty) or qty < 0:
            raise ValueError(f"Invalid reference position for {symbol} at {t}")
        if end > end_limit:
            row["status"] = "censored_end"
        elif qty == 0:
            row["status"] = "flat"
        elif not np.isfinite(vol) or not np.isfinite(mark):
            row["status"] = "missing_history"
        else:
            highs = marks.M_high.reindex(pd.date_range(t, periods=int(horizon), freq="h"))
            if highs.isna().any():
                row["status"] = "missing_high"
            else:
                budget = NormalDist().inv_cdf(.975) * vol * np.sqrt(horizon)
                adverse = max(0.0, float(highs.max()) / mark - 1.0)
                row.update(status="checked", budget_rate=budget, adverse_rate=adverse,
                           exceeded=int(adverse > budget))
        rows.append(row)
    return rows


def summarize(rows):
    results = []
    for keys, g in rows.groupby(["period", "market", "symbol"], sort=False):
        checked = g[g.status == "checked"]
        exceed = checked[checked.exceeded == 1]
        results.append(dict(period=keys[0], market=keys[1], symbol=keys[2],
                            decisions=g.decision.nunique(), checked=len(checked),
                            checked_dates=checked.decision.nunique(), exceeded=len(exceed),
                            exceeded_dates=exceed.decision.nunique(),
                            exceed_pct=100 * len(exceed) / len(checked) if len(checked) else np.nan,
                            first_checked=checked.decision.min(),
                            missing_history=int((g.status == "missing_history").sum()),
                            missing_high=int((g.status == "missing_high").sum()),
                            flat=int((g.status == "flat").sum()),
                            end_censored=int((g.status == "censored_end").sum()),
                            end_censored_held=int(((g.status == "censored_end") & (g.prior_short_qty > 0)).sum())))
    return pd.DataFrame(results)


def main():
    kw = dict(collateral="BUIDL", buffer=0.0, only_volonly=True, end=END_BAR)
    crypto, diagnostics = run_crypto(**kw, repair_mark_gaps=True)
    equity, _ = run_equity(**kw, include_soxl=False)
    decisions = pd.DatetimeIndex(equity.loc[equity.is_us_close, "time"].unique()).sort_values()
    hours = replenishment_hours(decisions).to_numpy(dtype=int)
    panels = load_asset_panels()
    _extend_crypto_panels(panels, END_BAR)
    records = []
    for market, frame in (("crypto", crypto), ("equity", equity)):
        for symbol, group in frame.groupby("symbol"):
            if market == "crypto":
                panel, _ = _repair_missing_study_marks(
                    panels[symbol], symbol, decisions[0] - pd.Timedelta(days=21), END_BAR)
                marks = panel.set_index("time")[["M_close", "M_high"]]
            else:
                raw = pd.read_csv(EQUITY_CARRY_DIR / f"{symbol}USDT_mark1h_full.csv")
                raw.index = pd.to_datetime(raw.open_time, unit="ms", utc=True)
                marks = raw[["close","high"]].rename(columns={"close":"M_close", "high":"M_high"})
            if marks.index.has_duplicates:
                raise ValueError(f"Duplicate hourly mark observation for {symbol}")
            records.extend(evaluate_symbol(group.set_index("time").short_qty, marks, decisions, hours,
                                           symbol, market))
    rows = pd.DataFrame(records)
    if set(equity.symbol.unique()) != set(invested_equity_symbols()):
        raise ValueError("Unexpected equity coverage universe")
    summary = pd.concat([summarize(rows), summarize(rows.assign(symbol="ALL"))], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "decisions.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "crypto_mark_receipts.json").write_text(json.dumps(diagnostics["mark_gap_archives"], indent=2))
    print(summary[summary.symbol == "ALL"].to_string(index=False))


if __name__ == "__main__":
    main()
