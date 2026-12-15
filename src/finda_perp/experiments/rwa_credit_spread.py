"""Replay On-Chain General USDC Pool Rate-Spread Diagnostic on Tokenized Treasury Collateral.

Implements `rwa_credit_spread_protocol.py` (frozen at commit `0d13616`) with
strict post-audit accounting, rate-convention, calendar, and scope hardening:
- Scope disclosure: DeFiLlama Ethereum `AaveV3_USDC` and `CompV3_USDC` reflect
  **general USDC pool variable borrow rates**, NOT permissioned tokenized-Treasury
  wrapper markets (e.g., Aave Horizon launched 2025-08-28). Results are therefore
  an upper-bound rate-spread diagnostic; daily pool available liquidity
  (`totalSupplyUsd - totalBorrowUsd`) is explicitly tracked and flagged.
- Apples-to-apples rate conventions: DeFiLlama Aave/Compound `apyBaseBorrow` is
  annualized borrow **APR** (`d_borrow = apr / 365`), whereas `sUSDe` and `sUSDS`
  `apyBase` are compounded **APY** (`d_target = expm1(log1p(apy) / 365)` and
  `target_apr = 365 * d_target` for spread comparison).
- Exact dollar debt/collateral ledger (no free daily leverage rebalancing),
  asymmetric Arm 1 mint/redeem fees (`4bp` entry / `3bp` exit base; `8bp / 6bp`
  stress), explicit terminal unwind cost on open positions at sample end, and
  total dollar turnover tracking.
- Complete UTC daily calendar reindexing (zero silent missing-day drops): new
  entries require 7 consecutive observed days; open debt accrues conservatively
  on prior observed borrow rate across missing pool-snapshot days (explicitly
  counted in `missing_rate_days`). `sUSDS` starts on `2025-02-22` per protocol.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from finda_perp.collateral.token_reports import hourly_returns, load_reports
from finda_perp.experiments.carry_theory_audit import (
    circular_block_bootstrap,
    newey_west_test,
)
from finda_perp.experiments.crypto_dynamic_collateral import prepare_crypto_context
from finda_perp.experiments.rwa_credit_spread_protocol import (
    BORROW_POOLS,
    CREDIT_BASE_RT_COST,
    CREDIT_ENTRY_HURDLE_APR,
    CREDIT_LTV,
    CREDIT_STRESS_RT_COST,
    GAS_USD_PER_SWITCH,
    LOOKBACK_DAYS,
    LOOP_BORROW_MULT,
    LOOP_ENTRY_HURDLE_APR,
    MAIN_END,
    MAIN_START,
    NAV_USD,
    TARGET_POOLS,
    USYC_START,
)

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/raw/rwa_credit"
OUT = ROOT / "results/runs/rwa_credit_spread"

SUSDS_PROTOCOL_START = pd.Timestamp("2025-02-22", tz="UTC")
# Exact asymmetric Circle mint/redeem schedule from frozen protocol (4bp mint + 3bp redeem)
LOOP_BASE_ENTRY_COST = 0.0004
LOOP_BASE_EXIT_COST = 0.0003
LOOP_STRESS_ENTRY_COST = 0.0008
LOOP_STRESS_EXIT_COST = 0.0006


def _record_file_hash(path: Path, sources: list[dict]) -> None:
    raw = path.read_bytes()
    sources.append(dict(
        url=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
    ))


def _fetch_llama(endpoint: str, dest: Path, sources: list[dict]) -> list[dict]:
    url = f"https://yields.llama.fi/{endpoint}"
    if dest.exists():
        raw = dest.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list) or not payload["data"]:
            raise ValueError(f"Invalid cached DeFiLlama payload at {dest}")
    else:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=25) as r:
            raw = r.read()
        payload = json.loads(raw)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list) or not payload["data"]:
            raise RuntimeError(f"Invalid DeFiLlama response for {url}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw)
            os.replace(tmp, dest)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    return payload["data"]


def _daily_series(records: list[dict], field: str, *, is_apy: bool = False) -> tuple[pd.Series, pd.Series]:
    """Extract deterministic UTC-daily daily-rate & annualized-APR series.

    If multiple snapshots occur on the same UTC date, keeps the latest timestamp
    deterministically. Converts APY fields via exact daily compounding
    `d = expm1(log1p(apy) / 365)` and `apr_eq = 365 * d`.
    """
    by_day: dict[pd.Timestamp, tuple[pd.Timestamp, float]] = {}
    for rec in records:
        val = rec.get(field)
        ts_raw = rec.get("timestamp")
        if val is None or ts_raw is None:
            continue
        fval = float(val) / 100.0
        if not np.isfinite(fval) or fval < -0.5:
            continue
        ts = pd.Timestamp(ts_raw).tz_convert("UTC")
        day = ts.floor("D")
        prev = by_day.get(day)
        if prev is None or ts >= prev[0]:
            by_day[day] = (ts, fval)
    if not by_day:
        raise ValueError(f"No valid observations found for field '{field}'")
    s_raw = pd.Series({d: v[1] for d, v in by_day.items()}).sort_index()
    if is_apy:
        d_rate = np.expm1(np.log1p(s_raw) / 365.0)
        apr_eq = d_rate * 365.0
    else:
        d_rate = s_raw / 365.0
        apr_eq = s_raw
    return d_rate, apr_eq


def _daily_available_liquidity(records: list[dict]) -> pd.Series:
    by_day: dict[pd.Timestamp, tuple[pd.Timestamp, float]] = {}
    for rec in records:
        sup = rec.get("totalSupplyUsd")
        bor = rec.get("totalBorrowUsd")
        ts_raw = rec.get("timestamp")
        if sup is None or bor is None or ts_raw is None:
            continue
        avail = float(sup) - float(bor)
        if not np.isfinite(avail):
            continue
        ts = pd.Timestamp(ts_raw).tz_convert("UTC")
        day = ts.floor("D")
        prev = by_day.get(day)
        if prev is None or ts >= prev[0]:
            by_day[day] = (ts, avail)
    return pd.Series({d: v[1] for d, v in by_day.items()}).sort_index()


def simulate_spread_strategy(
    d_collat: pd.Series,
    d_borrow: pd.Series,
    d_target: pd.Series,
    *,
    leverage_mult: float,
    entry_hurdle_apr: float,
    entry_cost_rate: float,
    exit_cost_rate: float,
    is_loop: bool = False,
    always_on: bool = False,
    avail_liq_usd: pd.Series | None = None,
) -> pd.DataFrame:
    """Strictly causal daily dollar debt/collateral ledger on a complete UTC calendar.

    - Reindexes inputs onto a complete daily UTC calendar covering the common
      start..end range (NO silent missing-day drops).
    - Day `t` allocation is decided strictly from trailing 7 consecutive observed
      days `(t-7 .. t-1)` of annualized spread `(365 * d_target - 365 * d_borrow)`.
      For `is_loop=True`, target return is smoothed over the 7-day compounded
      collateral return to avoid single-day weekend publication spikes.
    - Tracks explicit dollar balances (`collat_usd`, `target_usd`, `debt_usd`, `nav`)
      without free daily leverage rebalancing, charges asymmetric entry/exit costs
      plus Ethereum gas, and closes open positions on the final day (terminal unwind).
    """
    start_day = max(d_collat.index.min(), d_borrow.index.min(), d_target.index.min())
    end_day = min(d_collat.index.max(), d_borrow.index.max(), d_target.index.max())
    if start_day > end_day:
        raise ValueError("Empty date overlap across collateral, borrow, and target series")
    cal = pd.date_range(start_day, end_day, freq="D", tz="UTC")

    col = d_collat.reindex(cal)
    bor = d_borrow.reindex(cal)
    tgt = d_target.reindex(cal)
    if col.isna().any() or not np.isfinite(col.to_numpy()).all():
        raise ValueError("Collateral series contains missing or non-finite days on UTC calendar")

    rate_missing = bor.isna() | tgt.isna()
    # Strictly causal 7-day average spread APR requiring 7 consecutive observed days (no cross-gap rolling)
    if is_loop:
        # Compounded 7d trailing collateral rate annualized vs trailing 7d borrow APR
        col_7d_apr = (
            (1.0 + col).shift(1).rolling(LOOKBACK_DAYS, min_periods=LOOKBACK_DAYS)
            .apply(np.prod, raw=True) - 1.0
        ) * (365.0 / LOOKBACK_DAYS)
        bor_7d_apr = (bor * 365.0).shift(1).rolling(LOOKBACK_DAYS, min_periods=LOOKBACK_DAYS).mean()
        trail7_apr = col_7d_apr - bor_7d_apr
    else:
        spread_apr_raw = (tgt - bor) * 365.0
        trail7_apr = spread_apr_raw.shift(1).rolling(LOOKBACK_DAYS, min_periods=LOOKBACK_DAYS).mean()

    # For already-open debt/target accrual only, conservatively carry forward prior observed rate across missing snapshot days
    bor_accrual = bor.ffill()
    tgt_accrual = tgt.ffill()

    n = len(cal)
    col_arr = col.to_numpy(dtype=float)
    bor_arr = bor_accrual.to_numpy(dtype=float)
    tgt_arr = tgt_accrual.to_numpy(dtype=float)
    t7_arr = trail7_apr.to_numpy(dtype=float)
    miss_arr = rate_missing.to_numpy(dtype=bool)

    # Explicit dollar ledger state
    nav_s = NAV_USD
    nav_p = NAV_USD
    collat_usd = NAV_USD
    target_usd = 0.0
    debt_usd = 0.0
    pos = False

    r_pass = np.empty(n, dtype=float)
    r_strat = np.empty(n, dtype=float)
    active = np.zeros(n, dtype=bool)
    switches = np.zeros(n, dtype=int)
    turnover_usd = np.zeros(n, dtype=float)
    spread_apr_realized = (tgt_arr - bor_arr) * 365.0

    for i in range(n):
        prev_nav_s = nav_s
        prev_nav_p = nav_p
        # Decide day-t allocation strictly using prior-day trailing 7d signal
        if always_on:
            # Cannot open on a day without any prior or current valid borrow/target rate
            new_pos = bool(np.isfinite(bor_arr[i]) and np.isfinite(tgt_arr[i]))
        else:
            t7 = t7_arr[i]
            if not np.isfinite(t7):
                # Do not open on missing/insufficient history; hold existing position if already open
                new_pos = pos
            elif not pos and t7 > entry_hurdle_apr:
                new_pos = True
            elif pos and t7 < 0.0:
                new_pos = False
            else:
                new_pos = pos

        # Execute enter / exit transition at start of day t before day-t accrual
        if new_pos and not pos:
            borrow_amt = leverage_mult * nav_s
            fee = borrow_amt * entry_cost_rate + GAS_USD_PER_SWITCH
            nav_s -= fee
            if nav_s <= 0.0:
                raise ValueError(f"Strategy NAV depleted on entry at {cal[i]}")
            if is_loop:
                collat_usd = nav_s + borrow_amt
                target_usd = 0.0
            else:
                collat_usd = nav_s
                target_usd = borrow_amt
            debt_usd = borrow_amt
            pos = True
            switches[i] += 1
            turnover_usd[i] += borrow_amt
        elif (not new_pos) and pos:
            unwind_notional = debt_usd if is_loop else target_usd
            fee = unwind_notional * exit_cost_rate + GAS_USD_PER_SWITCH
            nav_s = collat_usd + target_usd - debt_usd - fee
            if nav_s <= 0.0:
                raise ValueError(f"Strategy NAV depleted on exit at {cal[i]}")
            collat_usd = nav_s
            target_usd = 0.0
            debt_usd = 0.0
            pos = False
            switches[i] += 1
            turnover_usd[i] += unwind_notional

        active[i] = pos

        # Day-t accrual
        nav_p = prev_nav_p * (1.0 + col_arr[i])
        if pos:
            collat_usd *= (1.0 + col_arr[i])
            if not is_loop:
                target_usd *= (1.0 + tgt_arr[i])
            debt_usd *= (1.0 + bor_arr[i])
            nav_s = collat_usd + target_usd - debt_usd
        else:
            collat_usd *= (1.0 + col_arr[i])
            nav_s = collat_usd

        # Terminal unwind on final sample day so open positions do not escape exit cost
        if i == n - 1 and pos:
            unwind_notional = debt_usd if is_loop else target_usd
            fee = unwind_notional * exit_cost_rate + GAS_USD_PER_SWITCH
            nav_s -= fee
            collat_usd = nav_s
            target_usd = 0.0
            debt_usd = 0.0
            pos = False
            switches[i] += 1
            turnover_usd[i] += unwind_notional

        if nav_s <= 0.0 or nav_p <= 0.0:
            raise ValueError(f"Account depleted (NAV <= 0) at {cal[i]}")

        r_pass[i] = nav_p / prev_nav_p - 1.0
        r_strat[i] = nav_s / prev_nav_s - 1.0

    liq_col = avail_liq_usd.reindex(cal).to_numpy(dtype=float) if avail_liq_usd is not None else np.full(n, np.nan)
    return pd.DataFrame({
        "r_passive": r_pass,
        "r_strategy": r_strat,
        "active": active,
        "switch": switches,
        "turnover_usd": turnover_usd,
        "spread_apr": spread_apr_realized,
        "rate_missing": miss_arr,
        "avail_liq_usd": liq_col,
    }, index=cal)


def summarize_daily_run(
    sim: pd.DataFrame,
    *,
    window: str,
    arm: str,
    risk_tier: str,
    borrow_venue: str,
    target_name: str,
    mode: str,
    cost_tier: str,
    notional_usd: float,
) -> dict:
    r_s = sim["r_strategy"].to_numpy(dtype=float)
    r_p = sim["r_passive"].to_numpy(dtype=float)
    n = len(r_s)
    if n < 30:
        raise ValueError(f"Insufficient daily observations ({n}) for {window}/{arm}/{borrow_venue}/{target_name}")
    if not (np.isfinite(r_s).all() and np.isfinite(r_p).all()):
        raise ValueError("Non-finite daily returns in RWA simulation")
    if (r_s <= -1.0).any() or (r_p <= -1.0).any():
        raise ValueError("Daily return <= -100% in RWA simulation")

    years = n / 365.0
    nav_s = np.cumprod(1.0 + r_s)
    nav_p = np.cumprod(1.0 + r_p)
    cagr_s = float((nav_s[-1] ** (1.0 / years) - 1.0) * 100.0)
    cagr_p = float((nav_p[-1] ** (1.0 / years) - 1.0) * 100.0)
    diff = r_s - r_p
    nw = newey_west_test(diff, lag=14)
    lr_s = np.log1p(r_s)
    lr_p = np.log1p(r_p)
    cbb = circular_block_bootstrap(lr_s, lr_p, block_days=30, n_boot=10_000)

    # Ex-best 30-day block selected on the same log-return CAGR objective
    b30 = pd.Series(lr_s - lr_p).rolling(30).sum()
    best_end = int(b30.idxmax())
    keep = np.ones(n, dtype=bool)
    keep[max(0, best_end - 29):best_end + 1] = False
    ex_best_pp = float(
        (np.expm1(lr_s[keep].mean() * 365.0) - np.expm1(lr_p[keep].mean() * 365.0)) * 100.0
    )

    mdd_s = float(np.min(nav_s / np.maximum.accumulate(np.maximum(nav_s, 1.0)) - 1.0) * 100.0)
    neg_carry_days = int(((sim["active"]) & (sim["spread_apr"] < 0)).sum())
    tot_turnover = float(sim["turnover_usd"].sum())
    liq_series = sim["avail_liq_usd"].dropna()
    days_liq_lt = int((liq_series < notional_usd).sum()) if len(liq_series) else -1
    return dict(
        window=window,
        venue_scope="general_usdc_pool_upper_bound",
        arm=arm,
        risk_tier=risk_tier,
        borrow_venue=borrow_venue,
        target=target_name,
        mode=mode,
        cost_tier=cost_tier,
        n_days=n,
        missing_rate_days=int(sim["rate_missing"].sum()),
        days_liq_lt_notional=days_liq_lt,
        active_pct=float(sim["active"].mean() * 100.0),
        n_switches=int(sim["switch"].sum()),
        dollar_turnover_usd=tot_turnover,
        turnover_x_nav=tot_turnover / NAV_USD,
        neg_carry_active_days=neg_carry_days,
        passive_cagr_pct=cagr_p,
        strategy_cagr_pct=cagr_s,
        excess_cagr_pp=cagr_s - cagr_p,
        nw_t14=nw["t_stat"],
        nw_p1=nw["p_one_sided"],
        cbb30_ci_lo_pp=cbb["cagr_ci_lo_pp"],
        cbb30_ci_hi_pp=cbb["cagr_ci_hi_pp"],
        ex_best_30d_pp=ex_best_pp,
        mdd_pct=mdd_s,
        advance_hurdles_met=bool(
            cost_tier == "stress"
            and (cagr_s - cagr_p) > 0
            and nw["p_one_sided"] < 0.05
            and cbb["cagr_ci_lo_pp"] > 0
            and ex_best_pp > 0
        ),
    )


def run(directory: Path = OUT) -> dict[str, pd.DataFrame]:
    sources: list[dict] = []
    _record_file_hash(Path(__file__).with_name("rwa_credit_spread_protocol.py"), sources)
    _record_file_hash(Path(__file__), sources)

    # Exact daily compounded collateral returns (DTB3-20bp for Main, published USYC for post-launch)
    ctx = prepare_crypto_context()
    dtb3_daily_ret = (1.0 + ctx["token_h"]).resample("1D").prod() - 1.0
    feeds, _ = load_reports()
    usyc_clock = pd.date_range(USYC_START, MAIN_END + pd.Timedelta(hours=23), freq="h")
    usyc_daily_ret = (1.0 + hourly_returns(feeds["USYC"], usyc_clock)).resample("1D").prod() - 1.0

    # Borrow pools (DeFiLlama Aave/Compound apyBaseBorrow = annualized APR -> is_apy=False)
    borrows_d: dict[str, pd.Series] = {}
    borrows_liq: dict[str, pd.Series] = {}
    for bname, pid in BORROW_POOLS.items():
        recs = _fetch_llama(f"chartLendBorrow/{pid}", CACHE / f"borrow_{bname}.json", sources)
        borrows_d[bname], _ = _daily_series(recs, "apyBaseBorrow", is_apy=False)
        borrows_liq[bname] = _daily_available_liquidity(recs)

    # Target pools (DeFiLlama sUSDS / sUSDe apyBase = compounded APY -> is_apy=True)
    targets_d: dict[str, pd.Series] = {}
    for tname, pid in TARGET_POOLS.items():
        recs = _fetch_llama(f"chart/{pid}", CACHE / f"target_{tname}.json", sources)
        targets_d[tname], _ = _daily_series(recs, "apyBase", is_apy=True)

    rows: list[dict] = []
    for win_name, start_ts, d_col in (
        ("Main_DTB3", MAIN_START, dtb3_daily_ret),
        ("USYC_Published", USYC_START, usyc_daily_ret),
    ):
        col_slice = d_col.loc[start_ts:MAIN_END]

        # Arm 1: Pure Treasury Looping (3x total / 2x borrowed = $20M notional on $10M NAV)
        for bname, b_ser in borrows_d.items():
            b_slice = b_ser.loc[start_ts:MAIN_END]
            liq_slice = borrows_liq[bname].loc[start_ts:MAIN_END]
            for cost_tier, e_cost, x_cost in (
                ("base", LOOP_BASE_ENTRY_COST, LOOP_BASE_EXIT_COST),
                ("stress", LOOP_STRESS_ENTRY_COST, LOOP_STRESS_EXIT_COST),
            ):
                for mode, ao in (("causal_7d", False), ("always_on", True)):
                    sim = simulate_spread_strategy(
                        col_slice, b_slice, col_slice,
                        leverage_mult=LOOP_BORROW_MULT,
                        entry_hurdle_apr=LOOP_ENTRY_HURDLE_APR,
                        entry_cost_rate=e_cost, exit_cost_rate=x_cost,
                        is_loop=True, always_on=ao, avail_liq_usd=liq_slice,
                    )
                    rows.append(summarize_daily_run(
                        sim, window=win_name, arm="arm1_treasury_loop",
                        risk_tier="treasury_rate_inversion_only",
                        borrow_venue=bname, target_name="Treasury_Token",
                        mode=mode, cost_tier=cost_tier,
                        notional_usd=LOOP_BORROW_MULT * NAV_USD,
                    ))

        # Arm 2: Stable-Yield Carry (sUSDS / sUSDe at 50% LTV = $5M borrowed)
        for bname, b_ser in borrows_d.items():
            b_slice = b_ser.loc[start_ts:MAIN_END]
            liq_slice = borrows_liq[bname].loc[start_ts:MAIN_END]
            for tname, t_ser in targets_d.items():
                eff_start = max(start_ts, SUSDS_PROTOCOL_START) if tname == "sUSDS" else start_ts
                t_slice = t_ser.loc[eff_start:MAIN_END]
                c_sub = col_slice.loc[eff_start:MAIN_END]
                b_sub = b_slice.loc[eff_start:MAIN_END]
                l_sub = liq_slice.loc[eff_start:MAIN_END]
                if len(t_slice) < 60:
                    continue
                risk_lbl = "sky_protocol_savings" if tname == "sUSDS" else "ethena_synthetic_credit"
                for cost_tier, rt in (("base", CREDIT_BASE_RT_COST), ("stress", CREDIT_STRESS_RT_COST)):
                    for mode, ao in (("causal_7d", False), ("always_on", True)):
                        sim = simulate_spread_strategy(
                            c_sub, b_sub, t_slice,
                            leverage_mult=CREDIT_LTV,
                            entry_hurdle_apr=CREDIT_ENTRY_HURDLE_APR,
                            entry_cost_rate=rt / 2.0, exit_cost_rate=rt / 2.0,
                            is_loop=False, always_on=ao, avail_liq_usd=l_sub,
                        )
                        rows.append(summarize_daily_run(
                            sim, window=win_name, arm="arm2_rwa_stable_carry",
                            risk_tier=risk_lbl,
                            borrow_venue=bname, target_name=tname,
                            mode=mode, cost_tier=cost_tier,
                            notional_usd=CREDIT_LTV * NAV_USD,
                        ))

    summary = pd.DataFrame(rows)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "summary": summary,
        "sources": pd.DataFrame(sources).drop_duplicates(subset=["url"]),
    }
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    res = run()
    s = res["summary"]
    print(s[(s["cost_tier"] == "stress") & (s["mode"] == "causal_7d")][
        ["window", "arm", "borrow_venue", "target", "n_days", "missing_rate_days",
         "days_liq_lt_notional", "active_pct", "n_switches", "turnover_x_nav",
         "passive_cagr_pct", "strategy_cagr_pct", "excess_cagr_pp", "nw_t14", "nw_p1",
         "cbb30_ci_lo_pp", "ex_best_30d_pp", "advance_hurdles_met"]
    ].to_string(index=False))
