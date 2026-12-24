"""Replay Deribit BTC/ETH Options VRP on Tokenized Treasury Collateral.

Implements `deribit_vrp_protocol.py` (frozen at commit `0d13616`) with strict
post-audit causality and accounting hardening:
- Disjoint causal Friday windows: strike selection strictly from `[08:00, 09:00)`
  UTC non-block/non-combo orderbook trades at `09:00 UTC` spot `S_dec`, and
  execution strictly from post-decision `[09:00, 10:00)` UTC orderbook trades
  (`available_at < decision_ts <= fill_ts`), recording actual executed VWAP and
  empirical participation ratio against observed 1-hour volume.
- Official Deribit `07:30–08:00 UTC` delivery settlement prices (`get_delivery_prices`)
  instead of a Binance 08:00 spot proxy (inverse coin settlement modeled with
  immediate conversion at the official delivery index).
- Verified trade-history coverage only (`2024-11-22..2026-10-23`, 101 weeks;
  earlier 33 weeks are outside Deribit's public history retention and are NOT
  zero-padded into performance statistics), plus `USYC_Published` and `USYC_DTB3`
  66-week sub-windows.
- Fixed-dollar NAV recursion (`NAV_t = NAV_{t-1} * (1 + r_wait_t) + PnL_USD_t`),
  50/50 budget (`$500K` per leg per asset = `$2M` combined short notional) for
  `BTC+ETH`, independent per-asset VRP filtering, strictly post-rebalance perp
  hedge funding `(ts > prev_ts) & (ts <= d_ts)`, and causal `24:00 UTC` prior-day
  `RV30` alignment.
- Note: The OES column is a stylized waiting-account + option-overlay model
  (retaining 95% Treasury + 5% cash - 25bp custody plus option/hedge USD P&L);
  it does NOT simulate a full two-venue intraday margin/haircut/coin-conversion
  ledger.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from scipy.stats import norm

from finda_perp.collateral.token_reports import hourly_returns, load_reports
from finda_perp.evaluation import expected_shortfall_returns
from finda_perp.experiments.carry_theory_audit import newey_west_test
from finda_perp.experiments.crypto_dynamic_collateral import prepare_crypto_context
from finda_perp.experiments.deribit_vrp_protocol import (
    ASSETS,
    BASE_HALF_SPREAD_VOL_PTS,
    BASE_HEDGE_FEE_SIDE,
    CASH_BUFFER,
    CUSTODY_ANNUAL,
    LEG_NOTIONAL_USD,
    MAIN_FIRST_ENTRY,
    MAIN_LAST_ENTRY,
    NAV_USD,
    OPT_DELIVERY_FEE_UNDERLYING,
    OPT_TAKER_FEE_CAP,
    OPT_TAKER_FEE_UNDERLYING,
    SHORT_DELTA_MAX,
    SHORT_DELTA_MIN,
    STRESS_HALF_SPREAD_VOL_PTS,
    STRESS_HEDGE_FEE_SIDE,
    TARGET_SHORT_DELTA,
    TARGET_WING_DELTA,
    USYC_FIRST_ENTRY,
    VRP_FILTER_MIN_PTS,
    WING_DELTA_MAX,
    WING_DELTA_MIN,
)

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/raw/deribit_vrp"
OUT = ROOT / "results/runs/deribit_vrp"


def _atomic_write(dest: Path, blob: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=dest.suffix or ".json")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(blob)
        os.replace(tmp, dest)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def _record_file_hash(path: Path, sources: list[dict]) -> None:
    raw = path.read_bytes()
    sources.append(dict(
        url=str(path.relative_to(ROOT)),
        sha256=hashlib.sha256(raw).hexdigest(),
        bytes=len(raw),
    ))


def _fetch_cached_json(url: str, dest: Path, sources: list[dict]) -> dict:
    if dest.exists():
        raw = dest.read_bytes()
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("error") is not None or "result" not in payload:
            raise ValueError(f"Invalid cached JSON-RPC payload at {dest}")
    else:
        raw = None
        for attempt in range(5):
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urlopen(req, timeout=25) as r:
                    raw = r.read()
                break
            except (HTTPError, URLError) as exc:
                if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(0.5 * (2**attempt))
        if raw is None:
            raise RuntimeError(f"Failed to fetch {url}")
        payload = json.loads(raw)
        if not isinstance(payload, dict) or payload.get("error") is not None or "result" not in payload:
            raise RuntimeError(f"Deribit JSON-RPC error for {url}: {payload.get('error')}")
        _atomic_write(dest, raw)
    sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
    return payload


def b76_price(f: float, k: float, tau: float, iv: float, is_call: bool) -> float:
    """Black-76 undiscounted European option price in USD."""
    if not (np.isfinite(f) and np.isfinite(k) and np.isfinite(tau) and np.isfinite(iv)):
        raise ValueError("Non-finite input to b76_price")
    if f <= 0 or k <= 0:
        raise ValueError("Forward and strike must be strictly positive")
    if tau <= 0 or iv <= 0:
        return max(f - k, 0.0) if is_call else max(k - f, 0.0)
    sig_t = iv * np.sqrt(tau)
    d1 = (np.log(f / k) + 0.5 * sig_t**2) / sig_t
    d2 = d1 - sig_t
    if is_call:
        return float(f * norm.cdf(d1) - k * norm.cdf(d2))
    return float(k * norm.cdf(-d2) - f * norm.cdf(-d1))


def b76_delta(f: float, k: float, tau: float, iv: float, is_call: bool) -> float:
    """Black-76 option delta."""
    if not (np.isfinite(f) and np.isfinite(k) and np.isfinite(tau) and np.isfinite(iv)):
        raise ValueError("Non-finite input to b76_delta")
    if f <= 0 or k <= 0:
        raise ValueError("Forward and strike must be strictly positive")
    if tau <= 0 or iv <= 0:
        if is_call:
            return 1.0 if f > k else 0.0
        return -1.0 if f < k else 0.0
    sig_t = iv * np.sqrt(tau)
    d1 = (np.log(f / k) + 0.5 * sig_t**2) / sig_t
    return float(norm.cdf(d1)) if is_call else float(norm.cdf(d1) - 1.0)


def deribit_expiry_code(ts: pd.Timestamp) -> str:
    """Deribit uses single/double-digit day without leading zero, e.g., 8AUG25."""
    months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
    return f"{ts.day}{months[ts.month - 1]}{ts.year % 100:02d}"


def load_dvol_daily(asset: str, sources: list[dict]) -> pd.Series:
    """Fetch daily Deribit DVOL close across 2024-01-01..2026-10-31 in two <=900-day chunks."""
    chunks = [
        ("20240101_20250601", pd.Timestamp("2024-01-01", tz="UTC"), pd.Timestamp("2025-06-01", tz="UTC")),
        ("20250601_20261101", pd.Timestamp("2025-06-01", tz="UTC"), pd.Timestamp("2026-11-01", tz="UTC")),
    ]
    rows: dict[pd.Timestamp, float] = {}
    for tag, s, e in chunks:
        s_ms, e_ms = int(s.timestamp() * 1000), int(e.timestamp() * 1000)
        url = (
            f"https://www.deribit.com/api/v2/public/get_volatility_index_data"
            f"?currency={asset}&start_timestamp={s_ms}&end_timestamp={e_ms}&resolution=1D"
        )
        payload = _fetch_cached_json(url, CACHE / f"dvol_{asset}_{tag}.json", sources)
        for rec in payload.get("result", {}).get("data", []):
            day = pd.Timestamp(rec[0], unit="ms", tz="UTC").floor("D")
            val = float(rec[4])
            if np.isfinite(val) and val > 0:
                rows[day] = val
    return pd.Series(rows).sort_index()


def load_delivery_prices(asset: str, sources: list[dict]) -> pd.Series:
    """Fetch official Deribit 07:30-08:00 UTC delivery prices (paginated by offset)."""
    idx_name = f"{asset.lower()}_usd"
    rows: dict[pd.Timestamp, float] = {}
    for offset in range(0, 1100, 100):
        url = (
            f"https://www.deribit.com/api/v2/public/get_delivery_prices"
            f"?index_name={idx_name}&count=100&offset={offset}"
        )
        payload = _fetch_cached_json(url, CACHE / f"delivery_{idx_name}_off{offset}.json", sources)
        recs = payload.get("result", {}).get("data", [])
        if not recs:
            break
        for rec in recs:
            d = pd.Timestamp(rec["date"], tz="UTC").floor("D")
            px = float(rec["delivery_price"])
            if np.isfinite(px) and px > 0:
                rows[d] = px
        if d <= pd.Timestamp("2024-04-01", tz="UTC"):
            break
    return pd.Series(rows).sort_index()


def fetch_friday_option_trades(asset: str, entry_ts: pd.Timestamp, sources: list[dict]) -> list[dict]:
    """Fetch all executed option trades in [entry_ts, entry_ts + 2h) UTC with trade_id dedupe."""
    s_ms = int(entry_ts.timestamp() * 1000)
    e_ms = int((entry_ts + pd.Timedelta(hours=2)).timestamp() * 1000)
    date_tag = entry_ts.strftime("%Y%m%d")
    dest = CACHE / "trades" / f"{asset}_{date_tag}.json"
    canonical_url = f"https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time?currency={asset}&kind=option&date={date_tag}"
    if dest.exists():
        raw = dest.read_bytes()
        data = json.loads(raw)
        if not isinstance(data, list):
            raise ValueError(f"Expected list in trade cache {dest}")
        sources.append(dict(url=canonical_url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        return data

    seen_ids: set[str] = set()
    all_trades: list[dict] = []
    cur_start = s_ms
    for _ in range(50):
        url = (
            f"https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time"
            f"?currency={asset}&kind=option&start_timestamp={cur_start}&end_timestamp={e_ms - 1}"
            f"&count=1000&sorting=asc"
        )
        raw = None
        for attempt in range(5):
            req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urlopen(req, timeout=25) as r:
                    raw = r.read()
                break
            except (HTTPError, URLError) as exc:
                if isinstance(exc, HTTPError) and exc.code not in (429, 500, 502, 503, 504):
                    raise
                time.sleep(0.5 * (2**attempt))
        if raw is None:
            raise RuntimeError(f"Failed fetching Deribit trades for {asset} {date_tag}")
        payload = json.loads(raw)
        if payload.get("error") is not None or "result" not in payload:
            raise RuntimeError(f"Deribit JSON-RPC error for {asset} {date_tag}: {payload.get('error')}")
        res = payload["result"]
        batch = res.get("trades", [])
        added = 0
        for tr in batch:
            ts_ms = int(tr.get("timestamp", -1))
            if not (s_ms <= ts_ms < e_ms):
                continue
            tid = str(tr.get("trade_id", f"{ts_ms}_{tr.get('trade_seq', '')}"))
            if tid not in seen_ids:
                seen_ids.add(tid)
                all_trades.append(tr)
                added += 1
        if not res.get("has_more") or not batch:
            break
        last_ts = int(batch[-1]["timestamp"])
        # Advance cursor; if last_ts didn't move and nothing new was added, advance by 1ms
        nxt = last_ts if (last_ts > cur_start and added > 0) else last_ts + 1
        if nxt >= e_ms:
            break
        cur_start = nxt
    else:
        raise RuntimeError(f"Pagination cap exceeded for {asset} {date_tag}")

    blob = json.dumps(all_trades).encode()
    _atomic_write(dest, blob)
    sources.append(dict(url=canonical_url, sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob)))
    return all_trades


def _is_regular_orderbook_trade(tr: dict) -> bool:
    """Exclude off-book block trades, combo trades, and forced liquidations."""
    if tr.get("block_trade_id") or tr.get("combo_id") or tr.get("combo_trade_id") or tr.get("liquidation"):
        return False
    return True


def _aggregate_inst_trades(trades: list[dict], prefix: str, start_ms: int, end_ms: int) -> dict[str, dict]:
    """Aggregate regular orderbook trades strictly within [start_ms, end_ms)."""
    by_inst: dict[str, list[tuple[float, float, float, float, str]]] = {}
    for tr in trades:
        if not _is_regular_orderbook_trade(tr):
            continue
        ts_ms = int(tr.get("timestamp", -1))
        if not (start_ms <= ts_ms < end_ms):
            continue
        inst = tr.get("instrument_name", "")
        if not inst.startswith(prefix):
            continue
        try:
            iv = float(tr["iv"]) / 100.0
            amt = float(tr["amount"])
            px = float(tr["price"])
            mark = float(tr["mark_price"])
            idx_px = float(tr["index_price"])
        except (KeyError, TypeError, ValueError):
            continue
        vals = (iv, amt, px, mark, idx_px)
        if not all(np.isfinite(v) for v in vals):
            continue
        if not (0.01 < iv <= 5.0 and amt > 0 and px > 0 and mark > 0 and idx_px > 0):
            continue
        direction = str(tr.get("direction", "")).lower()
        by_inst.setdefault(inst, []).append((amt, iv, px * idx_px, mark * idx_px, direction))

    out: dict[str, dict] = {}
    for inst, recs in by_inst.items():
        parts = inst.split("-")
        if len(parts) != 4 or parts[3] not in ("C", "P"):
            continue
        strike = float(parts[2])
        if not (np.isfinite(strike) and strike > 0):
            continue
        amts = np.array([r[0] for r in recs], dtype=float)
        ivs = np.array([r[1] for r in recs], dtype=float)
        execs_usd = np.array([r[2] for r in recs], dtype=float)
        marks_usd = np.array([r[3] for r in recs], dtype=float)
        dirs = [r[4] for r in recs]
        tot_amt = float(amts.sum())
        out[inst] = dict(
            instrument=inst,
            strike=strike,
            is_call=(parts[3] == "C"),
            iv=float(np.sum(amts * ivs) / tot_amt),
            exec_usd=float(np.sum(amts * execs_usd) / tot_amt),
            mark_usd=float(np.sum(amts * marks_usd) / tot_amt),
            volume_coins=tot_amt,
            sell_coins=float(sum(a for a, d in zip(amts, dirs) if d == "sell")),
            buy_coins=float(sum(a for a, d in zip(amts, dirs) if d == "buy")),
            n_trades=len(recs),
        )
    return out


def select_and_fill_weekly_strikes(
    trades: list[dict],
    asset: str,
    entry_ts: pd.Timestamp,
    decision_ts: pd.Timestamp,
    expiry_ts: pd.Timestamp,
    s_dec: float,
) -> dict | None:
    """Strictly causal two-stage selection and execution.

    Stage 1 (Observation): `[entry_ts, decision_ts)` UTC regular orderbook trades
      plus `S_dec` at `decision_ts` select 25D short legs and 10D wing strikes.
    Stage 2 (Execution): `[decision_ts, decision_ts + 1h)` UTC regular orderbook
      trades supply post-decision executed VWAP (`exec_usd`), mark (`mark_usd`),
      and observed liquidity for the already-chosen strikes.
    """
    if not (np.isfinite(s_dec) and s_dec > 0):
        raise ValueError("s_dec must be finite and positive")
    code = deribit_expiry_code(expiry_ts)
    prefix = f"{asset}-{code}-"
    obs_start_ms = int(entry_ts.timestamp() * 1000)
    dec_ms = int(decision_ts.timestamp() * 1000)
    fill_end_ms = int((decision_ts + pd.Timedelta(hours=1)).timestamp() * 1000)

    obs = _aggregate_inst_trades(trades, prefix, obs_start_ms, dec_ms)
    if not obs:
        return None
    tau_dec = float((expiry_ts - decision_ts).total_seconds() / (365.0 * 86400.0))
    calls, puts = [], []
    for rec in obs.values():
        d = b76_delta(s_dec, rec["strike"], tau_dec, rec["iv"], rec["is_call"])
        item = {**rec, "delta": d}
        if rec["is_call"] and rec["strike"] > s_dec:
            calls.append(item)
        elif (not rec["is_call"]) and rec["strike"] < s_dec:
            puts.append(item)

    sc_cands = [c for c in calls if SHORT_DELTA_MIN <= c["delta"] <= SHORT_DELTA_MAX]
    sp_cands = [p for p in puts if SHORT_DELTA_MIN <= abs(p["delta"]) <= SHORT_DELTA_MAX]
    if not sc_cands or not sp_cands:
        return None
    sc_obs = min(sc_cands, key=lambda c: abs(c["delta"] - TARGET_SHORT_DELTA))
    sp_obs = min(sp_cands, key=lambda p: abs(abs(p["delta"]) - TARGET_SHORT_DELTA))

    wc_cands = [c for c in calls if c["strike"] > sc_obs["strike"] and WING_DELTA_MIN <= c["delta"] <= WING_DELTA_MAX]
    wp_cands = [p for p in puts if p["strike"] < sp_obs["strike"] and WING_DELTA_MIN <= abs(p["delta"]) <= WING_DELTA_MAX]
    wc_obs = min(wc_cands, key=lambda c: abs(c["delta"] - TARGET_WING_DELTA)) if wc_cands else None
    wp_obs = min(wp_cands, key=lambda p: abs(abs(p["delta"]) - TARGET_WING_DELTA)) if wp_cands else None

    # Stage 2: Strictly post-decision [decision_ts, decision_ts + 1h) fills
    fills = _aggregate_inst_trades(trades, prefix, dec_ms, fill_end_ms)
    if sc_obs["instrument"] not in fills or sp_obs["instrument"] not in fills:
        return None
    sc_fill = {**fills[sc_obs["instrument"]], "obs_delta": sc_obs["delta"]}
    sp_fill = {**fills[sp_obs["instrument"]], "obs_delta": sp_obs["delta"]}

    wc_fill = None
    wp_fill = None
    if wc_obs is not None and wp_obs is not None:
        if wc_obs["instrument"] in fills and wp_obs["instrument"] in fills:
            wc_fill = {**fills[wc_obs["instrument"]], "obs_delta": wc_obs["delta"]}
            wp_fill = {**fills[wp_obs["instrument"]], "obs_delta": wp_obs["delta"]}

    return dict(short_call=sc_fill, short_put=sp_fill, wing_call=wc_fill, wing_put=wp_fill)


def _opt_entry_fee(s0: float, opt_usd: float) -> float:
    return min(OPT_TAKER_FEE_UNDERLYING * s0, OPT_TAKER_FEE_CAP * max(opt_usd, 0.0))


def _opt_delivery_fee(s_t: float, payoff_usd: float) -> float:
    if payoff_usd <= 0:
        return 0.0
    return min(OPT_DELIVERY_FEE_UNDERLYING * s_t, OPT_TAKER_FEE_CAP * payoff_usd)


def _simulate_cycle_hedge(
    short_call: dict,
    short_put: dict,
    wing_call: dict | None,
    wing_put: dict | None,
    qty: float,
    entry_ts: pd.Timestamp,
    expiry_ts: pd.Timestamp,
    perp_panel: pd.DataFrame,
    fund_raw: pd.DataFrame,
    dvol: pd.Series,
) -> tuple[float, float, float, float]:
    """Daily 08:00 UTC Black-76 delta re-hedge on perp with strictly post-entry funding `(prev_ts, d_ts]`.

    Returns `(hedge_price_pnl, hedge_fund_pnl, traded_notional, max_abs_delta)`.
    """
    hedge_days = pd.date_range(entry_ts + pd.Timedelta(days=1), expiry_ts - pd.Timedelta(days=1), freq="D", tz="UTC")
    pos = 0.0
    price_pnl = 0.0
    fund_pnl = 0.0
    traded_notional = 0.0
    last_px = float(perp_panel.at[entry_ts, "F_open"])
    prev_ts = entry_ts
    max_delta = 0.0

    def _apply_funding(t0: pd.Timestamp, t1: pd.Timestamp, cur_pos: float) -> float:
        if cur_pos == 0.0:
            return 0.0
        # Strictly after trade timestamp t0 and up to/including settlement at t1
        f_sub = fund_raw.loc[(fund_raw["ts"] > t0) & (fund_raw["ts"] <= t1)]
        tot = 0.0
        for fr in f_sub.itertuples():
            fmark = float(fr.funding_mark_price)
            if not (np.isfinite(fmark) and fmark > 0):
                # Causal fallback: perp open at exact settlement hour (never future rebalance price)
                h_ts = fr.ts.floor("h")
                if h_ts not in perp_panel.index:
                    raise ValueError(f"Missing causal funding mark and perp price at {h_ts}")
                fmark = float(perp_panel.at[h_ts, "F_open"])
            tot += -cur_pos * float(fr.fundingRate) * fmark
        return tot

    for d_ts in hedge_days:
        if d_ts not in perp_panel.index:
            raise ValueError(f"Missing perp hourly bar at hedge timestamp {d_ts}")
        obs_ts = d_ts - pd.Timedelta(hours=1)
        if obs_ts not in perp_panel.index or "F_close" not in perp_panel.columns:
            raise ValueError(f"Strict causal hedging requires prior completed hour F_close at {obs_ts}")
        obs_px = float(perp_panel.at[obs_ts, "F_close"])
        px = float(perp_panel.at[d_ts, "F_open"])
        if not (np.isfinite(obs_px) and obs_px > 0 and np.isfinite(px) and px > 0):
            raise ValueError(f"Non-positive perp observation or fill price at {obs_ts}/{d_ts}")
        if pos != 0.0:
            price_pnl += pos * (px - last_px)
            fund_pnl += _apply_funding(prev_ts, d_ts, pos)
        # Strictly causal (`decision_ts < fill_ts`): compute Black-76 delta from prior completed
        # hour's close (`obs_ts = d_ts - 1h`), then execute `target_pos` at `d_ts` open (`px`).
        tau_rem = float((expiry_ts - d_ts).total_seconds() / (365.0 * 86400.0))
        prior_day = (d_ts - pd.Timedelta(days=1)).floor("D")
        iv_ref = float(dvol.get(prior_day, np.nan)) / 100.0
        if not np.isfinite(iv_ref) or iv_ref <= 0.05:
            iv_ref = 0.5 * (short_call["iv"] + short_put["iv"])
        opt_delta = (
            -b76_delta(obs_px, short_call["strike"], tau_rem, iv_ref, True)
            - b76_delta(obs_px, short_put["strike"], tau_rem, iv_ref, False)
        )
        if wing_call is not None and wing_put is not None:
            opt_delta += (
                b76_delta(obs_px, wing_call["strike"], tau_rem, iv_ref, True)
                + b76_delta(obs_px, wing_put["strike"], tau_rem, iv_ref, False)
            )
        max_delta = max(max_delta, abs(opt_delta))
        target_pos = -qty * opt_delta
        traded_notional += abs(target_pos - pos) * px
        pos = target_pos
        last_px = px
        prev_ts = d_ts

    if expiry_ts not in perp_panel.index:
        raise ValueError(f"Missing perp hourly bar at expiry {expiry_ts}")
    end_px = float(perp_panel.at[expiry_ts, "F_open"])
    if pos != 0.0:
        price_pnl += pos * (end_px - last_px)
        fund_pnl += _apply_funding(prev_ts, expiry_ts, pos)
        traded_notional += abs(pos) * end_px
    return price_pnl, fund_pnl, traded_notional, max_delta


def _summarize_weekly_series(
    weeks_df: pd.DataFrame,
    pnl_col: str,
    traded_col: str,
    passive_wk_ret: pd.Series,
    waiting_wk_ret: pd.Series,
    label: str,
    window_name: str,
) -> dict:
    """Fixed-dollar NAV compounding for Passive, Waiting, USDC-margin, and OES-margin accounts."""
    idx = weeks_df["expiry_utc"]
    r_pass = passive_wk_ret.loc[idx].to_numpy(dtype=float)
    r_wait = waiting_wk_ret.loc[idx].to_numpy(dtype=float)
    pnl_usd = weeks_df[pnl_col].to_numpy(dtype=float)
    traded_flags = weeks_df[traded_col].to_numpy(dtype=bool)
    n_wks = len(pnl_usd)
    if n_wks < 8:
        raise ValueError(f"Insufficient weekly observations ({n_wks}) for {window_name}/{label}")
    if not (np.isfinite(r_pass).all() and np.isfinite(r_wait).all() and np.isfinite(pnl_usd).all()):
        raise ValueError(f"Non-finite values in weekly series for {window_name}/{label}")

    # Exact fixed-dollar NAV recursion: NAV_t = NAV_{t-1} * (1 + r_wait_t) + PnL_USD_t
    nav_pass_curve = np.empty(n_wks, dtype=float)
    nav_wait_curve = np.empty(n_wks, dtype=float)
    nav_usdc_curve = np.empty(n_wks, dtype=float)
    nav_oes_curve = np.empty(n_wks, dtype=float)
    p_cur = w_cur = u_cur = o_cur = NAV_USD
    r_usdc = np.empty(n_wks, dtype=float)
    r_oes = np.empty(n_wks, dtype=float)
    for i in range(n_wks):
        p_nxt = p_cur * (1.0 + r_pass[i])
        w_nxt = w_cur * (1.0 + r_wait[i])
        u_nxt = u_cur + pnl_usd[i]
        o_nxt = o_cur * (1.0 + r_wait[i]) + pnl_usd[i]
        if min(p_nxt, w_nxt, u_nxt, o_nxt) <= 0.0:
            raise ValueError(f"Account depleted (NAV <= 0) at week {i} in {window_name}/{label}")
        r_usdc[i] = u_nxt / u_cur - 1.0
        r_oes[i] = o_nxt / o_cur - 1.0
        nav_pass_curve[i] = p_nxt
        nav_wait_curve[i] = w_nxt
        nav_usdc_curve[i] = u_nxt
        nav_oes_curve[i] = o_nxt
        p_cur, w_cur, u_cur, o_cur = p_nxt, w_nxt, u_nxt, o_nxt

    years = n_wks * 7.0 / 365.0
    cagr_pass = ((nav_pass_curve[-1] / NAV_USD) ** (1.0 / years) - 1.0) * 100.0
    cagr_wait = ((nav_wait_curve[-1] / NAV_USD) ** (1.0 / years) - 1.0) * 100.0
    cagr_usdc = ((nav_usdc_curve[-1] / NAV_USD) ** (1.0 / years) - 1.0) * 100.0
    cagr_oes = ((nav_oes_curve[-1] / NAV_USD) ** (1.0 / years) - 1.0) * 100.0

    diff_pass = r_oes - r_pass
    nw_pass = newey_west_test(diff_pass, lag=4)
    nw_ann_pp = float(diff_pass.mean() * (365.0 / 7.0) * 100.0)
    lr_oes = np.log1p(r_oes)
    lr_pass = np.log1p(r_pass)
    rng = np.random.default_rng(42)
    b_len = 4
    n_boot = 10_000
    k_blk = int(np.ceil(n_wks / b_len))
    starts = rng.integers(0, n_wks, size=(n_boot, k_blk))
    b_idx = (starts[:, :, None] + np.arange(b_len)[None, None, :]).reshape(n_boot, -1)[:, :n_wks] % n_wks
    cagr_boot = (
        np.expm1(lr_oes[b_idx].mean(axis=1) * (365.0 / 7.0))
        - np.expm1(lr_pass[b_idx].mean(axis=1) * (365.0 / 7.0))
    ) * 100.0

    # Ex-best 4-week block chosen on the same log-return CAGR objective
    lr_diff = lr_oes - lr_pass
    cum_block = pd.Series(lr_diff).rolling(4).sum()
    best_end = int(cum_block.idxmax())
    drop_mask = np.ones(n_wks, dtype=bool)
    drop_mask[max(0, best_end - 3):best_end + 1] = False
    ex_best_cagr_diff = float(
        (np.expm1(lr_oes[drop_mask].mean() * (365.0 / 7.0))
         - np.expm1(lr_pass[drop_mask].mean() * (365.0 / 7.0))) * 100.0
    )

    oes_rel = nav_oes_curve / NAV_USD
    mdd_oes = float(np.min(oes_rel / np.maximum.accumulate(np.maximum(oes_rel, 1.0)) - 1.0) * 100.0)
    es975_wk = float(expected_shortfall_returns(r_oes, alpha=0.975) * 100.0)
    ir_vs_pass = float(diff_pass.mean() / diff_pass.std(ddof=1) * np.sqrt(365.0 / 7.0)) if diff_pass.std(ddof=1) > 0 else float("nan")
    ci_lo, ci_hi = float(np.quantile(cagr_boot, 0.025)), float(np.quantile(cagr_boot, 0.975))
    is_stress = pnl_col.endswith("_stress")

    part_col = "condor_max_part_pct" if pnl_col.startswith("condor_") else "strangle_max_part_pct"
    active_parts = weeks_df.loc[traded_flags, part_col].dropna()
    med_part = float(active_parts.median()) if len(active_parts) else float("nan")
    max_part = float(active_parts.max()) if len(active_parts) else float("nan")

    return dict(
        window=window_name,
        strategy=label,
        pnl_tier=pnl_col,
        n_weeks=n_wks,
        traded_weeks=int(traded_flags.sum()),
        passive_cagr_pct=cagr_pass,
        waiting_cagr_pct=cagr_wait,
        usdc_cagr_pct=cagr_usdc,
        oes_cagr_pct=cagr_oes,
        cum_pnl_usd=float(pnl_usd.sum()),
        v_oes_pp=cagr_oes - cagr_usdc,
        v_vs_waiting_pp=cagr_oes - cagr_wait,
        v_investment_pp=cagr_oes - cagr_pass,
        nw_ann_pp=nw_ann_pp,
        nw_t4=nw_pass["t_stat"],
        nw_p1=nw_pass["p_one_sided"],
        cbb4_ci_lo_pp=ci_lo,
        cbb4_ci_hi_pp=ci_hi,
        ex_best_4w_vs_pass_pp=ex_best_cagr_diff,
        ir_vs_pass=ir_vs_pass,
        mdd_oes_pct=mdd_oes,
        worst_week_pct=float(r_oes.min() * 100.0),
        es975_week_pct=es975_wk,
        es975_n_weeks=round(0.025 * n_wks, 3),
        median_participation_pct=med_part,
        max_participation_pct=max_part,
        advance_hurdles_met=bool(
            is_stress
            and (cagr_oes - cagr_pass) > 0
            and nw_pass["p_one_sided"] < 0.05
            and ci_lo > 0
            and ex_best_cagr_diff > 0
        ),
    )


def run(directory: Path = OUT) -> dict[str, pd.DataFrame]:
    sources: list[dict] = []
    _record_file_hash(Path(__file__).with_name("deribit_vrp_protocol.py"), sources)
    _record_file_hash(Path(__file__), sources)

    ctx = prepare_crypto_context()
    token_dtb3_h = ctx["token_h"]
    feeds, _ = load_reports()
    usyc_clock = pd.date_range(USYC_FIRST_ENTRY, pd.Timestamp("2026-10-31 23:00:00", tz="UTC"), freq="h")
    token_usyc_h = hourly_returns(feeds["USYC"], usyc_clock)
    custody_h = float(np.expm1(np.log1p(CUSTODY_ANNUAL) / 8760.0))

    fridays = pd.date_range(MAIN_FIRST_ENTRY, MAIN_LAST_ENTRY, freq="7D", tz="UTC")
    all_cycles: list[dict] = []

    for asset in ASSETS:
        sym = f"{asset}USDT"
        panel_path = sorted((ROOT / "data/raw/crypto_arb").glob(f"{sym}_hourly_panel_*.csv"))[-1]
        fund_path = ROOT / f"data/raw/crypto_arb/{sym}_funding_raw.csv"
        _record_file_hash(panel_path, sources)
        _record_file_hash(fund_path, sources)

        panel = pd.read_csv(panel_path, usecols=["time", "S_open", "F_open", "F_close"])
        panel.index = pd.to_datetime(panel["time"], utc=True)
        panel = panel[~panel.index.duplicated(keep="last")].sort_index()
        # Causal trailing 30d realized vol ending at 00:00 UTC of entry day (= 24:00 UTC close of prior_day,
        # strictly 9 hours before 09:00 UTC decision and aligned 1:1 with Deribit prior_day DVOL close)
        midnight_px = panel["S_open"].resample("1D").first().dropna()
        rv30_midnight = np.log(midnight_px / midnight_px.shift(1)).rolling(30, min_periods=30).std() * np.sqrt(365.0) * 100.0
        dvol = load_dvol_daily(asset, sources)
        delivery_px = load_delivery_prices(asset, sources)

        fund_raw = pd.read_csv(fund_path)
        fund_raw["ts"] = pd.to_datetime(fund_raw["fundingTime_ms"], unit="ms", utc=True)
        fund_raw = fund_raw.sort_values("ts").reset_index(drop=True)

        with ThreadPoolExecutor(max_workers=6) as pool:
            trade_batches = list(pool.map(lambda dt: fetch_friday_option_trades(asset, dt, sources), fridays))

        for entry_ts, trades in zip(fridays, trade_batches):
            decision_ts = entry_ts + pd.Timedelta(hours=1)  # 09:00 UTC
            expiry_ts = entry_ts + pd.Timedelta(days=7)     # next Friday 08:00 UTC
            if decision_ts not in panel.index or expiry_ts not in panel.index:
                raise ValueError(f"Missing spot/perp hourly panel for {asset} at {decision_ts} or {expiry_ts}")
            s_dec = float(panel.at[decision_ts, "S_open"])
            exp_day = expiry_ts.floor("D")
            if exp_day not in delivery_px.index:
                raise ValueError(f"Missing official Deribit delivery price for {asset} on {exp_day.date()}")
            st_delivery = float(delivery_px.at[exp_day])
            prior_day = (entry_ts - pd.Timedelta(days=1)).floor("D")
            entry_day = entry_ts.floor("D")
            dvol_prev = float(dvol.get(prior_day, np.nan))
            rv30_prev = float(rv30_midnight.get(entry_day, np.nan))
            vrp_spread_prev = dvol_prev - rv30_prev if np.isfinite([dvol_prev, rv30_prev]).all() else np.nan
            vrp_filter_on = bool(np.isfinite(vrp_spread_prev) and vrp_spread_prev > VRP_FILTER_MIN_PTS)

            if not trades:
                all_cycles.append(dict(
                    asset=asset, entry_utc=entry_ts, decision_utc=decision_ts, expiry_utc=expiry_ts,
                    data_status="history_unavailable",
                    s_dec=s_dec, st_delivery=st_delivery,
                    dvol_prev=dvol_prev, rv30_prev=rv30_prev, vrp_filter_on=vrp_filter_on,
                    has_strangle=False, has_condor=False,
                    strangle_max_part_pct=np.nan, condor_max_part_pct=np.nan,
                    strangle_dh_base=0.0, strangle_dh_stress=0.0,
                    condor_unh_base=0.0, condor_unh_stress=0.0,
                    condor_dh_base=0.0, condor_dh_stress=0.0,
                ))
                continue

            sel = select_and_fill_weekly_strikes(trades, asset, entry_ts, decision_ts, expiry_ts, s_dec)
            if sel is None:
                all_cycles.append(dict(
                    asset=asset, entry_utc=entry_ts, decision_utc=decision_ts, expiry_utc=expiry_ts,
                    data_status="no_post_decision_fill",
                    s_dec=s_dec, st_delivery=st_delivery,
                    dvol_prev=dvol_prev, rv30_prev=rv30_prev, vrp_filter_on=vrp_filter_on,
                    has_strangle=False, has_condor=False,
                    strangle_max_part_pct=np.nan, condor_max_part_pct=np.nan,
                    strangle_dh_base=0.0, strangle_dh_stress=0.0,
                    condor_unh_base=0.0, condor_unh_stress=0.0,
                    condor_dh_base=0.0, condor_dh_stress=0.0,
                ))
                continue

            sc, sp, wc, wp = sel["short_call"], sel["short_put"], sel["wing_call"], sel["wing_put"]
            qty = LEG_NOTIONAL_USD / s_dec
            tau_dec = float((expiry_ts - decision_ts).total_seconds() / (365.0 * 86400.0))

            strangle_part = max(qty / sc["volume_coins"], qty / sp["volume_coins"]) * 100.0
            pay_sc = max(st_delivery - sc["strike"], 0.0)
            pay_sp = max(sp["strike"] - st_delivery, 0.0)
            deliv_s = _opt_delivery_fee(st_delivery, pay_sc) + _opt_delivery_fee(st_delivery, pay_sp)

            h_px_s, h_fn_s, h_tr_s, _ = _simulate_cycle_hedge(
                sc, sp, None, None, qty, entry_ts, expiry_ts, panel, fund_raw, dvol,
            )

            def strangle_net(half_sp_pts: float, hedge_fee: float) -> float:
                hs = half_sp_pts / 100.0
                # Use strictly post-decision [09:00, 10:00) executed VWAP minus conservative vega half-spread
                p_sc = max(0.0, sc["exec_usd"] - max(0.0, b76_price(s_dec, sc["strike"], tau_dec, sc["iv"], True) - b76_price(s_dec, sc["strike"], tau_dec, max(0.05, sc["iv"] - hs), True)))
                p_sp = max(0.0, sp["exec_usd"] - max(0.0, b76_price(s_dec, sp["strike"], tau_dec, sp["iv"], False) - b76_price(s_dec, sp["strike"], tau_dec, max(0.05, sp["iv"] - hs), False)))
                opt_fee = _opt_entry_fee(s_dec, p_sc) + _opt_entry_fee(s_dec, p_sp)
                opt_pnl = qty * ((p_sc + p_sp) - (pay_sc + pay_sp) - opt_fee - deliv_s)
                return float(opt_pnl + h_px_s + h_fn_s - hedge_fee * h_tr_s)

            s_base = strangle_net(BASE_HALF_SPREAD_VOL_PTS, BASE_HEDGE_FEE_SIDE)
            s_stress = strangle_net(STRESS_HALF_SPREAD_VOL_PTS, STRESS_HEDGE_FEE_SIDE)

            has_condor = wc is not None and wp is not None
            if has_condor:
                condor_part = max(
                    qty / sc["volume_coins"], qty / sp["volume_coins"],
                    qty / wc["volume_coins"], qty / wp["volume_coins"],
                ) * 100.0
                pay_wc = max(st_delivery - wc["strike"], 0.0)
                pay_wp = max(wp["strike"] - st_delivery, 0.0)
                deliv_w = _opt_delivery_fee(st_delivery, pay_wc) + _opt_delivery_fee(st_delivery, pay_wp)
                h_px_c, h_fn_c, h_tr_c, _ = _simulate_cycle_hedge(
                    sc, sp, wc, wp, qty, entry_ts, expiry_ts, panel, fund_raw, dvol,
                )

                def condor_net(half_sp_pts: float, hedge_fee: float, hedged: bool) -> float:
                    hs = half_sp_pts / 100.0
                    p_sc = max(0.0, sc["exec_usd"] - max(0.0, b76_price(s_dec, sc["strike"], tau_dec, sc["iv"], True) - b76_price(s_dec, sc["strike"], tau_dec, max(0.05, sc["iv"] - hs), True)))
                    p_sp = max(0.0, sp["exec_usd"] - max(0.0, b76_price(s_dec, sp["strike"], tau_dec, sp["iv"], False) - b76_price(s_dec, sp["strike"], tau_dec, max(0.05, sp["iv"] - hs), False)))
                    p_wc = wc["exec_usd"] + max(0.0, b76_price(s_dec, wc["strike"], tau_dec, wc["iv"] + hs, True) - b76_price(s_dec, wc["strike"], tau_dec, wc["iv"], True))
                    p_wp = wp["exec_usd"] + max(0.0, b76_price(s_dec, wp["strike"], tau_dec, wp["iv"] + hs, False) - b76_price(s_dec, wp["strike"], tau_dec, wp["iv"], False))
                    opt_fee = (
                        _opt_entry_fee(s_dec, p_sc) + _opt_entry_fee(s_dec, p_sp)
                        + _opt_entry_fee(s_dec, p_wc) + _opt_entry_fee(s_dec, p_wp)
                    )
                    net_credit = (p_sc + p_sp) - (p_wc + p_wp)
                    net_payoff = (pay_sc + pay_sp) - (pay_wc + pay_wp)
                    opt_pnl = qty * (net_credit - net_payoff - opt_fee - deliv_s - deliv_w)
                    if hedged:
                        return float(opt_pnl + h_px_c + h_fn_c - hedge_fee * h_tr_c)
                    return float(opt_pnl)

                cu_base = condor_net(BASE_HALF_SPREAD_VOL_PTS, BASE_HEDGE_FEE_SIDE, False)
                cu_stress = condor_net(STRESS_HALF_SPREAD_VOL_PTS, STRESS_HEDGE_FEE_SIDE, False)
                cd_base = condor_net(BASE_HALF_SPREAD_VOL_PTS, BASE_HEDGE_FEE_SIDE, True)
                cd_stress = condor_net(STRESS_HALF_SPREAD_VOL_PTS, STRESS_HEDGE_FEE_SIDE, True)
            else:
                condor_part = np.nan
                cu_base = cu_stress = cd_base = cd_stress = 0.0

            all_cycles.append(dict(
                asset=asset, entry_utc=entry_ts, decision_utc=decision_ts, expiry_utc=expiry_ts,
                data_status="observed",
                s_dec=s_dec, st_delivery=st_delivery,
                dvol_prev=dvol_prev, rv30_prev=rv30_prev, vrp_filter_on=vrp_filter_on,
                has_strangle=True, has_condor=has_condor,
                sc_strike=sc["strike"], sp_strike=sp["strike"],
                sc_iv=sc["iv"], sp_iv=sp["iv"],
                sc_fill_coins=sc["volume_coins"], sp_fill_coins=sp["volume_coins"],
                wc_strike=wc["strike"] if wc else np.nan, wp_strike=wp["strike"] if wp else np.nan,
                strangle_max_part_pct=strangle_part, condor_max_part_pct=condor_part,
                strangle_dh_base=s_base, strangle_dh_stress=s_stress,
                condor_unh_base=cu_base, condor_unh_stress=cu_stress,
                condor_dh_base=cd_base, condor_dh_stress=cd_stress,
            ))

    cyc_df = pd.DataFrame(all_cycles)
    # Verified history window: exclude first 33 weeks where Deribit public history has zero retention
    obs_start = cyc_df.loc[cyc_df["data_status"] != "history_unavailable", "entry_utc"].min()

    def weekly_token_returns(h_series: pd.Series, exp_list: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
        p_out, w_out = {}, {}
        for exp in exp_list:
            start = exp - pd.Timedelta(days=7)
            sub = h_series.loc[start:exp - pd.Timedelta(hours=1)]
            p_out[exp] = float((1.0 + sub).prod() - 1.0)
            w_out[exp] = float((1.0 + (1.0 - CASH_BUFFER) * (sub - custody_h)).prod() - 1.0)
        return pd.Series(p_out), pd.Series(w_out)

    all_exps = pd.DatetimeIndex(sorted(cyc_df["expiry_utc"].unique()))
    pass_dtb3, wait_dtb3 = weekly_token_returns(token_dtb3_h, all_exps)
    usyc_exps = all_exps[all_exps >= USYC_FIRST_ENTRY + pd.Timedelta(days=7)]
    pass_usyc, wait_usyc = weekly_token_returns(token_usyc_h, usyc_exps)

    pnl_cols = (
        "strangle_dh_base", "strangle_dh_stress",
        "condor_unh_base", "condor_unh_stress",
        "condor_dh_base", "condor_dh_stress",
    )

    sum_rows: list[dict] = []
    for win_name, min_entry, p_ser, w_ser in (
        ("Observed_Main_DTB3", obs_start, pass_dtb3, wait_dtb3),
        ("USYC_Published", USYC_FIRST_ENTRY, pass_usyc, wait_usyc),
        ("USYC_DTB3", USYC_FIRST_ENTRY, pass_dtb3, wait_dtb3),
    ):
        wdf = cyc_df[(cyc_df["entry_utc"] >= min_entry) & (cyc_df["data_status"] != "history_unavailable")].copy()
        btc_df = wdf[wdf["asset"] == "BTC"].sort_values("expiry_utc").reset_index(drop=True)
        eth_df = wdf[wdf["asset"] == "ETH"].sort_values("expiry_utc").reset_index(drop=True)

        # Build 50/50 Combined BTC+ETH ($500K/leg each = $2M combined short notional)
        # with independent per-asset VRP filter application
        def _combine_50_50(filtered: bool) -> pd.DataFrame:
            b = btc_df.copy()
            e = eth_df.copy()
            if filtered:
                for col in pnl_cols:
                    b.loc[~b["vrp_filter_on"], col] = 0.0
                    e.loc[~e["vrp_filter_on"], col] = 0.0
                b["has_strangle"] = b["has_strangle"] & b["vrp_filter_on"]
                b["has_condor"] = b["has_condor"] & b["vrp_filter_on"]
                e["has_strangle"] = e["has_strangle"] & e["vrp_filter_on"]
                e["has_condor"] = e["has_condor"] & e["vrp_filter_on"]
                b.loc[~b["vrp_filter_on"], ["strangle_max_part_pct", "condor_max_part_pct"]] = np.nan
                e.loc[~e["vrp_filter_on"], ["strangle_max_part_pct", "condor_max_part_pct"]] = np.nan
            m = b[["expiry_utc", "has_strangle", "has_condor", "strangle_max_part_pct", "condor_max_part_pct", *pnl_cols]].merge(
                e[["expiry_utc", "has_strangle", "has_condor", "strangle_max_part_pct", "condor_max_part_pct", *pnl_cols]],
                on="expiry_utc", suffixes=("_b", "_e"),
            )
            out = pd.DataFrame({"expiry_utc": m["expiry_utc"]})
            for col in pnl_cols:
                out[col] = 0.5 * m[f"{col}_b"] + 0.5 * m[f"{col}_e"]
            out["has_strangle"] = m["has_strangle_b"] | m["has_strangle_e"]
            out["has_condor"] = m["has_condor_b"] | m["has_condor_e"]
            # Participation halves with 50% leg size
            out["strangle_max_part_pct"] = 0.5 * np.nanmax(
                np.vstack([m["strangle_max_part_pct_b"].fillna(-1.0), m["strangle_max_part_pct_e"].fillna(-1.0)]),
                axis=0,
            )
            out.loc[out["strangle_max_part_pct"] < 0, "strangle_max_part_pct"] = np.nan
            out["condor_max_part_pct"] = 0.5 * np.nanmax(
                np.vstack([m["condor_max_part_pct_b"].fillna(-1.0), m["condor_max_part_pct_e"].fillna(-1.0)]),
                axis=0,
            )
            out.loc[out["condor_max_part_pct"] < 0, "condor_max_part_pct"] = np.nan
            return out.sort_values("expiry_utc").reset_index(drop=True)

        comb_ao = _combine_50_50(filtered=False)
        comb_flt = _combine_50_50(filtered=True)

        for asset_lbl, df_ao, df_flt in [
            ("BTC", btc_df, None),
            ("ETH", eth_df, None),
            ("BTC+ETH_50_50", comb_ao, comb_flt),
        ]:
            for col in pnl_cols:
                tcol = "has_condor" if col.startswith("condor_") else "has_strangle"
                sum_rows.append(_summarize_weekly_series(df_ao, col, tcol, p_ser, w_ser, f"{asset_lbl}_AlwaysOn", win_name))
                if df_flt is None:
                    fsub = df_ao.copy()
                    fsub.loc[~fsub["vrp_filter_on"], col] = 0.0
                    fsub[tcol] = fsub[tcol] & fsub["vrp_filter_on"]
                    sum_rows.append(_summarize_weekly_series(fsub, col, tcol, p_ser, w_ser, f"{asset_lbl}_VRPFilter5", win_name))
                else:
                    sum_rows.append(_summarize_weekly_series(df_flt, col, tcol, p_ser, w_ser, f"{asset_lbl}_VRPFilter5", win_name))

    summary = pd.DataFrame(sum_rows)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "cycles": cyc_df,
        "summary": summary,
        "sources": pd.DataFrame(sources).drop_duplicates(subset=["url"]),
    }
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    res = run()
    s = res["summary"]
    print(s[s["pnl_tier"].str.endswith("stress")][
        ["window", "strategy", "pnl_tier", "n_weeks", "traded_weeks", "passive_cagr_pct",
         "oes_cagr_pct", "v_investment_pp", "nw_t4", "nw_p1", "cbb4_ci_lo_pp",
         "median_participation_pct", "advance_hurdles_met"]
    ].to_string(index=False))
