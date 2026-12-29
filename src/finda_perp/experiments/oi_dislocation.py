"""Track B2: Replay frozen OI Contraction & Basis Dislocation market-neutral events.

Strictly implements the frozen specification in `oi_dislocation_protocol.py`
(committed at `06ec085` before inspecting OI events or dislocation returns).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import os
from pathlib import Path
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import zipfile

import numpy as np
import pandas as pd

from finda_perp.experiments.oi_dislocation_protocol import (
    ASSETS,
    BASE_FEE_SIDE,
    BASIS_HIGH_QUANTILE,
    BASIS_MEDIAN_HOURS,
    COOLDOWN_HOURS,
    IMPACT_Y,
    MAX_MEDIAN_PARTICIPATION,
    OI_LOW_QUANTILE,
    PLACEBO_SHIFT_DAYS,
    PRIMARY_HORIZON_H,
    QUANTILE_WINDOW_HOURS,
    ROBUSTNESS_HORIZON_H,
    SAMPLE_END,
    SAMPLE_START,
    STRESS_FEE_SIDE,
    TICKET_LADDER_USD,
    WARMUP_START,
)
from finda_perp.experiments.perp_dated_rv import load_perp_1h, load_quarterly_contract
from finda_perp.experiments.perp_dated_rv_protocol import ALL_MATURITIES, expiry_utc

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/raw/oi_dislocation"
OUT = ROOT / "results/runs/oi_dislocation"
METRICS_BASE = "https://data.binance.vision/data/futures/um/daily/metrics"


def _download_metric_day(asset: str, day_str: str) -> tuple[str, bytes | None, str]:
    rel = f"{asset}/{asset}-metrics-{day_str}.zip"
    url = f"{METRICS_BASE}/{rel}"
    dest = CACHE / rel
    if dest.exists():
        return day_str, dest.read_bytes(), url
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=20) as r:
            raw = r.read()
    except HTTPError as exc:
        if exc.code == 404:
            return day_str, None, url
        raise
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".tmp_", suffix=".zip")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
        os.replace(tmp, dest)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return day_str, raw, url


def load_hourly_oi(asset: str, start: pd.Timestamp, end: pd.Timestamp, sources: list[dict]) -> pd.Series:
    """Download Binance Vision 5m OI metrics and take strictly causal last observation inside each UTC hour."""
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range(start.floor("D"), end.floor("D"), freq="D", tz="UTC")]
    with ThreadPoolExecutor(max_workers=16) as pool:
        results = list(pool.map(lambda d: _download_metric_day(asset, d), days))
    parts = []
    missing_days = 0
    for day_str, raw, url in results:
        if raw is None:
            missing_days += 1
            continue
        sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            with zf.open(zf.namelist()[0]) as f:
                df = pd.read_csv(f, usecols=["create_time", "sum_open_interest"])
        df["ts"] = pd.to_datetime(df["create_time"], utc=True)
        df["oi"] = pd.to_numeric(df["sum_open_interest"], errors="coerce")
        df = df.dropna(subset=["ts", "oi"]).sort_values("ts")
        # Assign each 5m tick inside [H:00, H:59:59] to hour H (observed by hour H close).
        df["hour"] = df["ts"].dt.floor("h")
        parts.append(df.groupby("hour")["oi"].last())
    if not parts:
        raise ValueError(f"No OI metrics found for {asset}")
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return s


def load_spot_1h(asset: str) -> pd.DataFrame:
    matches = sorted((ROOT / "data/raw/crypto_arb").glob(f"{asset}_hourly_panel_*.csv"))
    if not matches:
        raise FileNotFoundError(f"Missing hourly panel for {asset}")
    df = pd.read_csv(matches[-1], usecols=["time", "S_open", "S_high", "S_low", "S_close", "S_qvol"])
    df.index = pd.to_datetime(df["time"], utc=True)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    out = pd.DataFrame({
        "open": pd.to_numeric(df["S_open"], errors="coerce"),
        "high": pd.to_numeric(df["S_high"], errors="coerce"),
        "low": pd.to_numeric(df["S_low"], errors="coerce"),
        "close": pd.to_numeric(df["S_close"], errors="coerce"),
        "quote_volume": pd.to_numeric(df["S_qvol"], errors="coerce"),
    }, index=df.index)
    out["vwap"] = (out["open"] + out["high"] + out["low"] + out["close"]) / 4.0
    out["volume"] = np.where(out["vwap"] > 0, out["quote_volume"] / out["vwap"], 0.0)
    return out[["open", "high", "low", "close", "volume", "quote_volume", "vwap"]]


def load_quarterly_contracts_map(
    asset: str, idx: pd.DatetimeIndex, sources: list[dict]
) -> dict[str, tuple[pd.Timestamp, pd.DataFrame]]:
    """Load raw individual quarterly contracts covering `idx` without cross-expiry stitching."""
    codes = list(ALL_MATURITIES) + ["261225"]
    contracts: dict[str, tuple[pd.Timestamp, pd.DataFrame]] = {}
    for code in codes:
        exp = expiry_utc(code)
        if exp < idx[0] or exp - pd.Timedelta(days=150) > idx[-1]:
            continue
        qdf = load_quarterly_contract(asset, code, sources)
        if not qdf.empty:
            contracts[code] = (exp, qdf)
    return dict(sorted(contracts.items(), key=lambda kv: kv[1][0]))


def compute_single_contract_basis_residual(
    perp_close: pd.Series,
    contracts: dict[str, tuple[pd.Timestamp, pd.DataFrame]],
    idx: pd.DatetimeIndex,
) -> tuple[pd.Series, pd.Series]:
    """Compute basis residual using ONLY the single active front contract (> 7d to expiry) over its own 24h history."""
    active_code = pd.Series(index=idx, dtype="object")
    res_pd = pd.Series(np.nan, index=idx, dtype=float)
    for code, (exp, qdf) in contracts.items():
        mask = active_code.isna() & (idx <= exp - pd.Timedelta(days=7))
        # Compute basis and its 24h median strictly within THIS single contract
        common = qdf.index.intersection(perp_close.index)
        if len(common) < BASIS_MEDIAN_HOURS + 1:
            continue
        b_c = (perp_close.loc[common] - qdf.loc[common, "close"]) / qdf.loc[common, "close"]
        b_c = b_c.reindex(pd.date_range(common.min(), common.max(), freq="h", tz="UTC"))
        res_c = b_c - b_c.shift(1).rolling(BASIS_MEDIAN_HOURS, min_periods=12).median()
        target = idx[mask].intersection(res_c.dropna().index)
        if len(target):
            active_code.loc[target] = code
            res_pd.loc[target] = res_c.loc[target]
    return active_code, res_pd


def _evaluate_event_pair(
    leg_long_df: pd.DataFrame,
    leg_short_df: pd.DataFrame,
    perp_sign: int,
    fund: pd.DataFrame,
    entry_ts: pd.Timestamp,
    horizon_h: int,
    ticket_usd: float,
    vol_1h: float,
    *,
    require_same_contract: bool = False,
    decision_price: float | None = None,
) -> dict | None:
    """Evaluate a strictly lagged 1-bar entry & exit pair with causal pre-entry quantity sizing."""
    exit_ts = entry_ts + pd.Timedelta(hours=horizon_h)
    if entry_ts not in leg_long_df.index or exit_ts not in leg_long_df.index:
        return None
    if entry_ts not in leg_short_df.index or exit_ts not in leg_short_df.index:
        return None
    if require_same_contract:
        for df in (leg_long_df, leg_short_df):
            if "contract" in df.columns and df.at[entry_ts, "contract"] != df.at[exit_ts, "contract"]:
                return None

    l_in, l_out = leg_long_df.loc[entry_ts], leg_long_df.loc[exit_ts]
    s_in, s_out = leg_short_df.loc[entry_ts], leg_short_df.loc[exit_ts]
    vals = [l_in.vwap, l_out.vwap, s_in.vwap, s_out.vwap,
            l_in.quote_volume, l_out.quote_volume, s_in.quote_volume, s_out.quote_volume]
    if not np.isfinite(vals).all() or min(vals) <= 0:
        return None

    # Strictly causal pre-entry quantity sizing (`decision_ts < fill_ts`):
    # size fixed quantity from decision-time prior bar close (entry_ts - 1h), NEVER completed execution bar VWAP.
    dec_ts = entry_ts - pd.Timedelta(hours=1)
    if decision_price is not None:
        dec_px = float(decision_price)
    elif "close" in leg_long_df.columns:
        if dec_ts not in leg_long_df.index:
            return None
        dec_px = float(leg_long_df.at[dec_ts, "close"])
    else:
        dec_px = float(l_in.vwap)
    if not np.isfinite(dec_px) or dec_px <= 0.0:
        return None

    qty = ticket_usd / dec_px
    price_pnl = qty * ((float(l_out.vwap) - float(l_in.vwap)) - (float(s_out.vwap) - float(s_in.vwap)))
    # Raw funding strictly between entry bar close (entry_ts + 1h) and exit bar open (exit_ts)
    f_win = fund.loc[(fund["ts"] >= entry_ts + pd.Timedelta(hours=1)) & (fund["ts"] < exit_ts)]
    # perp_sign = +1 if Long Perp (pays positive rate), -1 if Short Perp (receives positive rate)
    fund_pnl = -perp_sign * qty * float((f_win["fundingRate"] * f_win["funding_mark_price"]).sum())

    in_l_usd = qty * float(l_in.vwap)
    out_l_usd = qty * float(l_out.vwap)
    in_s_usd = qty * float(s_in.vwap)
    out_s_usd = qty * float(s_out.vwap)
    traded = in_l_usd + out_l_usd + in_s_usd + out_s_usd
    imp = 0.5 * IMPACT_Y * vol_1h * (
        in_l_usd * np.sqrt(in_l_usd / float(l_in.quote_volume))
        + out_l_usd * np.sqrt(out_l_usd / float(l_out.quote_volume))
        + in_s_usd * np.sqrt(in_s_usd / float(s_in.quote_volume))
        + out_s_usd * np.sqrt(out_s_usd / float(s_out.quote_volume))
    )
    max_part = float(
        max(
            in_l_usd / float(l_in.quote_volume),
            out_l_usd / float(l_out.quote_volume),
            in_s_usd / float(s_in.quote_volume),
            out_s_usd / float(s_out.quote_volume),
        )
    )
    return dict(
        price_pnl_usd=price_pnl,
        funding_pnl_usd=fund_pnl,
        impact_usd=imp,
        net_base_usd=price_pnl + fund_pnl - BASE_FEE_SIDE * traded - imp,
        net_stress_usd=price_pnl + fund_pnl - STRESS_FEE_SIDE * traded - imp,
        max_part=max_part,
        n_fund=len(f_win),
    )


def run_oi_dislocation(directory: Path = OUT) -> dict[str, pd.DataFrame]:
    sources: list[dict] = []
    proto_path = Path(__file__).with_name("oi_dislocation_protocol.py")
    sources.append(dict(
        url=str(proto_path.relative_to(ROOT)),
        sha256=hashlib.sha256(proto_path.read_bytes()).hexdigest(),
        bytes=proto_path.stat().st_size,
    ))

    full_idx = pd.date_range(WARMUP_START, SAMPLE_END + pd.Timedelta(days=10), freq="h", tz="UTC")
    event_rows = []
    for asset in ASSETS:
        oi = load_hourly_oi(asset, WARMUP_START, SAMPLE_END, sources).reindex(full_idx)
        perp = load_perp_1h(asset).reindex(full_idx)
        spot = load_spot_1h(asset).reindex(full_idx)
        q_contracts = load_quarterly_contracts_map(asset, full_idx, sources)
        fund = pd.read_csv(ROOT / f"data/raw/crypto_arb/{asset}_funding_raw.csv")
        fund["ts"] = pd.to_datetime(fund["fundingTime_ms"], unit="ms", utc=True)
        fund = fund.sort_values("ts").reset_index(drop=True)

        d_oi = np.log(oi / oi.shift(1))
        vol_1h = perp["close"].pct_change().rolling(24).std()
        oi_q01 = d_oi.shift(1).rolling(QUANTILE_WINDOW_HOURS, min_periods=24 * 60).quantile(OI_LOW_QUANTILE)

        # Arm 1: Perp vs Single Active Front-Quarter Delivery (no cross-roll median contamination!)
        active_code, res_pd = compute_single_contract_basis_residual(perp["close"], q_contracts, full_idx)
        pd_q99 = res_pd.abs().shift(1).rolling(QUANTILE_WINDOW_HOURS, min_periods=24 * 60).quantile(BASIS_HIGH_QUANTILE)
        trig_arm1 = (d_oi < oi_q01) & (res_pd.abs() > pd_q99)

        # Arm 2: Spot vs Perp Upper-Tail Squeeze ONLY (Long Spot + Short Perp, zero spot borrow)
        b_sp = (perp["close"] - spot["close"]) / spot["close"]
        res_sp = b_sp - b_sp.shift(1).rolling(BASIS_MEDIAN_HOURS, min_periods=12).median()
        sp_q99 = res_sp.shift(1).rolling(QUANTILE_WINDOW_HOURS, min_periods=24 * 60).quantile(BASIS_HIGH_QUANTILE)
        trig_arm2 = (d_oi < oi_q01) & (res_sp > sp_q99)

        sample_hours = full_idx[(full_idx >= SAMPLE_START) & (full_idx <= SAMPLE_END)]

        for arm_name, trig_s, res_s in (
            ("arm1_perp_dated", trig_arm1, res_pd),
            ("arm2_spot_perp_upper", trig_arm2, res_sp),
        ):
            selected_ts = []
            next_allowed = SAMPLE_START
            for t in sample_hours:
                if t >= next_allowed and bool(trig_s.at[t]):
                    selected_ts.append(t)
                    next_allowed = t + pd.Timedelta(hours=COOLDOWN_HOURS)

            for horizon in (PRIMARY_HORIZON_H, ROBUSTNESS_HORIZON_H):
                for ticket in TICKET_LADDER_USD:
                    # Pass 1: evaluate valid executed events first to collect exact active [entry, exit+1h) intervals
                    group_records = []
                    for sig_t in selected_ts:
                        entry_t = sig_t + pd.Timedelta(hours=1)
                        v1 = float(vol_1h.at[sig_t]) if np.isfinite(vol_1h.at[sig_t]) else 0.005
                        if arm_name == "arm1_perp_dated":
                            code = active_code.at[sig_t]
                            if pd.isna(code) or code not in q_contracts:
                                continue
                            dated_c = q_contracts[code][1]
                            if float(res_s.at[sig_t]) < 0:
                                leg_l, leg_s, p_sign, d_lbl = perp, dated_c, 1, "long_perp_short_dated"
                            else:
                                leg_l, leg_s, p_sign, d_lbl = dated_c, perp, -1, "short_perp_long_dated"
                        else:
                            leg_l, leg_s, p_sign, d_lbl = spot, perp, -1, "long_spot_short_perp"
                        ev = _evaluate_event_pair(
                            leg_l, leg_s, p_sign, fund, entry_t, horizon, ticket, v1,
                            require_same_contract=False,
                        )
                        if ev is None:
                            continue
                        group_records.append((sig_t, entry_t, entry_t + pd.Timedelta(hours=horizon + 1), leg_l, leg_s, p_sign, d_lbl, v1, ev))

                    # Pass 2: evaluate +7d placebo ONLY when [pl_entry, pl_exit+1h) does NOT intersect any executed event interval
                    active_intervals = [(r[1], r[2]) for r in group_records]
                    for sig_t, entry_t, _, leg_l, leg_s, p_sign, d_lbl, v1, ev in group_records:
                        placebo_sig = sig_t + pd.Timedelta(days=PLACEBO_SHIFT_DAYS)
                        placebo_entry = placebo_sig + pd.Timedelta(hours=1)
                        placebo_end = placebo_entry + pd.Timedelta(hours=horizon + 1)
                        overlaps = any(placebo_entry < ev_end and ev_start < placebo_end for ev_start, ev_end in active_intervals)
                        pl = None
                        if not overlaps and placebo_sig <= SAMPLE_END:
                            v1_p = float(vol_1h.get(placebo_sig, v1))
                            pl = _evaluate_event_pair(
                                leg_l, leg_s, p_sign, fund, placebo_entry, horizon, ticket,
                                v1_p if np.isfinite(v1_p) else v1, require_same_contract=False,
                            )
                        event_rows.append(dict(
                            arm=arm_name, asset=asset, horizon_h=horizon, ticket_usd=ticket,
                            signal_utc=sig_t, entry_utc=entry_t, direction=d_lbl,
                            d_oi_pct=float(d_oi.at[sig_t] * 100.0),
                            basis_res_bp=float(res_s.at[sig_t] * 1e4),
                            **ev,
                            placebo_stress_usd=pl["net_stress_usd"] if pl is not None else np.nan,
                            placebo_base_usd=pl["net_base_usd"] if pl is not None else np.nan,
                        ))

    ev_df = pd.DataFrame(event_rows)
    sum_rows = []
    if not ev_df.empty:
        for (arm, asset, horizon, ticket), grp in ev_df.groupby(["arm", "asset", "horizon_h", "ticket_usd"]):
            net_b = float(grp["net_base_usd"].sum())
            net_s = float(grp["net_stress_usd"].sum())
            ex_best_s = net_s - max(0.0, float(grp["net_stress_usd"].max()))
            matched = grp.dropna(subset=["placebo_stress_usd"])
            paired_delta_s = float((matched["net_stress_usd"] - matched["placebo_stress_usd"]).sum()) if len(matched) else np.nan
            med_part = float(grp["max_part"].median())
            adv = bool(
                net_s > 0 and ex_best_s > 0
                and np.isfinite(paired_delta_s) and paired_delta_s > 0
                and med_part < MAX_MEDIAN_PARTICIPATION
            )
            sum_rows.append(dict(
                arm=arm, asset=asset, horizon_h=horizon, ticket_usd=ticket,
                n_events=len(grp), winners_base=int(grp["net_base_usd"].gt(0).sum()),
                winners_stress=int(grp["net_stress_usd"].gt(0).sum()),
                gross_price_usd=float(grp["price_pnl_usd"].sum()),
                funding_usd=float(grp["funding_pnl_usd"].sum()),
                impact_usd=float(grp["impact_usd"].sum()),
                net_base_usd=net_b, net_stress_usd=net_s,
                stress_ex_best_usd=ex_best_s,
                matched_pairs=len(matched),
                paired_delta_stress_usd=paired_delta_s,
                median_part_pct=med_part * 100.0,
                max_part_pct=float(grp["max_part"].max() * 100.0),
                advance_hurdles_met=adv,
            ))
    summary = pd.DataFrame(sum_rows)
    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "events": ev_df,
        "summary": summary,
        "sources": pd.DataFrame(sources).drop_duplicates(subset=["url"]),
    }
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    res = run_oi_dislocation()
    print(res["summary"].to_string(index=False) if not res["summary"].empty else "(no events)")
