"""Track B1: Replay frozen Perpetual-Dated Futures RV & Calendar Rollover Spread.

Strictly implements the frozen specification in `perp_dated_rv_protocol.py`
(committed at `06ec085` before inspecting quarterly delivery prices or returns).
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

from finda_perp.experiments.perp_dated_rv_protocol import (
    ALL_MATURITIES,
    AR1_MIN_DAYS,
    ASSETS,
    BASE_FEE_SIDE,
    CAL_ENTER_DTE_DAYS,
    CAL_EXIT_DTE_DAYS,
    CAL_LOOKBACK_DAYS,
    CAL_TWAP_HOURS,
    CASH_BUFFER,
    CUSTODY_BP,
    EXIT_BEFORE_DELIVERY_HOURS,
    HAIRCUT,
    IMPACT_Y,
    MAIN_MATURITIES,
    MAX_DTE_DAYS,
    MAX_MEDIAN_PARTICIPATION,
    MIN_DTE_DAYS,
    NAV_USD,
    PRIMARY_TICKET_USD,
    RV_TWAP_HOURS,
    SAFETY_BUFFER_BPS,
    STRESS_FEE_SIDE,
    STRESS_MATURITIES,
    TICKET_LADDER_USD,
    expiry_utc,
)
from finda_perp.strategies.ar1_switching import (
    expected_cumulative_funding,
    fit_expanding_ar1_monthly,
)

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data/raw/perp_dated_rv"
OUT = ROOT / "results/runs/perp_dated_rv"
VISION_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"


def _download_zip(rel_url: str, dest: Path) -> tuple[bytes | None, str]:
    url = f"{VISION_BASE}/{rel_url}"
    if dest.exists():
        return dest.read_bytes(), url
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(req, timeout=20) as r:
            raw = r.read()
    except HTTPError as exc:
        if exc.code == 404:
            return None, url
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
    return raw, url


def _parse_1h_kline_zip(raw: bytes) -> pd.DataFrame:
    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        name = zf.namelist()[0]
        with zf.open(name) as f:
            first_line = f.readline().decode("utf-8", errors="ignore")
        has_header = "open_time" in first_line
        with zf.open(name) as f:
            df = pd.read_csv(f, header=0 if has_header else None)
    cols = ["open_time", "open", "high", "low", "close", "volume", "close_time", "quote_volume"]
    df = df.iloc[:, :8].copy()
    df.columns = cols
    for c in cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open_time", "close", "volume", "quote_volume"])
    df.index = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df["vwap"] = np.where(df["volume"] > 0, df["quote_volume"] / df["volume"], df["close"])
    return df[["open", "high", "low", "close", "volume", "quote_volume", "vwap"]]


def load_quarterly_contract(asset: str, code: str, sources: list[dict]) -> pd.DataFrame:
    """Load all monthly 1h klines for `asset_code` covering 150 days prior to expiry."""
    exp = expiry_utc(code)
    start_m = (exp - pd.Timedelta(days=150)).tz_localize(None).to_period("M")
    end_m = exp.tz_localize(None).to_period("M")
    months = [str(p) for p in pd.period_range(start_m, end_m, freq="M")]
    sym = f"{asset}_{code}"
    tasks = [(f"{sym}/1h/{sym}-1h-{m}.zip", CACHE / sym / f"{sym}-1h-{m}.zip") for m in months]
    frames = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda args: _download_zip(*args), tasks))
    for (rel, _), (raw, url) in zip(tasks, results):
        if raw is None:
            continue
        sources.append(dict(url=url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        frames.append(_parse_1h_kline_zip(raw))
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="last")]


def load_perp_1h(asset: str) -> pd.DataFrame:
    """Load local cached perpetual 1h panel from the existing crypto_arb archive."""
    matches = sorted((ROOT / "data/raw/crypto_arb").glob(f"{asset}_hourly_panel_*.csv"))
    if not matches:
        raise FileNotFoundError(f"Missing hourly panel for {asset}")
    df = pd.read_csv(matches[-1], usecols=["time", "F_open", "F_high", "F_low", "F_close", "F_qvol"])
    df.index = pd.to_datetime(df["time"], utc=True)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    out = pd.DataFrame({
        "open": pd.to_numeric(df["F_open"], errors="coerce"),
        "high": pd.to_numeric(df["F_high"], errors="coerce"),
        "low": pd.to_numeric(df["F_low"], errors="coerce"),
        "close": pd.to_numeric(df["F_close"], errors="coerce"),
        "quote_volume": pd.to_numeric(df["F_qvol"], errors="coerce"),
    }, index=df.index)
    out["vwap"] = (out["open"] + out["high"] + out["low"] + out["close"]) / 4.0
    out["volume"] = np.where(out["vwap"] > 0, out["quote_volume"] / out["vwap"], 0.0)
    return out[["open", "high", "low", "close", "volume", "quote_volume", "vwap"]]


def _twap_fill(
    df: pd.DataFrame, start_ts: pd.Timestamp, hours: int, qty: float, vol_1h: float
) -> tuple[float, float, float] | None:
    """Compute equal-slice hourly TWAP price, impact USD, and window participation for fixed causal qty."""
    grid = pd.date_range(start_ts, periods=hours, freq="h", tz="UTC")
    if not grid.isin(df.index).all():
        return None
    sub = df.loc[grid]
    if (sub["volume"] <= 0).any() or not np.isfinite(sub[["vwap", "quote_volume"]]).all().all():
        return None
    slice_qty = qty / hours
    slice_usd = slice_qty * sub["vwap"].to_numpy(dtype=float)
    qvol_arr = np.maximum(sub["quote_volume"].to_numpy(dtype=float), 1.0)
    impacts_usd = slice_usd * (0.5 * IMPACT_Y * vol_1h * np.sqrt(slice_usd / qvol_arr))
    fill_px = float(sub["vwap"].mean())
    total_impact_usd = float(impacts_usd.sum())
    window_part = float(slice_usd.sum() / max(float(sub["quote_volume"].sum()), 1.0))
    return fill_px, total_impact_usd, window_part


def _estimate_impact_fraction(qvol_24h: float, vol_1h: float, ticket_usd: float, hours: int) -> float:
    slice_usd = ticket_usd / hours
    slice_qvol = max(qvol_24h / 24.0, 1.0)
    return float(0.5 * IMPACT_Y * vol_1h * np.sqrt(slice_usd / slice_qvol))


def run_rv_and_calendar(directory: Path = OUT) -> dict[str, pd.DataFrame]:
    sources: list[dict] = []
    proto_path = Path(__file__).with_name("perp_dated_rv_protocol.py")
    sources.append(dict(
        url=str(proto_path.relative_to(ROOT)),
        sha256=hashlib.sha256(proto_path.read_bytes()).hexdigest(),
        bytes=proto_path.stat().st_size,
    ))

    # Load perp 1h, raw 8h funding, and hourly Treasury yield
    perp_map: dict[str, pd.DataFrame] = {}
    fund_map: dict[str, pd.DataFrame] = {}
    for asset in ASSETS:
        perp_map[asset] = load_perp_1h(asset)
        f_raw = pd.read_csv(ROOT / f"data/raw/crypto_arb/{asset}_funding_raw.csv")
        f_raw["ts"] = pd.to_datetime(f_raw["fundingTime_ms"], unit="ms", utc=True)
        fund_map[asset] = f_raw.sort_values("ts").reset_index(drop=True)

    # Load all quarterly contracts
    q_map: dict[tuple[str, str], pd.DataFrame] = {}
    for asset in ASSETS:
        for code in ALL_MATURITIES:
            q_map[(asset, code)] = load_quarterly_contract(asset, code, sources)

    # --- B1a: Perpetual-Dated Futures Relative Value ---
    rv_trades = []
    for asset in ASSETS:
        perp = perp_map[asset]
        perp_vol = perp["close"].pct_change().rolling(24).std()
        fund = fund_map[asset]
        # Pre-fit expanding monthly AR(1) over all daily 15:00 UTC decisions
        all_days = pd.date_range("2021-04-01 15:00:00", "2026-10-31 15:00:00", freq="D", tz="UTC")
        ar1_fits = fit_expanding_ar1_monthly(
            fund["ts"], fund["fundingRate"], all_days, min_days=AR1_MIN_DAYS, min_pairs=500,
        )
        # Strictly causal latest observed settlement <= decision_utc (= entry_start - 1ms)
        f_asof = pd.merge_asof(
            pd.DataFrame({"dec_ts": all_days - pd.Timedelta(milliseconds=1)}, index=all_days).sort_values("dec_ts"),
            fund[["ts", "fundingRate"]].sort_values("ts"),
            left_on="dec_ts", right_on="ts", direction="backward", allow_exact_matches=True,
        )
        f_asof.index = all_days

        for code in ALL_MATURITIES:
            qdf = q_map[(asset, code)]
            if qdf.empty:
                continue
            exp = expiry_utc(code)
            window_label = "Stress" if code in STRESS_MATURITIES else "Main"
            exit_end = exp - pd.Timedelta(hours=EXIT_BEFORE_DELIVERY_HOURS)
            exit_start = exit_end - pd.Timedelta(hours=RV_TWAP_HOURS)
            cand_days = all_days[
                (all_days >= exp - pd.Timedelta(days=MAX_DTE_DAYS))
                & (all_days <= exp - pd.Timedelta(days=MIN_DTE_DAYS))
            ]
            for ticket in TICKET_LADDER_USD:
                triggered = None
                for entry_start in cand_days:
                    decision_utc = entry_start - pd.Timedelta(milliseconds=1)
                    prior_h = entry_start - pd.Timedelta(hours=1)
                    if prior_h not in qdf.index or prior_h not in perp.index:
                        continue
                    mu = float(ar1_fits.at[entry_start, "mu"])
                    phi = float(ar1_fits.at[entry_start, "phi"])
                    f_now = float(f_asof.at[entry_start, "fundingRate"])
                    last_f_ts = f_asof.at[entry_start, "ts"]
                    if not np.isfinite([mu, phi, f_now]).all() or pd.isna(last_f_ts):
                        continue
                    trail_24 = pd.date_range(prior_h - pd.Timedelta(hours=23), prior_h, freq="h", tz="UTC")
                    if not trail_24.isin(qdf.index).all() or not trail_24.isin(perp.index).all():
                        continue
                    qvol_q24 = float(qdf.loc[trail_24, "quote_volume"].sum())
                    qvol_p24 = float(perp.loc[trail_24, "quote_volume"].sum())
                    v1 = float(perp_vol.get(prior_h, np.nan))
                    if not np.isfinite(v1) or v1 <= 0 or qvol_q24 <= 0 or qvol_p24 <= 0:
                        continue
                    f_px = float(qdf.at[prior_h, "close"])
                    p_px = float(perp.at[prior_h, "close"])
                    basis = (f_px - p_px) / p_px
                    # Exact AR(1) forecast steps strictly in [fill_done, exit_start) from last_f_ts
                    fill_done = entry_start + pd.Timedelta(hours=RV_TWAP_HOURS)
                    sched = pd.date_range(fill_done.ceil("8h"), exit_start, freq="8h", inclusive="left")
                    steps = [int(round((s - last_f_ts).total_seconds() / 28800.0)) for s in sched]
                    steps = [k for k in steps if k >= 1]
                    if not steps:
                        continue
                    exp_fund = float(sum(mu + (f_now - mu) * (phi**k) for k in steps))
                    est_imp_rt = 2.0 * (
                        _estimate_impact_fraction(qvol_q24, v1, ticket, RV_TWAP_HOURS)
                        + _estimate_impact_fraction(qvol_p24, v1, ticket, RV_TWAP_HOURS)
                    )
                    hurdle = 4.0 * BASE_FEE_SIDE + est_imp_rt + SAFETY_BUFFER_BPS / 1e4
                    edge_long_dated = exp_fund - basis
                    edge_short_dated = basis - exp_fund
                    if edge_long_dated > hurdle:
                        direction = 1
                        exp_edge = edge_long_dated
                    elif edge_short_dated > hurdle:
                        direction = -1
                        exp_edge = edge_short_dated
                    else:
                        continue

                    # FIRST CAUSAL TRIGGER: lock entry date here; NEVER search later dates on missing future data!
                    qty = ticket / p_px  # Strictly causal quantity fixed at decision price
                    in_q = _twap_fill(qdf, entry_start, RV_TWAP_HOURS, qty, v1)
                    in_p = _twap_fill(perp, entry_start, RV_TWAP_HOURS, qty, v1)
                    v1_exit = float(perp_vol.get(exit_start - pd.Timedelta(hours=1), v1))
                    if not np.isfinite(v1_exit) or v1_exit <= 0:
                        v1_exit = v1
                    out_q = _twap_fill(qdf, exit_start, RV_TWAP_HOURS, qty, v1_exit)
                    out_p = _twap_fill(perp, exit_start, RV_TWAP_HOURS, qty, v1_exit)
                    if any(x is None for x in (in_q, in_p, out_q, out_p)):
                        break
                    q_in_px, q_in_imp, q_in_part = in_q
                    p_in_px, p_in_imp, p_in_part = in_p
                    q_out_px, q_out_imp, q_out_part = out_q
                    p_out_px, p_out_imp, p_out_part = out_p

                    price_pnl = direction * qty * ((q_out_px - q_in_px) - (p_out_px - p_in_px))
                    # Exact accumulated TWAP position fraction at every raw settlement in [entry_start, exit_end)
                    f_win = fund.loc[(fund["ts"] >= entry_start) & (fund["ts"] < exit_end)]
                    fund_pnl = 0.0
                    missing_mark = False
                    n_full = 0
                    for row_f in f_win.itertuples():
                        fts = row_f.ts
                        frate = float(row_f.fundingRate)
                        fmark = float(row_f.funding_mark_price) if np.isfinite(row_f.funding_mark_price) and row_f.funding_mark_price > 0 else np.nan
                        if not np.isfinite(fmark):
                            fh = fts.floor("h")
                            if fh in perp.index and np.isfinite(perp.at[fh, "open"]) and perp.at[fh, "open"] > 0:
                                fmark = float(perp.at[fh, "open"])
                            else:
                                missing_mark = True
                                break
                        if fts < fill_done:
                            frac = float(np.clip(np.floor((fts - entry_start).total_seconds() / 3600.0), 0, RV_TWAP_HOURS) / RV_TWAP_HOURS)
                        elif fts < exit_start:
                            frac = 1.0
                            n_full += 1
                        else:
                            exited_h = float(np.clip(np.floor((fts - exit_start).total_seconds() / 3600.0), 0, RV_TWAP_HOURS))
                            frac = 1.0 - exited_h / RV_TWAP_HOURS
                        fund_pnl += direction * (qty * frac) * frate * fmark
                    if missing_mark:
                        break

                    traded_notional = qty * (q_in_px + p_in_px + q_out_px + p_out_px)
                    base_fee = BASE_FEE_SIDE * traded_notional
                    stress_fee = STRESS_FEE_SIDE * traded_notional
                    impact_usd = q_in_imp + p_in_imp + q_out_imp + p_out_imp
                    net_base = price_pnl + fund_pnl - base_fee - impact_usd
                    net_stress = price_pnl + fund_pnl - stress_fee - impact_usd
                    hold_days = float((exit_end - entry_start).total_seconds() / 86400.0)
                    triggered = dict(
                        window=window_label, asset=asset, contract=code,
                        ticket_usd=ticket, decision_utc=decision_utc, entry_start_utc=entry_start,
                        exit_utc=exit_end,
                        hold_days=hold_days, direction="long_dated_short_perp" if direction == 1 else "short_dated_long_perp",
                        decision_basis_bp=basis * 1e4,
                        expected_funding_bp=exp_fund * 1e4,
                        expected_edge_bp=exp_edge * 1e4,
                        hurdle_bp=hurdle * 1e4,
                        price_pnl_usd=price_pnl,
                        funding_pnl_usd=fund_pnl,
                        base_fee_usd=base_fee,
                        stress_fee_usd=stress_fee,
                        impact_usd=impact_usd,
                        net_base_usd=net_base,
                        net_stress_usd=net_stress,
                        net_base_bp=net_base / ticket * 1e4,
                        net_stress_bp=net_stress / ticket * 1e4,
                        max_delivery_part=max(q_in_part, q_out_part),
                        n_settlements_full=n_full,
                    )
                    break
                if triggered is not None:
                    rv_trades.append(triggered)

    rv_df = pd.DataFrame(rv_trades)

    # --- B1b: Calendar Rollover Spread (Current vs Next Quarter, T-7d to T-1d) ---
    cal_trades = []
    for asset in ASSETS:
        perp_vol = perp_map[asset]["close"].pct_change().rolling(24).std()
        for idx_c in range(len(ALL_MATURITIES) - 1):
            c1, c2 = ALL_MATURITIES[idx_c], ALL_MATURITIES[idx_c + 1]
            df1, df2 = q_map[(asset, c1)], q_map[(asset, c2)]
            if df1.empty or df2.empty:
                continue
            exp1, exp2 = expiry_utc(c1), expiry_utc(c2)
            tau_yr = float((exp2 - exp1).total_seconds() / (365.0 * 86400.0))
            win_lbl = "Stress" if c1 in STRESS_MATURITIES else "Main"
            enter_t = (exp1 - pd.Timedelta(days=CAL_ENTER_DTE_DAYS)).replace(hour=15, minute=0)
            decision_utc = enter_t - pd.Timedelta(milliseconds=1)
            exit_t = (exp1 - pd.Timedelta(days=CAL_EXIT_DTE_DAYS)).replace(hour=15, minute=0)
            prior_h = enter_t - pd.Timedelta(hours=1)
            # Require full 720 strictly prior hours (30d) + signal bar prior_h
            hist_grid = pd.date_range(prior_h - pd.Timedelta(days=CAL_LOOKBACK_DAYS), prior_h, freq="h", tz="UTC")
            if not hist_grid.isin(df1.index).all() or not hist_grid.isin(df2.index).all():
                continue
            y_fwd = np.log(df2.loc[hist_grid, "close"] / df1.loc[hist_grid, "close"]) / tau_yr
            dev_now = float(y_fwd.iloc[-1] - y_fwd.iloc[:-1].median())
            spread_dev = dev_now * tau_yr
            v1 = float(perp_vol.get(prior_h, 0.005))
            if not np.isfinite(v1) or v1 <= 0:
                v1 = 0.005
            p1_dec = float(df1.at[prior_h, "close"])
            for ticket in TICKET_LADDER_USD:
                t24 = pd.date_range(prior_h - pd.Timedelta(hours=23), prior_h, freq="h", tz="UTC")
                if not t24.isin(df1.index).all() or not t24.isin(df2.index).all():
                    continue
                qv1 = float(df1.loc[t24, "quote_volume"].sum())
                qv2 = float(df2.loc[t24, "quote_volume"].sum())
                est_imp = 2.0 * (
                    _estimate_impact_fraction(qv1, v1, ticket, CAL_TWAP_HOURS)
                    + _estimate_impact_fraction(qv2, v1, ticket, CAL_TWAP_HOURS)
                )
                hurdle = 4.0 * BASE_FEE_SIDE + est_imp
                if abs(spread_dev) <= hurdle:
                    continue
                direction = 1 if spread_dev > 0 else -1
                qty = ticket / p1_dec  # Strictly causal quantity at decision price
                f1_in = _twap_fill(df1, enter_t, CAL_TWAP_HOURS, qty, v1)
                f2_in = _twap_fill(df2, enter_t, CAL_TWAP_HOURS, qty, v1)
                v1_ex = float(perp_vol.get(exit_t - pd.Timedelta(hours=1), v1))
                f1_out = _twap_fill(df1, exit_t, CAL_TWAP_HOURS, qty, v1_ex if np.isfinite(v1_ex) else v1)
                f2_out = _twap_fill(df2, exit_t, CAL_TWAP_HOURS, qty, v1_ex if np.isfinite(v1_ex) else v1)
                if any(x is None for x in (f1_in, f2_in, f1_out, f2_out)):
                    continue
                p1i, i1i, pt1i = f1_in
                p2i, i2i, pt2i = f2_in
                p1o, i1o, pt1o = f1_out
                p2o, i2o, pt2o = f2_out
                gross = direction * qty * ((p1o - p1i) - (p2o - p2i))
                traded = qty * (p1i + p2i + p1o + p2o)
                b_fee = BASE_FEE_SIDE * traded
                s_fee = STRESS_FEE_SIDE * traded
                imp = i1i + i2i + i1o + i2o
                cal_trades.append(dict(
                    window=win_lbl, asset=asset, near=c1, far=c2, ticket_usd=ticket,
                    decision_utc=decision_utc, entry_start_utc=enter_t, exit_utc=exit_t,
                    direction="long_near_short_far" if direction == 1 else "short_near_long_far",
                    spread_dev_bp=spread_dev * 1e4, hurdle_bp=hurdle * 1e4,
                    gross_usd=gross, impact_usd=imp,
                    net_base_usd=gross - b_fee - imp,
                    net_stress_usd=gross - s_fee - imp,
                    net_base_bp=(gross - b_fee - imp) / ticket * 1e4,
                    net_stress_bp=(gross - s_fee - imp) / ticket * 1e4,
                    max_part=max(pt1i, pt2i, pt1o, pt2o),
                ))

    cal_df = pd.DataFrame(cal_trades)

    # Summarize B1a across (window, asset, ticket_usd) + evaluate advance hurdles
    rv_sum_rows = []
    if not rv_df.empty:
        for (win, asset, ticket), grp in rv_df.groupby(["window", "asset", "ticket_usd"]):
            net_b = float(grp["net_base_usd"].sum())
            net_s = float(grp["net_stress_usd"].sum())
            best_s = float(grp["net_stress_usd"].max())
            ex_best_s = net_s - max(0.0, best_s)
            med_part = float(grp["max_delivery_part"].median())
            max_part = float(grp["max_delivery_part"].max())
            # Annualized OES margin opportunity savings vs USDT margin (isolated 2x lock = 1.0204x ticket)
            hold_yrs = float(grp["hold_days"].sum() / 365.0)
            est_oes_margin_save_usd = hold_yrs * (ticket / (1.0 - HAIRCUT)) * 0.04  # indicative @4% T-bill
            adv = bool(net_b > 0 and net_s > 0 and ex_best_s > 0 and med_part < MAX_MEDIAN_PARTICIPATION)
            rv_sum_rows.append(dict(
                window=win, asset=asset, ticket_usd=ticket,
                n_trades=len(grp), winners_base=int(grp["net_base_usd"].gt(0).sum()),
                winners_stress=int(grp["net_stress_usd"].gt(0).sum()),
                gross_price_usd=float(grp["price_pnl_usd"].sum()),
                funding_usd=float(grp["funding_pnl_usd"].sum()),
                impact_usd=float(grp["impact_usd"].sum()),
                net_base_usd=net_b, net_stress_usd=net_s,
                net_base_nav_bp=net_b / NAV_USD * 1e4,
                net_stress_nav_bp=net_s / NAV_USD * 1e4,
                stress_ex_best_usd=ex_best_s,
                median_part_pct=med_part * 100.0,
                max_part_pct=max_part * 100.0,
                est_usdt_margin_drag_saved_usd=est_oes_margin_save_usd,
                trade_hurdles_met=adv,
            ))
    rv_summary = pd.DataFrame(rv_sum_rows)

    cal_sum_rows = []
    if not cal_df.empty:
        for (win, asset, ticket), grp in cal_df.groupby(["window", "asset", "ticket_usd"]):
            cal_sum_rows.append(dict(
                window=win, asset=asset, ticket_usd=ticket,
                n_trades=len(grp),
                winners_stress=int(grp["net_stress_usd"].gt(0).sum()),
                net_base_usd=float(grp["net_base_usd"].sum()),
                net_stress_usd=float(grp["net_stress_usd"].sum()),
                median_part_pct=float(grp["max_part"].median() * 100.0),
                max_part_pct=float(grp["max_part"].max() * 100.0),
            ))
    cal_summary = pd.DataFrame(cal_sum_rows)

    directory.mkdir(parents=True, exist_ok=True)
    tables = {
        "rv_trades": rv_df,
        "rv_summary": rv_summary,
        "calendar_trades": cal_df,
        "calendar_summary": cal_summary,
        "sources": pd.DataFrame(sources).drop_duplicates(subset=["url"]),
    }
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    res = run_rv_and_calendar()
    for k in ("rv_summary", "calendar_summary"):
        print(f"\n=== {k} ===")
        print(res[k].to_string(index=False) if not res[k].empty else "(empty)")
