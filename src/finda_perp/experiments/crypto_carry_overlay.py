"""Crypto carry overlay study using public Binance Vision contract OI and premium bars."""
from __future__ import annotations

import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen
from zipfile import ZipFile
import time

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import RAW_CRYPTO_DIR, FAPI_BASE, VISION_BASE, _parse_kline_zip
from finda_perp.experiments.carry_robustness_and_empirical import (
    ASSET_SPECS,
    load_asset_panels,
    load_empirical_rwa_hourly,
)
from finda_perp.strategies.carry_sim import (
    CollateralSpec,
    compute_vol_only_leverage_schedule,
    simulate_carry_p0_fixed,
)

BASE = "https://data.binance.vision/data/futures/um"
CACHE = RAW_CRYPTO_DIR.parent / "crypto_carry_overlay"
SYMBOLS = tuple(spec[0] for spec in ASSET_SPECS)


def _cache_source(path: Path, url: str) -> bytes:
    """Preserve source responses atomically, checking zipped CSVs before installation."""
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(4):
            try:
                with urlopen(url, timeout=25) as resp:
                    raw = resp.read()
                if path.suffix == ".zip":
                    with ZipFile(io.BytesIO(raw)) as z:
                        if len(z.namelist()) != 1 or z.testzip() is not None:
                            raise ValueError(f"Invalid archive {url}")
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(raw)
                os.replace(tmp, path)
                break
            except (HTTPError, URLError, TimeoutError) as exc:
                if attempt == 3 or isinstance(exc, HTTPError) and exc.code == 404:
                    raise
                time.sleep(2 ** attempt)
    return path.read_bytes()


def _cache_archive(relative: str) -> tuple[str, str, int]:
    raw = _cache_source(CACHE / relative, f"{BASE}/{relative}")
    return relative, hashlib.sha256(raw).hexdigest(), len(raw)


def fetch_crypto_archives(start="2026-03-01", end="2026-10-30") -> pd.DataFrame:
    days = pd.date_range(start, end, freq="D")
    months = days.to_period("M").unique().astype(str)
    files = []
    for s in SYMBOLS:
        files.extend(f"daily/metrics/{s}/{s}-metrics-{day:%Y-%m-%d}.zip" for day in days)
        files.extend(f"monthly/premiumIndexKlines/{s}/1h/{s}-1h-{month}.zip" for month in months)
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = list(pool.map(_cache_archive, files))
    return pd.DataFrame(rows, columns=["relative_url", "sha256", "bytes"])


def _daily_crypto_features(manifest: pd.DataFrame, days: pd.DatetimeIndex):
    premium = pd.DataFrame(np.nan, index=days, columns=SYMBOLS)
    oi_qty = premium.copy()
    for relative in manifest["relative_url"]:
        path = CACHE / relative
        if relative.startswith("monthly/"):
            symbol = path.parents[1].name
            bars = pd.read_csv(path, usecols=["close_time", "close"])
            end = pd.to_datetime(bars["close_time"], unit="ms", utc=True)
            selected = bars.loc[end.dt.hour.eq(23)]
            daily = pd.Series(selected["close"].to_numpy(), index=end[selected.index].dt.normalize())
            if not daily.index.is_unique:
                raise ValueError(f"Duplicate daily closing premium in {path.name}")
            overlap = days.intersection(daily.index)
            premium.loc[overlap, symbol] = daily.loc[overlap]
        else:
            symbol = path.parent.name
            day = pd.Timestamp(path.stem[-10:], tz="UTC")
            metrics = pd.read_csv(path, usecols=["create_time", "symbol", "sum_open_interest"])
            if not metrics["symbol"].eq(symbol).all():
                raise ValueError(f"Symbol mismatch in {path.name}")
            ts = pd.to_datetime(metrics["create_time"], utc=True)
            nearby = ts.between(day + pd.Timedelta(hours=23, minutes=45),
                                day + pd.Timedelta(hours=23, minutes=55))
            ok = nearby & metrics["sum_open_interest"].gt(0)
            if ok.any():
                oi_qty.loc[day, symbol] = metrics.loc[ts[ok].idxmax(), "sum_open_interest"]
    # The June 2026 monthly archives omit a whole day present in Vision's
    # daily archives. Use that day's original closing bar, never a stale price.
    supplements = []
    for symbol in SYMBOLS:
        for day in days[premium[symbol].isna()]:
            relative = f"daily/premiumIndexKlines/{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip"
            try:
                receipt = _cache_archive(relative)
            except HTTPError as exc:
                if exc.code != 404:
                    raise
                continue
            bars = pd.read_csv(CACHE / relative, usecols=["close_time", "close"])
            close_time = pd.to_datetime(bars["close_time"], utc=True, unit="ms")
            expected = day + pd.Timedelta(days=1) - pd.Timedelta(milliseconds=1)
            observed = bars.loc[close_time.eq(expected), "close"]
            if len(observed) == 1:
                premium.loc[day, symbol] = observed.iloc[0]
            supplements.append(receipt)
    receipts = pd.DataFrame(supplements, columns=manifest.columns)
    return premium, oi_qty, pd.concat([manifest, receipts], ignore_index=True)


def _matched_scale(crowd: pd.DataFrame, base: pd.DataFrame) -> np.ndarray:
    """Use only cumulative exposures observed by decision-bar close; engine consumes lag 1."""
    target = crowd["short_to_nav"].cumsum()
    unscaled = base["short_to_nav"].cumsum()
    ratio = target.div(unscaled.where(unscaled > 0)).fillna(1.0)
    return ratio.clip(upper=1.0).to_numpy()


def _extend_crypto_panels(panels: dict[str, pd.DataFrame], end: pd.Timestamp) -> list[dict]:
    """Append newly observed bars from their official archives; original panels stay read-only."""
    boundary = {frame["time"].iloc[-1] for frame in panels.values()}
    if len(boundary) != 1:
        raise ValueError("Crypto panels do not have the same final hour")
    start = boundary.pop() + pd.Timedelta(hours=1)
    if end < start:
        return []
    dates = pd.date_range(start.normalize(), end.normalize(), freq="D")
    clock = pd.date_range(start, end, freq="h")
    extension_dir = CACHE / "price_funding_extension"
    sources = []
    def read(relative: str, url: str) -> bytes:
        raw = _cache_source(extension_dir / relative, url)
        sources.append(dict(path=relative, url=url, sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw)))
        return raw

    t0 = (start - pd.Timedelta(days=10)).date()
    t1 = end.date()
    fred_url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3&cosd={t0}&coed={t1}"
    tb = pd.read_csv(io.BytesIO(read(f"DTB3_{t0}_{t1}.csv", fred_url)))
    rf = pd.Series(pd.to_numeric(tb["DTB3"], errors="coerce").to_numpy() / 100,
                   index=pd.to_datetime(tb["observation_date"], utc=True) + pd.Timedelta(days=1)).dropna()
    rf = rf.sort_index().reindex(clock, method="ffill")
    if rf.isna().any():
        raise ValueError("Missing causal T-bill rates for crypto extension")
    def extend_symbol(symbol: str):
        grid = pd.DataFrame(index=clock)
        for prefix, market in (("S", "spot/daily/klines"), ("F", "futures/um/daily/klines"),
                               ("M", "futures/um/daily/markPriceKlines")):
            frames = []
            for day in dates:
                relative = f"{market}/{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip"
                bars = _parse_kline_zip(read(relative, f"{VISION_BASE}/{relative}"))
                bars.index = pd.to_datetime(bars["open_time_ms"], unit="ms", utc=True)
                if bars.index.has_duplicates or not (bars.index.normalize() == day).all():
                    raise ValueError(f"Unexpected timestamp in {relative}")
                frames.append(bars)
            cols = {"open": "open", "high": "high", "low": "low", "close": "close"}
            if prefix != "M":
                cols["quote_volume"] = "qvol"
            raw = pd.concat(frames).reindex(clock)
            for col, dest in cols.items():
                grid[f"{prefix}_{dest}"] = raw[col]
            if grid[[f"{prefix}_{k}" for k in ("open", "high", "low", "close")]].isna().any().any():
                raise ValueError(f"Missing historical {prefix} OHLC bars for {symbol}")
        # Cross-check timestamps and rates recorded by the Vision archive against
        # REST settlements, which additionally retain the mark used for payment.
        t0_ms = int(start.timestamp() * 1000)
        t1_ms = int((end + pd.Timedelta(hours=1)).timestamp() * 1000) - 1
        url = f"{FAPI_BASE}/fapi/v1/fundingRate?symbol={symbol}&startTime={t0_ms}&endTime={t1_ms}&limit=1000"
        events = pd.DataFrame(json.loads(read(f"funding/{symbol}_{t0_ms}_{t1_ms}.json", url)))
        rates = pd.to_numeric(events.set_index("fundingTime")["fundingRate"])
        monthly = []
        for ym in sorted(set(dates.strftime("%Y-%m"))):
            relative = f"monthly/fundingRate/{symbol}/{symbol}-fundingRate-{ym}.zip"
            raw = read(relative, f"{BASE}/{relative}")
            monthly.append(pd.read_csv(io.BytesIO(raw), compression="zip").set_index("calc_time")["last_funding_rate"])
        expected = pd.concat(monthly).sort_index().loc[t0_ms:t1_ms]
        if not rates.index.equals(expected.index) or not np.allclose(rates, expected, rtol=0, atol=1e-12):
            raise ValueError(f"REST/Vision funding event mismatch for {symbol}")
        mark = pd.to_numeric(events["markPrice"])
        event_time = pd.to_datetime(events["fundingTime"], unit="ms", utc=True)
        bar = event_time.dt.round("h")
        if bar.duplicated().any() or (bar - event_time).abs().max() > pd.Timedelta(seconds=1) or not mark.gt(0).all():
            raise ValueError(f"Unresolved funding timestamp or mark for {symbol}")
        grid["fr"] = pd.Series(rates.to_numpy(), index=bar).reindex(clock).fillna(0)
        grid["funding_mark"] = pd.Series(mark.to_numpy(), index=bar).reindex(clock)
        grid["has_funding"] = grid["funding_mark"].notna()
        grid["n_fund_events"] = grid["has_funding"].astype(int)
        grid["dtb3"] = rf
        for kind in ("perp_missing", "spot_missing", "mark_missing"):
            grid[kind] = False
        return pd.concat([panels[symbol], grid.rename_axis("time").reset_index()], ignore_index=True)
    with ThreadPoolExecutor(max_workers=len(SYMBOLS)) as workers:
        extended = list(workers.map(extend_symbol, SYMBOLS))
    panels.update(zip(SYMBOLS, extended))
    return sorted(sources, key=lambda x: x["path"])


def _repair_missing_study_marks(history, symbol, start, end):
    """Patch only absent mark observations from matching official daily archives in memory."""
    cols = ["M_open", "M_high", "M_low", "M_close"]
    in_window = history["time"].between(start, end)
    gaps = in_window & history[cols].isna().any(axis=1)
    if not gaps.any():
        return history, []
    patched = history.copy()
    receipts = []
    for day in history.loc[gaps, "time"].dt.normalize().unique():
        relative = f"daily/markPriceKlines/{symbol}/1h/{symbol}-1h-{day:%Y-%m-%d}.zip"
        try:
            _, digest, size = _cache_archive(relative)
        except HTTPError as exc:
            if exc.code != 404:
                raise
            receipts.append({"url": f"{BASE}/{relative}", "status": "missing"})
            continue
        source = _parse_kline_zip((CACHE / relative).read_bytes())
        source.index = pd.to_datetime(source["open_time_ms"], unit="ms", utc=True)
        if source.index.has_duplicates or not (source.index.normalize() == day).all():
            raise ValueError(f"Invalid daily mark archive {relative}")
        ids = patched.index[gaps & patched.time.dt.normalize().eq(day)]
        timestamps = pd.DatetimeIndex(patched.loc[ids, "time"])
        restored = pd.Series(False, index=ids)
        for col in cols:
            original = patched.loc[ids, col]
            replacement = source[col[2:]].reindex(timestamps)
            replacement.index = ids
            missing = original.isna() & replacement.gt(0) & np.isfinite(replacement)
            patched.loc[ids[missing], col] = replacement[missing]
            restored |= missing
        patched.loc[ids, "mark_missing"] = patched.loc[ids, ["M_high", "M_low"]].isna().any(axis=1)
        receipts.append({"url": f"{BASE}/{relative}", "sha256": digest, "bytes": size,
                         "restored_bars_utc": patched.loc[ids[restored], "time"].astype(str).tolist()})
    return patched, receipts


def run_crypto(collateral: str = "BUIDL", buffer: float = 0.02,
               end="2026-10-30 19:00+00:00", cash_rule: str | None = None,
               only_volonly: bool = False, repair_mark_gaps: bool = False) -> tuple[pd.DataFrame, dict]:
    """Simulate independent funded sleeves on the common Window 3 hourly grid."""
    from finda_perp.strategies.carry_overlay import carry_crowding_scales

    if cash_rule not in {None, "horizon95"}:
        raise ValueError("Unknown crypto cash rule")
    if collateral not in {"BUIDL", "USYC", "USDT"}:
        raise ValueError("Choose BUIDL, USYC or USDT")
    start = pd.Timestamp("2026-05-16", tz="UTC")
    end = pd.to_datetime(end, utc=True)
    if not only_volonly:
        days = pd.date_range(pd.Timestamp("2026-03-01", tz="UTC"), end.normalize(), freq="D")
        manifest = fetch_crypto_archives(end=str(end.date()))
        premium, oi_qty, manifest = _daily_crypto_features(manifest, days)
        manifest_path = CACHE / f"archive_manifest_{end:%Y-%m-%d}.csv"
        tmp_path = manifest_path.with_suffix(f".{os.getpid()}.tmp")
        manifest.to_csv(tmp_path, index=False)
        os.replace(tmp_path, manifest_path)
        _, scale, valid = carry_crowding_scales(premium, oi_qty)
    spec = CollateralSpec(
        name=collateral, idle_yield_mode="empirical" if collateral != "USDT" else "zero",
        margin_yield_mode="zero", haircut=0, fee_drag_ann=0,
        fedwire_rebal_delay=True, fedwire_block_entry=True,
    )
    panels = load_asset_panels()
    if set(panels) != set(SYMBOLS):
        raise FileNotFoundError("Missing one or more hourly crypto price/funding panels")
    extension_sources = _extend_crypto_panels(panels, end)
    frames = []
    signal_counts = {}
    mark_receipts = []
    for symbol in SYMBOLS:
        history = panels[symbol]
        if repair_mark_gaps:
            history, receipts = _repair_missing_study_marks(history, symbol, start - pd.Timedelta(days=21), end)
            mark_receipts.extend(receipts)
        window = history["time"].between(start, end)
        df = history[window].reset_index(drop=True)
        if not pd.DatetimeIndex(df["time"]).equals(pd.date_range(start, end, freq="h")):
            raise ValueError(f"Incomplete hourly grid for {symbol}")
        if not only_volonly:
            # UTC day D closes just before D+1 00:00. A completed score enters that
            # day's decision schedule; simulator first consumes it at the 01:00 fill.
            session = pd.DatetimeIndex(df["time"].dt.normalize() - pd.Timedelta(days=1))
            crowd = scale[symbol].reindex(session).to_numpy()
            covered = valid[symbol].reindex(session).to_numpy()
        vol = compute_vol_only_leverage_schedule(history, k_sigma=5.0, l_max=4.0)[window]
        pool = {"BUIDL": "BUIDL_eth", "USYC": "USYC_bsc"}.get(collateral)
        rate = load_empirical_rwa_hourly(pool, df["time"]) if pool else None
        reserve_rate = None
        if cash_rule == "horizon95":
            from finda_perp.collateral.cash_policy import horizon_risk_rates
            warm = history.loc[history.time.between(start - pd.Timedelta(days=21), end)]
            all_rates = horizon_risk_rates(warm["time"], warm["M_close"])
            reserve_rate = np.asarray(all_rates)[warm.time.ge(start).to_numpy()]
        policies = {}
        labels = ("volonly",) if only_volonly else ("fixed4", "volonly", "crowding", "fixed_matched", "vol_matched")
        for label in labels:
            size = None
            lev = vol if label in {"volonly", "vol_matched"} else None
            if label == "crowding":
                size = crowd
            elif label in {"fixed_matched", "vol_matched"}:
                base = policies["volonly" if label == "vol_matched" else "fixed4"]
                size = _matched_scale(policies["crowding"], base)
            _, out = simulate_carry_p0_fixed(
                df, leverage=4.0, spec=spec, tier="low", rebal_hours=24.0,
                leverage_schedule=lev, deployment_scale=size, custom_idle_ann=rate,
                force_two_bucket=True, exchange_buffer_target=buffer if cash_rule is None else 0.0,
                reserve_per_notional=reserve_rate,
            )
            policies[label] = out
            out["policy"] = label
            out["symbol"] = symbol
            out["market"] = "crypto"
            out["mark_close"] = df["M_close"]
            out["ex_cash"] = out["ex_cash_bal"]
            out["deployed"] = (out["nav"] - out["idle_bal"] - out["idle_yield"] - out["ex_cash"]).clip(lower=0)
            out.attrs.clear()  # ledger metadata belongs to the individual sleeve
            frames.append(out)
        if not only_volonly:
            known = pd.Index(session.unique())
            signal_counts[symbol] = {
                "source_days": len(known),
                "oi_days": int(oi_qty[symbol].reindex(known).notna().sum()),
                "premium_days": int(premium[symbol].reindex(known).notna().sum()),
                "valid_p90_days": int(valid[symbol].reindex(known).sum()),
                "trigger_days": int(scale[symbol].reindex(known).lt(1).sum()),
                "valid_decision_hours": int(covered.sum()),
            }
        if reserve_rate is not None:
            signal_counts.setdefault(symbol, {})["missing_reserve_hours"] = int(np.isnan(reserve_rate).sum())
    diagnostics = {
        "extension_sources": len(extension_sources),
        "cash_rule": cash_rule or "fixed_buffer",
        "size_rule": "Same-unit spot and perp, scaled deployable cash at entries and funded 24h rebalances. Closed Fedwire allows existing-buffer topups only.",
        "signal_counts": signal_counts,
    }
    if not only_volonly:
        diagnostics.update({
            "archives": len(manifest),
            "archive_source": BASE,
            "source_manifest_sha256": hashlib.sha256(manifest.to_csv(index=False).encode()).hexdigest(),
            "matching": "Per symbol cumulative realized end-bar short notional/NAV for crowd divided by unscaled base, excluding current fill bar; max scale 1.",
            "feature_timing": "D 23:00 UTC 1h premium close, latest D 23:45-23:55 UTC contract OI; earliest fill D+1 01:00 UTC. Historical observation timestamps, not archive posting times.",
        })
    if cash_rule == "horizon95":
        diagnostics["reserve_basis"] = "Lagged hourly mark risk × paired short quantity × perp opening trade price, recomputed only at funded entry/rebalance; flat target zero with sweeps when open."
    if repair_mark_gaps:
        diagnostics["mark_gap_archives"] = mark_receipts
    if extension_sources:
        source_path = CACHE / f"market_manifest_{end:%Y-%m-%d}.csv"
        source_csv = pd.DataFrame(extension_sources).to_csv(index=False)
        tmp = source_path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(source_csv, encoding="utf-8")
        os.replace(tmp, source_path)
        diagnostics["market_manifest_sha256"] = hashlib.sha256(source_csv.encode()).hexdigest()
    return pd.concat(frames, ignore_index=True), diagnostics
