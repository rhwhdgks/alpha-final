"""Fast Coverage Audit for Binance TradFi Equity Perpetuals (①②③④ Data Feasibility).

Checks live public Binance `fapi` + `data.binance.vision` S3 listing / sample ZIPs for:
  1. Active TradFi equity/ETF perp universe & onboard dates
  2. Historical OI availability in Binance Vision `data/futures/um/daily/metrics/{SYM}/`
     vs REST `/futures/data/openInterestHist` (30-day cap)
  3. Historical `premiumIndexKlines` (①) & `klines` taker-buy quote volume (②)
Saves verified coverage manifest to `data/manifests/binance_coverage.json`.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import pathlib
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MANIFEST_OUT = REPO_ROOT / "data" / "manifests" / "binance_coverage.json"

FAPI = "https://fapi.binance.com"
VISION = "https://data.binance.vision/data/futures/um/daily/metrics"

PROBE_SYMBOLS = [
    "TSLAUSDT", "INTCUSDT", "MSTRUSDT", "AMZNUSDT", "COINUSDT", "PLTRUSDT", "CRCLUSDT",
    "EWYUSDT", "METAUSDT", "NVDAUSDT", "GOOGLUSDT", "QQQUSDT", "SPYUSDT", "AAPLUSDT",
    "MUUSDT", "MSFTUSDT", "AMDUSDT", "SOXLUSDT", "SOXSUSDT", "SKHYNIXUSDT", "KORUUSDT",
    "BTCUSDT",
]
PROBE_DATES = ["2026-04-15", "2026-06-15", "2026-08-15", "2026-10-15", "2026-11-25"]


def get_json(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def check_vision_metrics_zip(sym: str, date_str: str) -> tuple[bool, int, bool]:
    """Return (exists, n_rows, has_positive_oi) for a Vision daily metrics ZIP."""
    url = f"{VISION}/{sym}/{sym}-metrics-{date_str}.zip"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            csv_name = zf.namelist()[0]
            df = pd.read_csv(io.BytesIO(zf.read(csv_name)))
        oi_col = "sum_open_interest"
        has_pos = bool((pd.to_numeric(df[oi_col], errors="coerce") > 0).any()) if oi_col in df.columns else False
        return True, len(df), has_pos
    except Exception:
        return False, 0, False


def audit_symbol(sym: str, onboard_str: str, vol_m: float) -> dict:
    # 1. Check Vision metrics ZIPs across 5 milestone dates in 2026
    vision_hits = {}
    for d in PROBE_DATES:
        if d < onboard_str:
            vision_hits[d] = "pre_list"
            continue
        ok, nrows, has_pos = check_vision_metrics_zip(sym, d)
        vision_hits[d] = f"OK({nrows})" if (ok and has_pos) else ("EMPTY" if ok else "404")

    # 2. Check REST openInterestHist earliest available timestamp (30d cap check)
    rest_oi_span = "ERR"
    try:
        oi_hist = get_json(f"{FAPI}/futures/data/openInterestHist?symbol={sym}&period=1d&limit=500")
        if oi_hist:
            t0 = dt.datetime.fromtimestamp(int(oi_hist[0]["timestamp"]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
            t1 = dt.datetime.fromtimestamp(int(oi_hist[-1]["timestamp"]) / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
            rest_oi_span = f"{t0}..{t1} ({len(oi_hist)}d)"
        else:
            rest_oi_span = "EMPTY"
    except Exception as e:
        rest_oi_span = f"ERR({type(e).__name__})"

    # 3. Check premiumIndexKlines & klines (taker buy quote vol) full history from onboard
    prem_days = 0
    taker_ok = False
    try:
        pk = get_json(f"{FAPI}/fapi/v1/premiumIndexKlines?symbol={sym}&interval=1d&limit=500")
        prem_days = len(pk)
    except Exception:
        prem_days = -1
    try:
        kl = get_json(f"{FAPI}/fapi/v1/klines?symbol={sym}&interval=1d&limit=10")
        # index 10 = taker buy quote asset volume
        taker_ok = any(float(x[10]) > 0.0 for x in kl)
    except Exception:
        taker_ok = False

    return {
        "symbol": sym,
        "onboard": onboard_str,
        "vol24h_musd": round(vol_m, 2),
        "prem_1d_bars": prem_days,
        "taker_qvol_ok": taker_ok,
        "rest_oi_hist": rest_oi_span,
        "vision_metrics": vision_hits,
    }


def main() -> None:
    info = get_json(f"{FAPI}/fapi/v1/exchangeInfo")
    tickers = {t["symbol"]: float(t.get("quoteVolume", 0.0)) / 1e6 for t in get_json(f"{FAPI}/fapi/v1/ticker/24hr")}
    sym_meta = {}
    tradfi_equity_count = 0
    tradfi_all_count = 0
    for s in info["symbols"]:
        if s.get("status") != "TRADING":
            continue
        sub = s.get("underlyingSubType") or []
        if "TradFi" in sub:
            tradfi_all_count += 1
            if s.get("underlyingType") == "EQUITY":
                tradfi_equity_count += 1
        ob = dt.datetime.fromtimestamp(s["onboardDate"] / 1000, dt.timezone.utc).strftime("%Y-%m-%d")
        sym_meta[s["symbol"]] = (ob, tickers.get(s["symbol"], 0.0))

    print(f"Binance Active TradFi Perps: total={tradfi_all_count}, EQUITY={tradfi_equity_count}")

    targets = [s for s in PROBE_SYMBOLS if s in sym_meta]
    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(audit_symbol, sym, sym_meta[sym][0], sym_meta[sym][1]) for sym in targets]
        for fut in futs:
            results.append(fut.result())

    # Print summary table
    print(f"\n{'Symbol':12s} | {'Onboard':10s} | {'Vol$M':>7s} | {'Prem1d':>6s} | {'Taker':>5s} | {'REST OI Hist':26s} | Vision Metrics (04-15 / 06-15 / 08-15 / 10-15 / 11-25)")
    print("-" * 135)
    for r in results:
        vm = " / ".join(f"{r['vision_metrics'][d]:>8s}" for d in PROBE_DATES)
        print(f"{r['symbol']:12s} | {r['onboard']:10s} | {r['vol24h_musd']:7.2f} | {r['prem_1d_bars']:6d} | {str(r['taker_qvol_ok']):>5s} | {r['rest_oi_hist']:26s} | {vm}")

    payload = {
        "audited_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "active_tradfi_total": tradfi_all_count,
        "active_tradfi_equity": tradfi_equity_count,
        "probe_dates": PROBE_DATES,
        "symbols": results,
    }
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved coverage manifest: {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
