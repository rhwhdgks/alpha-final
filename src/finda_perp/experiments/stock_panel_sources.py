"""Freeze raw input snapshots and collect only pre-decision Binance history."""
from __future__ import annotations

import csv
import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from finda_perp.experiments.stock_panel_protocol import ALIASES, WEEK, anchors

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / 'data/raw/stock_panel'
OUT = ROOT / 'results/runs/stock_panel'
FRAME = ROOT / 'data/manifests/stock_panel_universe.csv'
BASE = 'https://data.binance.vision/data/futures/um'
SOURCES = {
    'fapi-meta.json': 'https://fapi.binance.com/fapi/v1/exchangeInfo',
    'binance-meta.json': 'https://api.tardis.dev/v1/exchanges/binance',
    'binance-futures-meta.json': 'https://api.tardis.dev/v1/exchanges/binance-futures',
    **{n+'.txt': 'https://www.nasdaqtrader.com/dynamic/SymDir/'+n+'.txt'
       for n in ('nasdaqlisted', 'otherlisted')},
}
LOCAL = threading.local()


def request(url, body=None):
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        retry = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods={"GET", "POST"})
        LOCAL.session.mount("https://", HTTPAdapter(max_retries=retry))
    if body is None:
        response = LOCAL.session.get(url, timeout=30)
    else:
        response = LOCAL.session.post(url, json=body, headers={"Accept": "application/json"}, timeout=30)
    response.raise_for_status()
    return response.content


def save(path, raw):
    if not raw:
        raise ValueError(f"Empty input {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.part')
    tmp.write_bytes(raw)
    tmp.replace(path)


def source(path, url, body=None):
    if not path.exists():
        save(path, request(url, body))
    return path.read_bytes()


def metadata():
    return {name: source(CACHE/'metadata'/name, url) for name, url in SOURCES.items()}


def universe(meta):
    names = {}
    for f in ('nasdaqlisted.txt', 'otherlisted.txt'):
        for row in csv.DictReader(meta[f].decode().splitlines(), delimiter='|'):
            if row.get('Test Issue') == 'N':
                sym = row.get("Symbol") or row["ACT Symbol"]
                names[sym.replace(".", "")] = row['ETF'], row['Security Name']
    futures = {a['symbol']: a for a in json.loads(meta['fapi-meta.json'])['symbols']}
    def products(name):
        return {x['id']: x for x in json.loads(meta[name])['datasets']['symbols']}
    spot = products('binance-meta.json')
    perp = products('binance-futures-meta.json')
    records = []
    for ticker, data in spot.items():
        if not ticker.endswith("BUSDT") or data['availableSince'] < "2026-06-01":
            continue
        s = ticker[:-5]
        code = ALIASES.get(s, s)+"USDT"
        contract = futures.get(code, {})
        typ = contract.get("underlyingType", "missing")
        etf, name = names.get(s, ("?", ""))
        reason = ("other_market" if typ != "EQUITY" else "no_perp" if code not in perp
                  else "etf" if etf == "Y" else "unclassified" if etf != "N" else "stock")
        observed = pd.Timestamp(perp[code]["availableSince"]) if code in perp else pd.NaT
        onboard = pd.Timestamp(contract["onboardDate"], unit="ms", tz="UTC") if contract else pd.NaT
        records.append(dict(symbol=s, ticker=ticker, contract=code, name=name, kind=reason,
                            underlying=typ, spot_from=pd.Timestamp(data["availableSince"]),
                            observed=observed, onboard=onboard, perp_from=max(observed, onboard),
                            spot_until=data.get("availableTo"), perp_until=perp.get(code, {}).get("availableTo")))
    return pd.DataFrame(records).sort_values('symbol').reset_index(drop=True)


def panel(assets):
    rows = []
    for r in assets[assets.kind.eq("stock")].itertuples():
        for t in anchors():
            midnight = t.normalize()
            if r.spot_from >= midnight-WEEK or r.perp_from > t-timedelta(days=30):
                continue
            rows.append(dict(symbol=r.symbol, contract=r.contract, decision=t))
    return pd.DataFrame(rows)


def locked_assets():
    assets = pd.read_csv(FRAME, keep_default_na=False)
    for key in ("perp_from", "spot_from", "observed", "onboard"):
        assets[key] = pd.to_datetime(assets[key], utc=True)
    stocks = assets[assets.kind == "stock"]
    if not stocks.underlying.eq("EQUITY").all():
        raise ValueError("Non-US equity mapping in locked frame")
    if assets.ticker.duplicated().any() or assets[assets.kind == "stock"].contract.duplicated().any():
        raise ValueError("Duplicate pairs in metadata")
    return assets


def names(grid):
    oi, prem = set(), set()
    for r in grid.itertuples():
        u = r.contract
        for d in pd.date_range(r.decision.normalize()-2*WEEK, periods=14):
            oi.add(f"daily/metrics/{u}/{u}-metrics-{d:%Y-%m-%d}.zip")
            if d >= r.decision.normalize()-WEEK:
                prem.add(f"monthly/premiumIndexKlines/{u}/1h/{u}-1h-{d:%Y-%m}.zip")
    return sorted(oi | prem)


def vision(name):
    path = CACHE / name
    url = BASE + "/" + name
    checksum = source(Path(str(path)+".CHECKSUM"), url+".CHECKSUM").decode().split()[0]
    raw = source(path, url)
    if hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError("Checksum mismatch for " + name)
    return dict(url=url, sha256=checksum)


def fetch():
    OUT.mkdir(parents=True, exist_ok=True)
    assets = locked_assets()
    p = panel(assets)
    files = names(p)
    print(assets.kind.value_counts().to_dict(), len(p),p.symbol.nunique(),len(files),flush=True)
    def fetch_one(name):
        try:
            return vision(name)
        except (requests.RequestException, ValueError) as exc:
            print(name,type(exc).__name__,str(exc)[:85],flush=True)
            return None
    with ThreadPoolExecutor(8) as pool:
        manifest = []
        for i, item in enumerate(pool.map(fetch_one,files), 1):
            if i%500 == 0:
                print(i,flush=True)
            if item is not None:
                manifest.append(item)
    if len(manifest) != len(files):
        raise ValueError(f"{len(files) - len(manifest)} archives failed verification")
    pd.DataFrame(manifest).to_csv(OUT/'vision.csv',index=False)


def supplemental(row):
    symbol, contract = row
    start = pd.Timestamp('2026-07-01', tz='UTC').value // 10**6
    end = pd.Timestamp('2026-12-11', tz='UTC').value // 10**6 - 1
    url = (f'https://fapi.binance.com/fapi/v1/fundingRate?symbol={contract}'
           f'&startTime={start}&endTime={end}&limit=1000')
    raw = source(CACHE / 'funding' / (contract+'.json'), url)
    records = json.loads(raw)
    if not 0 < len(records) < 1000 or any(i["symbol"] != contract for i in records):
        raise ValueError(f'Incomplete funding {contract}')
    short_url = 'https://api.finra.org/data/group/otcMarket/name/consolidatedShortInterest'
    body = {"compareFilters": [
        {"fieldName": "settlementDate", "compareType": "greater", "fieldValue": "2026-06-01"},
        {"fieldName": "symbolCode", "compareType": "equal",
         "fieldValue": symbol}], "limit": 100}
    fn = CACHE / 'finra' / (symbol+'.json')
    if not fn.exists():
        response = request(short_url, body)
        if not response:
            # A FINRA 204 reports zero data. Never replace missing days to cover with zero.
            response = b'[]'
        save(fn, response)
    data = fn.read_bytes()
    short = json.loads(data)
    if len(short) >= 100 or any(i['symbolCode'] != body['compareFilters'][-1]['fieldValue'] for i in short):
        raise ValueError(f"FINRA query mismatch {symbol}")
    return [dict(symbol=symbol, url=u, sha256=hashlib.sha256(d).hexdigest())
            for u, d in [(url, raw), (short_url, data)]]


def fetch_events():
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = panel(locked_assets())[['symbol','contract']].drop_duplicates()
    with ThreadPoolExecutor(3) as pool:
        rows = [r for batch in pool.map(supplemental, pairs.itertuples(index=False, name=None))
                for r in batch]
    pd.DataFrame(rows).to_csv(OUT/'events.csv', index=False)


if __name__ == "__main__":
    fetch()
    fetch_events()
