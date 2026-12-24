"""Point-in-time USYC NAV updates and BNY's Ethereum A BUIDL distributions.

The time index names the START of the ledger hour. A report within that hour
affects end-of-hour wealth only. A decision at that hour's open cannot use it.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import pandas as pd

from finda_perp.collateral.calendar import build_fedwire_open_dates

CACHE = Path(__file__).resolve().parents[3] / "data/raw/rwa/eth_reports"
USYC = "0x74f2199aeb743f68f05943e5715a33eaf2b61f53"
LEGACY = "0x4c48bcb2160f8e0adbf9d4f3b034f1e36d1f8b3e"
BNY = "0x7b0ec8d1d1254358a77f107118e96885eddceb16"
ANSWER = "0x0559884fd3a460db3073b7fc896cc77986f16e378210ded43186175bf646fc5f"
BALANCE = "0x5b7cc50abec1213389ab97e9a8a943a34d830d933a2d35897262daeb262bf402"
UPDATED = "0xfe8cb7784c01ae1334f5267aa05075d6f494b10cea556e88cde87f84aff20503"
FIRST_BLOCK, LAST_BLOCK = 22500000, 26326000
START = pd.Timestamp("2025-07-25", tz="UTC")
COMMON = pd.Timestamp("2025-11-15", tz="UTC")
STOP = pd.Timestamp("2026-11-01", tz="UTC")  # exclusive
FEEDS = {
    "usyc": (USYC, ANSWER, None),
    "usyc_legacy": (LEGACY, BALANCE, None),
    "buidl_distribution": (BNY, UPDATED, 6),
    "buidl_valuation": (BNY, UPDATED, 4),
}


def _logs(name, cache):
    address, event, field = FEEDS[name]
    params = dict(module="logs", action="getLogs", address=address, topic0=event,
                  fromBlock=FIRST_BLOCK, toBlock=LAST_BLOCK)
    if field is not None:
        params.update(topic1=f"0x{2:064x}", topic2=f"0x{field:064x}",
                      topic0_1_opr="and", topic0_2_opr="and", topic1_2_opr="and")
    url = "https://eth.blockscout.com/api?" + urlencode(params)
    retrieved_url = url
    path = cache / f"{name}.json"
    from_cache = path.exists()
    if from_cache:
        raw = path.read_bytes()
    else:
        try:
            with urlopen(url, timeout=60) as response:
                raw = response.read()
        except HTTPError as exc:
            if not 500 <= exc.code < 600:
                raise
            # Some indexers fail on an explicit end block. Keep the same local cutoff below.
            retrieved_url = url.replace(f"toBlock={LAST_BLOCK}", "toBlock=latest")
            with urlopen(retrieved_url, timeout=60) as response:
                raw = response.read()
    payload = json.loads(raw)
    records = payload.get("result")
    if payload.get("status") != "1" or not records or len(records) >= 1000:
        raise ValueError(f"{name}: missing or potentially truncated Ethereum logs")
    rows = []
    max_raw_block = -1
    for event_log in records:
        if event_log["address"].lower() != address or event_log.get("removed"):
            raise ValueError(f"{name}: wrong address or removed event")
        topics = event_log["topics"]
        block = int(event_log["blockNumber"], 16)
        if block > max_raw_block:
            max_raw_block = block
        if not FIRST_BLOCK <= block <= LAST_BLOCK or topics[0] != event:
            continue
        if field is not None and (int(topics[1], 16), int(topics[2], 16)) != (2, field):
            raise ValueError("Wrong BNY share class or data field")
        words = event_log["data"][2:]
        if len(words) != (320 if event == BALANCE else 64):
            raise ValueError(f"{name}: invalid ABI payload")
        data = [int(words[i:i + 64], 16) for i in range(0, len(words), 64)]
        timestamp = int(event_log["timeStamp"], 16)
        if event == ANSWER:
            value, seq = int(topics[1], 16), int(topics[2], 16)
            if data[0] > timestamp:
                raise ValueError("USYC report dated after its block")
        elif event == BALANCE:
            value, seq = data[3], data[0]
        else:
            value, seq = data[0], field
        rows.append((block, int(event_log["logIndex"], 16), event_log["transactionHash"],
                     timestamp, seq, value))
    if not rows:
        raise ValueError(f"{name}: empty event selection")
    frame = pd.DataFrame(sorted(rows), columns=["block", "log_index", "tx", "timestamp", "seq", "raw"])
    if frame.duplicated(["block", "log_index"]).any() or not frame.timestamp.is_monotonic_increasing:
        raise ValueError(f"{name}: duplicate or out-of-order block timestamps")
    frame["published"] = pd.to_datetime(frame.timestamp, unit="s", utc=True)
    if from_cache and max_raw_block > LAST_BLOCK:
        retrieved_url = "cached_unverified_beyond_last_block"
    if not from_cache:
        cache.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=cache, prefix=f".{name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(raw)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
    source = dict(name=name, query=url, requested_url=url, retrieved_url=retrieved_url,
                  selected_block_min=int(frame.block.min()), selected_block_max=int(frame.block.max()),
                  cache_block_max=max_raw_block, events=len(frame),
                  cache_sha256=hashlib.sha256(raw).hexdigest(),
                  selected_sha256=hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest())
    return frame, source


def _usyc(current, legacy):
    # Circle's former eight-decimal feed is an independent encoding of the same marks.
    for feed in (current, legacy):
        if not feed.seq.diff().iloc[1:].eq(1).all() or (feed.raw <= 0).any():
            raise ValueError("Invalid USYC prices or missing rounds")
    dates = current.published.dt.tz_convert("America/New_York").dt.date
    old_dates = legacy.published.dt.tz_convert("America/New_York").dt.date
    if not dates.equals(old_dates) or dates.duplicated().any():
        raise ValueError("USYC report dates differ")
    if not (current.raw // 10**10).equals(legacy.raw):
        raise ValueError("USYC oracle prices disagree")
    out = current.copy()
    out["date"] = dates
    out["value"] = out.raw / 1e18
    out["return_rate"] = out.value.pct_change(fill_method=None)
    return out


def _buidl(distributions, valuations):
    # BNY DataUpdated(shareClass=2, key=6) is a per-share distribution in 1e-9 USD.
    # Key 4 in the same transaction identifies the valuation date, even after UTC midnight.
    out = distributions.merge(valuations[["block", "tx", "raw"]].rename(columns={"raw": "valuation"}),
                              on=["block", "tx"], validate="one_to_one", how="outer", indicator=True)
    if not out["_merge"].eq("both").all():
        raise ValueError("Missing BNY valuation or distribution")
    out = out.drop(columns="_merge").sort_values(["block", "log_index"])
    date = pd.to_datetime(out.valuation, unit="s", utc=True)
    out["date"] = date.dt.tz_convert("America/New_York").dt.date
    if (date > out.published).any() or (out.raw < 0).any() or out.groupby("date").raw.nunique().gt(1).any():
        raise ValueError("Invalid or conflicting BNY distributions")
    out = out.drop_duplicates("date", keep="first").copy()
    out["value"] = out.raw / 1e9
    out["return_rate"] = out.value  # $1 share, distributions reinvested once at publication
    return out


def load_reports(cache=CACHE):
    logs, sources = {}, []
    for name in FEEDS:
        raw_frame, meta = _logs(name, cache)
        # Apply the sample upper cutoff before cross-feed validation so post-STOP
        # republications inside LAST_BLOCK cannot invalidate a completed study window.
        logs[name] = raw_frame.loc[raw_frame.published < STOP].reset_index(drop=True)
        sources.append(meta)
    feeds = {"USYC": _usyc(logs["usyc"], logs["usyc_legacy"]),
             "BUIDL": _buidl(logs["buidl_distribution"], logs["buidl_valuation"])}
    for token, start in (("USYC", START), ("BUIDL", COMMON)):
        # Explicitly reconcile this sample's calendar rather than forward-filling missing returns.
        days = build_fedwire_open_dates("2025-07-24" if token == "USYC" else "2025-11-14",
                                       "2026-10-31")
        exceptions = ["2026-07-03"] + (["2026-04-03"] if token == "BUIDL" else [])
        expected = days.difference(pd.to_datetime(exceptions))
        frame = feeds[token]
        frame = frame.loc[(frame.published >= start - pd.Timedelta(days=1)) &
                          (frame.published < STOP)].copy()
        if not pd.DatetimeIndex(frame.date).equals(expected):
            raise ValueError(f"{token}: unexpected or missing valuation dates")
        feeds[token] = frame
    return feeds, pd.DataFrame(sources)


def hourly_returns(reports, clock):
    """Credit at the close of the posting hour, never distribute weekend income backwards."""
    if (not len(clock) or clock.tz is None or str(clock.tz) != "UTC"
            or clock[0] != clock[0].floor("h")
            or not clock.equals(pd.date_range(clock[0], clock[-1], freq="h", tz="UTC"))):
        raise ValueError("Expected consecutive UTC hours aligned to the hour")
    if reports.empty:
        raise ValueError("Missing or invalid report returns")
    pub_utc = pd.to_datetime(reports.published, utc=True)
    if pub_utc.isna().any():
        raise ValueError("Missing or NaT publication timestamp in reports")
    mask = (pub_utc >= clock[0]) & (pub_utc < clock[-1] + pd.Timedelta(hours=1))
    events = reports.loc[mask]
    if events.empty:
        return pd.Series(0.0, index=clock)
    if not np.isfinite(events.return_rate).all() or (events.return_rate <= -1).any():
        raise ValueError("Missing or invalid report returns")
    hours = pub_utc.loc[mask].dt.floor("h")
    if hours.duplicated().any():
        raise ValueError("Multiple distinct reports in an hour")
    return pd.Series(events.return_rate.to_numpy(), index=hours).reindex(clock, fill_value=0.0)
