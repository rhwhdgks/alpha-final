"""Binance Vision 공개 자료를 여러 종목에 걸쳐 내려받는 도구.

- 목록 조회: S3 버킷 목록 API(`?prefix=...`)로 파일 이름·크기·ETag를 받는다.
- 내려받기: 병렬로 받고, ETag(작은 파일은 MD5와 같음)로 손상 여부를 확인한다.
- 저장 위치: `data/raw/crypto_crowding/vision/` 아래에 원래 경로 그대로 저장한다.
- 이미 받은 파일은 크기와 MD5가 맞으면 다시 받지 않는다.

이 모듈은 자료를 받기만 하고 해석하지 않는다.
"""

from __future__ import annotations

import concurrent.futures as cf
import hashlib
import io
import pathlib
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass

import pandas as pd

LIST_URL = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
FILE_URL = "https://data.binance.vision/"
S3_NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
ROOT = pathlib.Path(__file__).resolve().parents[3]
RAW_DIR = ROOT / "data/raw/crypto_crowding/vision"
USER_AGENT = "finda-research-downloader/1.0"


@dataclass(frozen=True)
class RemoteObject:
    key: str
    size: int
    etag: str

    @property
    def md5(self) -> str | None:
        # 여러 조각으로 올린 파일의 ETag에는 '-'가 붙고 MD5가 아니다.
        return None if "-" in self.etag else self.etag

    def local_path(self, raw_dir: pathlib.Path = RAW_DIR) -> pathlib.Path:
        return raw_dir / self.key.removeprefix("data/")


def _get(url: str, timeout: int = 60, retries: int = 5) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                raise
            last = e
        except Exception as e:  # 네트워크 일시 오류
            last = e
        time.sleep(min(2**attempt, 20))
    raise RuntimeError(f"내려받기 실패: {url}") from last


def list_objects(prefix: str) -> list[RemoteObject]:
    """prefix 아래의 모든 파일(하위 폴더 포함). CHECKSUM 파일은 뺀다."""
    out: list[RemoteObject] = []
    marker = ""
    while True:
        q = {"prefix": prefix}
        if marker:
            q["marker"] = marker
        root = ET.fromstring(_get(f"{LIST_URL}?{urllib.parse.urlencode(q)}"))
        contents = root.findall("s3:Contents", S3_NS)
        for c in contents:
            key = c.findtext("s3:Key", namespaces=S3_NS)
            if key.endswith(".CHECKSUM"):
                continue
            out.append(
                RemoteObject(
                    key=key,
                    size=int(c.findtext("s3:Size", namespaces=S3_NS)),
                    etag=c.findtext("s3:ETag", namespaces=S3_NS).strip('"'),
                )
            )
        truncated = root.findtext("s3:IsTruncated", namespaces=S3_NS) == "true"
        if not truncated or not contents:
            return out
        marker = root.findtext("s3:NextMarker", namespaces=S3_NS) or contents[-1].findtext("s3:Key", namespaces=S3_NS)


def list_prefixes(prefix: str) -> list[str]:
    """prefix 바로 아래의 폴더 이름(예: 종목 코드) 목록."""
    out: list[str] = []
    marker = ""
    while True:
        q = {"prefix": prefix, "delimiter": "/"}
        if marker:
            q["marker"] = marker
        root = ET.fromstring(_get(f"{LIST_URL}?{urllib.parse.urlencode(q)}"))
        found = [p.findtext("s3:Prefix", namespaces=S3_NS) for p in root.findall("s3:CommonPrefixes", S3_NS)]
        out.extend(x[len(prefix):].strip("/") for x in found)
        truncated = root.findtext("s3:IsTruncated", namespaces=S3_NS) == "true"
        marker = root.findtext("s3:NextMarker", namespaces=S3_NS) or ""
        if not truncated or not marker:
            return out


def list_many(prefixes: list[str], workers: int = 16) -> dict[str, list[RemoteObject]]:
    with cf.ThreadPoolExecutor(workers) as ex:
        return dict(zip(prefixes, ex.map(list_objects, prefixes)))


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()


def _fetch_one(obj: RemoteObject, raw_dir: pathlib.Path) -> dict:
    path = obj.local_path(raw_dir)
    if path.exists() and path.stat().st_size == obj.size:
        data = path.read_bytes()
        if obj.md5 is None or _md5(data) == obj.md5:
            return _row(obj, data, "cached")
    data = _get(FILE_URL + urllib.parse.quote(obj.key))
    if len(data) != obj.size or (obj.md5 is not None and _md5(data) != obj.md5):
        data = _get(FILE_URL + urllib.parse.quote(obj.key))  # 한 번 더 시도
        if len(data) != obj.size or (obj.md5 is not None and _md5(data) != obj.md5):
            raise RuntimeError(f"크기 또는 MD5 불일치: {obj.key}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(path)
    return _row(obj, data, "downloaded")


def _row(obj: RemoteObject, data: bytes, status: str) -> dict:
    return {
        "key": obj.key,
        "bytes": len(data),
        "md5": _md5(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "md5_verified": obj.md5 is not None,
        "status": status,
    }


def download(objs: list[RemoteObject], raw_dir: pathlib.Path = RAW_DIR, workers: int = 24, label: str = "") -> pd.DataFrame:
    """objs를 병렬로 내려받고 파일별 기록표(키, 크기, MD5, SHA-256)를 돌려준다."""
    rows: list[dict] = []
    done = 0
    t0 = time.time()
    with cf.ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(_fetch_one, o, raw_dir) for o in objs]
        for f in cf.as_completed(futs):
            rows.append(f.result())
            done += 1
            if done % 5000 == 0:
                print(f"  [{label}] {done:,}/{len(objs):,} ({time.time() - t0:.0f}초)", flush=True)
    return pd.DataFrame(rows).sort_values("key").reset_index(drop=True)


KLINE_COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "count", "taker_buy_volume", "taker_buy_quote_volume", "ignore",
]


def read_zip_csv(path: pathlib.Path) -> bytes:
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".csv")]
        if len(names) != 1:
            raise ValueError(f"zip 안 CSV 개수 이상: {path} {names}")
        return z.read(names[0])


def read_kline_zip(path: pathlib.Path) -> pd.DataFrame:
    """kline 계열(가격·premium·mark) zip. 머리글이 있는 파일과 없는 파일을 모두 처리한다."""
    raw = read_zip_csv(path)
    has_header = not raw[:1].isdigit()
    df = pd.read_csv(io.BytesIO(raw), header=0 if has_header else None)
    if not has_header:
        df.columns = KLINE_COLS[: df.shape[1]]
    t = pd.to_numeric(df["open_time"])
    unit = "us" if t.max() > 1e14 else "ms"  # 일부 자료는 마이크로초
    df["open_time"] = pd.to_datetime(t, unit=unit, utc=True)
    return df
