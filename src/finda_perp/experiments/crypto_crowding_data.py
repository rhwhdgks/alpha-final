"""크립토 쏠림 팩터 연구 1단계: 종목 목록, 일별 거래대금, 매월 투자 대상 만들기.

이 단계는 미래 수익률을 보지 않는다. 투자 대상은 매월 첫날 이전 30일 자료만으로 정한다.

실행 순서:
    python -m finda_perp.experiments.crypto_crowding_data symbols   # 종목 목록과 분류
    python -m finda_perp.experiments.crypto_crowding_data daily     # 일봉(거래대금) 내려받기
    python -m finda_perp.experiments.crypto_crowding_data universe  # 상장·폐지일, 매월 상위 100종
    python -m finda_perp.experiments.crypto_crowding_data bulk      # 투자 대상 종목의 시간별 자료·OI 내려받기
"""

from __future__ import annotations

import json
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

from finda_perp.data_sources import binance_vision_bulk as bv

ROOT = bv.ROOT
BASE = ROOT / "data/raw/crypto_crowding"
PROC = ROOT / "data/processed/crypto_crowding"
OUT = ROOT / "results/runs/crypto_crowding/step1"
EXINFO = BASE / "exchangeInfo_2026-12-20.json"

UNIVERSE_SIZE = 100
LOOKBACK_DAYS = 30
MIN_LISTED_DAYS = 30
FIRST_MONTH = "2021-04-01"  # 탐색 구간 시작
LAST_MONTH = "2026-12-01"

# 가격이 1달러에 묶인 스테이블코인. 이름으로 1차 분류하고, 가격으로 다시 확인한다.
STABLE_BASES = {
    "USDC", "BUSD", "TUSD", "FDUSD", "USDP", "DAI", "USDE", "USD1", "PYUSD", "RLUSD",
    "USDS", "USDD", "GUSD", "SUSD", "EUR", "AEUR", "EURI", "XUSD", "U",
}
# 거래소 정보에서 삭제된 지수형 상품. 현물 거래쌍이 없고(2026-12-20 Vision 확인), 이름이 지수 상품이다.
REMOVED_INDEX = {"BLUEBIRDUSDT", "FOOTBALLUSDT", "DOTECOUSDT"}


def fetch_exchange_info() -> dict:
    if not EXINFO.exists():
        EXINFO.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request("https://fapi.binance.com/fapi/v1/exchangeInfo", headers={"User-Agent": bv.USER_AGENT})
        EXINFO.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    return json.loads(EXINFO.read_text())


def build_symbol_table() -> pd.DataFrame:
    """Vision에 자료가 있는 USDT 무기한선물 전체 + 거래소 정보 + 분류."""
    names = bv.list_prefixes("data/futures/um/monthly/klines/")
    usdt = sorted(n for n in names if n.endswith("USDT"))
    info = {s["symbol"]: s for s in fetch_exchange_info()["symbols"]}
    rows = []
    for sym in usdt:
        s = info.get(sym)
        base = s["baseAsset"] if s else sym.removesuffix("USDT")
        row = {
            "symbol": sym,
            "base": base,
            "in_exchange_info": s is not None,
            "contract_type": s.get("contractType") if s else None,
            "underlying_type": s.get("underlyingType") if s else None,
            "underlying_subtype": "|".join(s.get("underlyingSubType") or []) if s else None,
            "status": s.get("status") if s else None,
            "onboard_date": pd.to_datetime(s["onboardDate"], unit="ms", utc=True) if s else pd.NaT,
        }
        if s is not None and s.get("contractType") != "PERPETUAL":
            row["exclude_reason"] = f"상품종류:{s.get('contractType')}/{s.get('underlyingType')}"
        elif s is not None and s.get("underlyingType") != "COIN":
            row["exclude_reason"] = f"기초자산:{s.get('underlyingType')}"
        elif sym in REMOVED_INDEX:
            row["exclude_reason"] = "기초자산:INDEX(삭제된 지수형)"
        elif base.lstrip("1") in STABLE_BASES or base in STABLE_BASES:
            row["exclude_reason"] = "스테이블코인(이름)"
        else:
            row["exclude_reason"] = ""
        rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "symbols_raw.csv", index=False)
    print(f"Vision USDT 종목 {len(df)}개, 거래소 정보에 없는(완전 삭제) 종목 {(~df.in_exchange_info).sum()}개")
    print(df["exclude_reason"].replace("", "(포함 후보)").value_counts().to_string())
    return df


def download_daily_klines(symbols: list[str]) -> pd.DataFrame:
    prefixes = [f"data/futures/um/monthly/klines/{s}/1d/" for s in symbols]
    listing = bv.list_many(prefixes)
    objs = [o for p in prefixes for o in listing[p]]
    print(f"일봉 월별 파일 {len(objs):,}개 ({sum(o.size for o in objs) / 1e6:.1f} MB)")
    man = bv.download(objs, label="1d")
    man.to_csv(BASE / "manifest_klines_1d.csv", index=False)
    return man


def load_daily_panel(symbols: list[str]) -> pd.DataFrame:
    frames = []
    for sym in symbols:
        d = bv.RAW_DIR / f"futures/um/monthly/klines/{sym}/1d"
        for p in sorted(d.glob("*.zip")):
            k = bv.read_kline_zip(p)
            k["symbol"] = sym
            frames.append(k[["symbol", "open_time", "close", "quote_volume", "count"]])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = df["open_time"].dt.tz_convert(None).dt.normalize()
    df = df.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
    return df


def life_table(panel: pd.DataFrame, end_of_data: pd.Timestamp) -> pd.DataFrame:
    """종목별 첫 거래일, 마지막 거래일, 중간 공백. 마지막 거래일이 자료 끝보다 이르면 폐지(또는 중단)로 본다."""
    traded = panel[panel["quote_volume"] > 0]
    g = traded.groupby("symbol")["date"]
    life = pd.DataFrame({"first_date": g.min(), "last_date": g.max(), "n_days": g.size()})
    life["span_days"] = (life["last_date"] - life["first_date"]).dt.days + 1
    life["gap_days"] = life["span_days"] - life["n_days"]
    life["active_at_end"] = life["last_date"] >= end_of_data
    return life


def stable_price_check(panel: pd.DataFrame, as_of: pd.Timestamp | None = None) -> pd.Series:
    """종가가 0.97~1.03 달러 안에 있었던 날의 비율. 0.95 이상이면 스테이블코인으로 본다.
    as_of를 주면 해당 시각 이전(date < as_of) 자료만 사용한다(월별 인과 필터)."""
    sub = panel if as_of is None else panel[panel["date"] < as_of]
    if sub.empty:
        return pd.Series(dtype=float)
    inside = sub["close"].between(0.97, 1.03)
    return inside.groupby(sub["symbol"]).mean()


def build_universe(panel: pd.DataFrame, life: pd.DataFrame, eligible: set[str],
                   causal_stable: bool = True,
                   first_month: str = FIRST_MONTH, last_month: str = LAST_MONTH) -> pd.DataFrame:
    qv = panel.pivot(index="date", columns="symbol", values="quote_volume").sort_index()
    qv = qv.reindex(pd.date_range(qv.index.min(), qv.index.max(), freq="D")).fillna(0.0)
    assert MIN_LISTED_DAYS <= LOOKBACK_DAYS
    rows = []
    for month in pd.date_range(first_month, last_month, freq="MS"):
        start = month - pd.Timedelta(days=LOOKBACK_DAYS)
        window = qv.loc[start: month - pd.Timedelta(days=1)]
        assert len(window) == LOOKBACK_DAYS and window.index[-1] < month  # 그달 첫날 이전 자료만 사용
        vol30 = window.sum()
        # 상장 30일 조건: 직전 30일 모두 거래가 있어야 한다. 재상장 직후 종목과 거래 중단 종목이 빠진다.
        traded_every_day = (window > 0).all()
        if causal_stable:
            st_m = stable_price_check(panel, as_of=month)
            flagged_m = set(st_m.index[st_m >= 0.95])
            eligible_m = eligible - flagged_m
        else:
            eligible_m = eligible
        ok = vol30.index.isin(list(eligible_m)) & traded_every_day.to_numpy()
        cand = vol30[ok].sort_values(ascending=False)
        top = cand.head(UNIVERSE_SIZE)
        for rank, (sym, v) in enumerate(top.items(), start=1):
            rows.append({"month": month.date(), "symbol": sym, "rank": rank, "quote_volume_30d": v,
                         "n_candidates": len(cand)})
    return pd.DataFrame(rows)


def run_universe(symbols_df: pd.DataFrame) -> None:
    cand = symbols_df[symbols_df["exclude_reason"] == ""]["symbol"].tolist()
    panel = load_daily_panel(cand)
    end_of_data = panel["date"].max()
    life = life_table(panel, end_of_data)
    # 진단용 전체 기간 요약 비율(실제 월별 유니버스 제외는 build_universe 안에서 date < month 인과 필터로 적용)
    stable = stable_price_check(panel)
    life["stable_share"] = stable
    flagged = life.index[life["stable_share"] >= 0.95].tolist()
    print(f"일봉 자료 끝: {end_of_data.date()}, 전체 기간 요약 기준 가격 스테이블 후보: {flagged}")
    eligible = set(life.index)
    uni = build_universe(panel, life, eligible, causal_stable=True)

    PROC.mkdir(parents=True, exist_ok=True)
    panel.to_csv(PROC / "daily_quote_volume.csv.gz", index=False)
    life.to_csv(OUT / "symbol_life.csv")
    uni.to_csv(OUT / "monthly_universe.csv", index=False)

    union = sorted(uni["symbol"].unique())
    delisted = [s for s in union if not life.loc[s, "active_at_end"]]
    print(f"월별 상위 {UNIVERSE_SIZE}종 합집합: {len(union)}종, 그중 자료 끝 이전에 거래가 끊긴 종목: {len(delisted)}종")
    per_month = uni.groupby("month").agg(n=("symbol", "size"), n_candidates=("n_candidates", "first"))
    print(per_month.iloc[[0, 6, 12, 24, 36, 48, 60, -1]].to_string())


BULK_END_MONTH = "2026-11"  # 월별 파일이 있는 마지막 달. 12월 자료는 미개봉 구간 점검 때 받는다.
MONTHLY_DATASETS = {
    "klines_1h": "data/futures/um/monthly/klines/{s}/1h/",
    "premium_1h": "data/futures/um/monthly/premiumIndexKlines/{s}/1h/",
    "mark_1h": "data/futures/um/monthly/markPriceKlines/{s}/1h/",
    "funding": "data/futures/um/monthly/fundingRate/{s}/",
}
DAILY_DATASETS = {"metrics": "data/futures/um/daily/metrics/{s}/"}


def needed_months() -> dict[str, set[str]]:
    """종목별로 필요한 달: 투자 대상에 든 달 + 바로 앞 달(신호 계산용) + 바로 다음 달(월말 보유분 정리용)."""
    uni = pd.read_csv(OUT / "monthly_universe.csv", parse_dates=["month"])
    need: dict[str, set[str]] = {}
    for sym, g in uni.groupby("symbol"):
        months = set()
        for m in g["month"]:
            for k in (-1, 0, 1):
                ym = (m + pd.DateOffset(months=k)).strftime("%Y-%m")
                if ym <= BULK_END_MONTH:
                    months.add(ym)
        need[sym] = months
    return need


def _month_of(key: str) -> str:
    stem = key.rsplit("/", 1)[-1].removesuffix(".zip")
    parts = stem.split("-")
    return f"{parts[-3]}-{parts[-2]}" if len(parts[-1]) == 2 and len(parts[-3]) == 4 else f"{parts[-2]}-{parts[-1]}"


def plan_bulk() -> dict[str, list[bv.RemoteObject]]:
    need = needed_months()
    plan: dict[str, list[bv.RemoteObject]] = {}
    for name, pat in {**MONTHLY_DATASETS, **DAILY_DATASETS}.items():
        prefixes = {s: pat.format(s=s) for s in need}
        listing = bv.list_many(list(prefixes.values()))
        objs = [o for s, p in prefixes.items() for o in listing[p] if _month_of(o.key) in need[s]]
        plan[name] = objs
        print(f"{name}: 파일 {len(objs):,}개, {sum(o.size for o in objs) / 1e9:.2f} GB", flush=True)
    return plan


def run_bulk() -> None:
    plan = plan_bulk()
    for name, objs in plan.items():
        man = bv.download(objs, label=name)
        man.to_csv(BASE / f"manifest_{name}.csv", index=False)
        print(f"{name} 완료: {len(man):,}개 (새로 받음 {int((man.status == 'downloaded').sum()):,})", flush=True)


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "all"
    if cmd in ("symbols", "all"):
        build_symbol_table()
    sym = pd.read_csv(OUT / "symbols_raw.csv")
    if cmd in ("daily", "all"):
        download_daily_klines(sym[sym["exclude_reason"].fillna("") == ""]["symbol"].tolist())
    if cmd in ("universe", "all"):
        sym["exclude_reason"] = sym["exclude_reason"].fillna("")
        run_universe(sym)
    if cmd == "plan":
        plan_bulk()
    if cmd in ("bulk", "all"):
        run_bulk()


if __name__ == "__main__":
    main(sys.argv)
