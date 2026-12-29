"""크립토 쏠림 팩터 연구 1단계 점검. 수익률은 계산하지 않는다.

    python -m finda_perp.experiments.crypto_crowding_checks metrics_hourly  # 5분 OI 자료를 종목별 1시간 표로 정리
    python -m finda_perp.experiments.crypto_crowding_checks coverage        # 투자 대상 종목·월별 자료 충족률
    python -m finda_perp.experiments.crypto_crowding_checks funding         # 펀딩비 공식 확인(1분 premium 표본)

펀딩비 공식(바이낸스 공개 문서): F = P + clamp(I - P, -0.05%, +0.05%)
  P: 정산 주기 동안 premium index의 시간가중 평균, I: 이자 항(8시간 기준 0.01%)
  => P가 -0.04% ~ +0.06% 사이면 F는 정확히 0.01%가 된다.
"""

from __future__ import annotations

import concurrent.futures as cf
import io
import sys

import numpy as np
import pandas as pd

from finda_perp.data_sources import binance_vision_bulk as bv
from finda_perp.experiments import crypto_crowding_data as cd

RAW = bv.RAW_DIR / "futures/um"
METRICS_HOURLY = cd.PROC / "metrics_hourly"
PERIODS = [("탐색", "2021-04-01", "2024-03-31"), ("확인", "2024-04-01", "2026-10-31"), ("미개봉", "2026-11-01", "2026-12-31")]


def period_of(month: pd.Timestamp) -> str:
    for name, a, b in PERIODS:
        if pd.Timestamp(a) <= month <= pd.Timestamp(b):
            return name
    return "기타"


# ---------------------------------------------------------------- 5분 metrics -> 1시간 표

METRIC_COLS = [
    "sum_open_interest", "sum_open_interest_value", "count_toptrader_long_short_ratio",
    "sum_toptrader_long_short_ratio", "count_long_short_ratio", "sum_taker_long_short_vol_ratio",
]


def _metrics_one(sym: str) -> tuple[str, int, int]:
    files = sorted((RAW / "daily/metrics" / sym).glob("*.zip"))
    frames = []
    for p in files:
        raw = bv.read_zip_csv(p)
        if not raw.strip():
            continue
        frames.append(pd.read_csv(io.BytesIO(raw)))
    if not frames:
        return sym, 0, 0
    df = pd.concat(frames, ignore_index=True)
    df["create_time"] = pd.to_datetime(df["create_time"], utc=True)
    df = df.drop_duplicates("create_time").sort_values("create_time")
    for c in METRIC_COLS:
        df[c] = pd.to_numeric(df.get(c), errors="coerce")
    df["hour"] = df["create_time"].dt.floor("h")
    g = df.groupby("hour")
    # 시간 안의 마지막 관측값과 그 관측 시각을 남긴다. 신호에서 쓸 시차는 나중에 사전등록에서 정한다.
    out = g[METRIC_COLS].last()
    out["last_create_time"] = g["create_time"].max()
    out["n_obs"] = g.size()
    for c in METRIC_COLS:
        out[f"n_{c}"] = g[c].count()
    METRICS_HOURLY.mkdir(parents=True, exist_ok=True)
    out.to_csv(METRICS_HOURLY / f"{sym}.csv.gz")
    return sym, len(files), len(df)


def run_metrics_hourly() -> None:
    syms = sorted(p.name for p in (RAW / "daily/metrics").iterdir() if p.is_dir())
    tot_files = tot_rows = 0
    with cf.ProcessPoolExecutor(8) as ex:
        for i, (sym, nf, nr) in enumerate(ex.map(_metrics_one, syms), start=1):
            tot_files += nf
            tot_rows += nr
            if i % 100 == 0:
                print(f"  {i}/{len(syms)} 종목 정리", flush=True)
    print(f"metrics 정리 완료: {len(syms)}종목, 파일 {tot_files:,}개, 5분 관측 {tot_rows:,}개")


# ---------------------------------------------------------------- 자료 충족률

def _hours_in_files(sym: str, dataset: str) -> pd.Series:
    """월별 1시간봉 개수 (premium·가격·mark)."""
    counts = {}
    for p in (RAW / "monthly" / dataset / sym / "1h").glob("*.zip"):
        k = bv.read_kline_zip(p)
        t = k["open_time"].dt.tz_convert(None)
        for m, n in t.dt.to_period("M").value_counts().items():
            counts[str(m)] = counts.get(str(m), 0) + int(n)
    return pd.Series(counts, dtype=float)


def read_funding(sym: str) -> pd.DataFrame:
    frames = []
    for p in (RAW / "monthly/fundingRate" / sym).glob("*.zip"):
        raw = bv.read_zip_csv(p)
        frames.append(pd.read_csv(io.BytesIO(raw)))
    if not frames:
        return pd.DataFrame(columns=["calc_time", "funding_interval_hours", "last_funding_rate"])
    df = pd.concat(frames, ignore_index=True)
    df["calc_time"] = pd.to_datetime(pd.to_numeric(df["calc_time"]), unit="ms", utc=True)
    return df.drop_duplicates("calc_time").sort_values("calc_time").reset_index(drop=True)


def _coverage_one(args: tuple[str, list[str]]) -> list[dict]:
    sym, months = args
    hours = {ds: _hours_in_files(sym, ds) for ds in ("klines", "premiumIndexKlines", "markPriceKlines")}
    fund = read_funding(sym)
    fund_m = fund["calc_time"].dt.tz_convert(None).dt.to_period("M").astype(str).value_counts() if len(fund) else pd.Series(dtype=float)
    mpath = METRICS_HOURLY / f"{sym}.csv.gz"
    if mpath.exists():
        met = pd.read_csv(mpath, parse_dates=["hour"])
        mm = met["hour"].dt.tz_convert(None).dt.to_period("M").astype(str)
        met_n = met.groupby(mm)[["n_obs", "n_sum_open_interest", "n_count_long_short_ratio",
                                 "n_sum_toptrader_long_short_ratio", "n_sum_taker_long_short_vol_ratio"]].sum()
    else:
        met_n = pd.DataFrame()
    rows = []
    for ym in months:
        days = pd.Period(ym).days_in_month
        h = days * 24
        r = {"symbol": sym, "month": ym,
             "price_1h": hours["klines"].get(ym, 0) / h,
             "premium_1h": hours["premiumIndexKlines"].get(ym, 0) / h,
             "mark_1h": hours["markPriceKlines"].get(ym, 0) / h,
             "funding_events": int(fund_m.get(ym, 0))}
        five = days * 288
        if ym in met_n.index:
            r["metrics_rows"] = met_n.loc[ym, "n_obs"] / five
            r["oi"] = met_n.loc[ym, "n_sum_open_interest"] / five
            r["acct_ratio"] = met_n.loc[ym, "n_count_long_short_ratio"] / five
            r["top_pos_ratio"] = met_n.loc[ym, "n_sum_toptrader_long_short_ratio"] / five
            r["taker_ratio"] = met_n.loc[ym, "n_sum_taker_long_short_vol_ratio"] / five
        else:
            r.update(metrics_rows=0.0, oi=0.0, acct_ratio=0.0, top_pos_ratio=0.0, taker_ratio=0.0)
        rows.append(r)
    return rows


def run_coverage() -> None:
    uni = pd.read_csv(cd.OUT / "monthly_universe.csv", parse_dates=["month"])
    uni = uni[uni["month"].dt.strftime("%Y-%m") <= cd.BULK_END_MONTH]
    jobs = [(s, sorted(g["month"].dt.strftime("%Y-%m"))) for s, g in uni.groupby("symbol")]
    rows: list[dict] = []
    with cf.ProcessPoolExecutor(8) as ex:
        for r in ex.map(_coverage_one, jobs):
            rows.extend(r)
    cov = pd.DataFrame(rows)
    cov["month_ts"] = pd.to_datetime(cov["month"])
    cov["period"] = cov["month_ts"].map(period_of)
    cov.drop(columns="month_ts").to_csv(cd.OUT / "coverage_symbol_month.csv", index=False)

    cols = ["price_1h", "premium_1h", "mark_1h", "oi", "acct_ratio", "top_pos_ratio", "taker_ratio"]
    good = cov[cols].ge(0.90)
    good["funding"] = cov["funding_events"] > 0
    good[["month", "period"]] = cov[["month", "period"]]
    by_month = good.groupby("month")[cols + ["funding"]].mean()
    by_month.to_csv(cd.OUT / "coverage_by_month.csv")
    by_period = good.groupby("period")[cols + ["funding"]].mean().reindex(["탐색", "확인", "미개봉"])
    print("투자 대상 종목·월 중 자료가 90% 이상 있는 비율")
    print(by_period.round(3).to_string())
    print("\n연도별")
    print(good.assign(year=good["month"].str[:4]).groupby("year")[cols + ["funding"]].mean().round(3).to_string())


# ---------------------------------------------------------------- 펀딩비 공식 확인

SAMPLE_MONTHS = ["2021-09", "2023-03", "2024-09", "2026-03"]
SAMPLE_RANKS = list(range(1, 6)) + list(range(46, 51)) + list(range(96, 101))


def funding_sample() -> pd.DataFrame:
    """월마다 거래대금 순위 1~5, 46~50, 96~100위 종목을 고른다(대형·중형·소형)."""
    uni = pd.read_csv(cd.OUT / "monthly_universe.csv", parse_dates=["month"])
    rows = []
    for ym in SAMPLE_MONTHS:
        u = uni[uni["month"].dt.strftime("%Y-%m") == ym]
        ranks = [r for r in SAMPLE_RANKS if r <= u["rank"].max()]
        rows.append(u[u["rank"].isin(ranks)][["month", "symbol", "rank"]])
    s = pd.concat(rows, ignore_index=True)
    s["ym"] = s["month"].dt.strftime("%Y-%m")
    return s


def download_premium_1m(sample: pd.DataFrame) -> None:
    prefixes = {f"data/futures/um/monthly/premiumIndexKlines/{r.symbol}/1m/": r for r in sample.itertuples()}
    listing = bv.list_many(list(prefixes))
    objs = [o for p, r in prefixes.items() for o in listing[p] if cd._month_of(o.key) == r.ym]
    man = bv.download(objs, label="premium_1m")
    man.to_csv(cd.BASE / "manifest_premium_1m_sample.csv", index=False)
    print(f"1분 premium 표본 {len(man)}개 파일")


def _check_symbol_month(sym: str, ym: str) -> pd.DataFrame:
    p = RAW / f"monthly/premiumIndexKlines/{sym}/1m/{sym}-1m-{ym}.zip"
    if not p.exists():
        return pd.DataFrame()
    k = bv.read_kline_zip(p).set_index("open_time").sort_index()
    prem = pd.to_numeric(k["close"])
    fund = read_funding(sym)
    fund = fund[fund["calc_time"].dt.tz_convert(None).dt.to_period("M").astype(str) == ym]
    rows = []
    for f in fund.itertuples():
        hrs = float(f.funding_interval_hours)
        # 정산 시각(ms 단위 오차 제거) 기준 직전 정산 주기의 1분 premium
        end = f.calc_time.floor("min")
        start = end - pd.Timedelta(hours=hrs)
        if start < prem.index[0]:
            continue
        w = prem.loc[start: end - pd.Timedelta(minutes=1)]
        n = len(w)
        if n < 0.95 * hrs * 60:
            continue
        lin = np.arange(1, n + 1, dtype=float)
        rows.append({
            "symbol": sym, "month": ym, "calc_time": f.calc_time, "interval_h": hrs,
            "actual": float(f.last_funding_rate),
            "p_equal": float(w.mean()), "p_linear": float(np.average(w.to_numpy(), weights=lin)),
        })
    return pd.DataFrame(rows)


def predicted(p: pd.Series, interval_h: pd.Series, scale_interest: bool, scale_clamp: bool) -> pd.Series:
    i = 0.0001 * (interval_h / 8.0 if scale_interest else 1.0)
    c = 0.0005 * (interval_h / 8.0 if scale_clamp else 1.0)
    return p + (i - p).clip(-c, c)


def run_funding_check() -> None:
    sample = funding_sample()
    download_premium_1m(sample)
    res = pd.concat([_check_symbol_month(r.symbol, r.ym) for r in sample.itertuples()], ignore_index=True)
    tol = 1e-6  # 0.0001%p
    out = []
    for weight in ("p_equal", "p_linear"):
        for si in (False, True):
            for sc in (False, True):
                pred = predicted(res[weight], res["interval_h"], si, sc)
                err = (pred - res["actual"]).abs()
                out.append({"평균방식": weight, "이자항_주기비례": si, "clamp_주기비례": sc,
                            "일치율(오차<0.0001%p)": (err < tol).mean(), "오차_중앙값": err.median(),
                            "상관": np.corrcoef(pred, res["actual"])[0, 1]})
    table = pd.DataFrame(out).sort_values("일치율(오차<0.0001%p)", ascending=False)
    res.to_csv(cd.OUT / "funding_formula_sample.csv", index=False)
    table.to_csv(cd.OUT / "funding_formula_fit.csv", index=False)
    print(f"표본: {res['symbol'].nunique()}종목, 정산 {len(res):,}건, 주기 분포 {res['interval_h'].value_counts().to_dict()}")
    print(table.round(6).to_string(index=False))

    best = table.iloc[0]
    p = res[best["평균방식"]]
    pred = predicted(p, res["interval_h"], bool(best["이자항_주기비례"]), bool(best["clamp_주기비례"]))
    i = 0.0001 * res["interval_h"] / 8.0
    res["zone"] = np.where((i - p).abs() < 0.0005, "기본값 구간", "구간 밖")
    res["abs_err"] = (pred - res["actual"]).abs()
    # 1분 자료는 실제 계산(5초 간격)보다 거칠어서 구간 밖에서는 작은 근사 오차가 남는다. 절대오차 기준으로 본다.
    for t, name in ((1e-6, "<0.0001%p"), (2e-5, "<0.002%p"), (5e-5, "<0.005%p")):
        res[name] = res["abs_err"] < t
    cols = ["<0.0001%p", "<0.002%p", "<0.005%p"]
    print("\n구간·월·주기별 일치율(절대오차 기준)")
    summary = res.groupby(["zone", "month", "interval_h"])[cols].mean().round(3)
    summary["건수"] = res.groupby(["zone", "month", "interval_h"]).size()
    print(summary.to_string())
    summary.to_csv(cd.OUT / "funding_formula_by_zone.csv")
    print("\n전체:", res[cols].mean().round(3).to_dict())


def run_default_share() -> None:
    """모든 투자 대상 종목·월에서 펀딩비가 기본값(이자 항)과 정확히 같은 정산의 비율."""
    uni = pd.read_csv(cd.OUT / "monthly_universe.csv", parse_dates=["month"])
    uni["ym"] = uni["month"].dt.strftime("%Y-%m")
    rows = []
    for sym, g in uni.groupby("symbol"):
        f = read_funding(sym)
        if f.empty:
            continue
        f["ym"] = f["calc_time"].dt.tz_convert(None).dt.to_period("M").astype(str)
        f = f[f["ym"].isin(set(g["ym"]))]
        rows.append(f.assign(symbol=sym))
    f = pd.concat(rows, ignore_index=True)
    h = f["funding_interval_hours"].astype(float)
    f["is_default"] = (f["last_funding_rate"].astype(float) - 0.0001 * h / 8.0).abs() < 1e-9
    f["is_default_unscaled"] = (f["last_funding_rate"].astype(float) - 0.0001).abs() < 1e-9
    f["period"] = pd.to_datetime(f["ym"]).map(period_of)
    print("투자 대상 종목의 정산 중 펀딩비가 정확히 기본값인 비율")
    print(f.groupby(["period", "funding_interval_hours"])[["is_default", "is_default_unscaled"]]
          .agg(["mean", "size"]).round(3).to_string())
    f.groupby(["period", "funding_interval_hours"])[["is_default", "is_default_unscaled"]].mean().to_csv(
        cd.OUT / "funding_default_share.csv")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    {"metrics_hourly": run_metrics_hourly, "coverage": run_coverage,
     "funding": run_funding_check, "default_share": run_default_share}[cmd]()


if __name__ == "__main__":
    main(sys.argv)
