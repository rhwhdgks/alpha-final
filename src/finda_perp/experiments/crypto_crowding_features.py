"""코인별 시간 자료를 '매일 00:00 UTC 결정 시각' 기준의 하루 표로 정리한다.

한 줄 = (코인, 결정 시각 T). 열의 뜻과 시각 규칙:
- 결정에 쓰는 값(T 이전 자료만):
    n_bars_24h       [T-24h, T) 사이 가격 1시간봉 개수
    sigma_24h        같은 구간 1시간 종가 수익률의 표준편차
    premium_72h      [T-72h, T) 사이 premium 1시간봉 종가 평균, n_premium_72h 는 봉 개수
    oi_now, oi_3d    metrics 1시간 묶음 중 T-2h 묶음(22:00~22:59)과 T-3일-2h 묶음의 마지막 OI(계약 수량)
    acct_72h         T-2h 묶음까지 72개 묶음의 ln(전체 계정 롱숏 비율) 평균, n_acct_72h 는 개수
    close_T          T에 끝나는 1시간봉(23:00~24:00) 종가 — 해석용 단순 팩터(모멘텀·반전)에만 사용
    taker_imb_24h/72h  [T-24h,T)·[T-72h,T) 테이커 매수 불균형 (2 x 테이커 매수 거래대금 - 거래대금) / 거래대금
    qv_30d           [T-30일, T) 거래대금 합 — 해석용 규모 팩터
    funding_7d       (T-7일, T] 정산 펀딩비 합 — 해석용 캐리 팩터
- 체결과 손익에 쓰는 값(T 이후 자료, 신호에는 쓰지 않음):
    vwap_exec        [T, T+1h) 봉 VWAP(없으면 직전 봉 값을 이어 씀 -> 보유분 평가·폐지 정리 전용)
    qv_exec          같은 봉 거래대금(없으면 직전 봉 값 -> 폐지 정리 충격비용 계산 전용)
    has_exec_bar     [T, T+1h) 체결 봉이 실제로 있었는지(False면 신규 주문·리밸런싱 차단)
    tradable         [T-24h, T+1h) 안에 봉이 하나라도 있는지. 없으면 보유분을 마지막 관측가로 정리
    fund_factor      (T, T+1일] 정산들의 sum(펀딩비 x 정산 mark / vwap_exec). 롱 비중 w의 펀딩 손익 = -w x fund_factor
    mark_hi_25h/lo   [T, T+1일+1h) mark 1시간봉 최고·최저(원장의 보수적 청산 점검용, 신호에는 쓰지 않음)
"""

from __future__ import annotations

import concurrent.futures as cf
import io
import sys

import numpy as np
import pandas as pd

from finda_perp.data_sources import binance_vision_bulk as bv
from finda_perp.experiments import crypto_crowding_checks as cc
from finda_perp.experiments import crypto_crowding_data as cd

RAW = bv.RAW_DIR / "futures/um/monthly"
FEATURES = cd.PROC / "daily_features.csv.gz"
H = pd.Timedelta(hours=1)
D = pd.Timedelta(days=1)


def _hourly(sym: str, dataset: str, cols: list[str]) -> pd.DataFrame:
    frames = []
    for p in sorted((RAW / dataset / sym / "1h").glob("*.zip")):
        k = bv.read_kline_zip(p)
        frames.append(k[["open_time"] + cols])
    if not frames:
        return pd.DataFrame(columns=cols, index=pd.DatetimeIndex([], tz="UTC", name="open_time"))
    df = pd.concat(frames).drop_duplicates("open_time", keep="last").set_index("open_time").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def build_symbol(sym: str) -> pd.DataFrame:
    px = _hourly(sym, "klines", ["high", "low", "close", "volume", "quote_volume", "taker_buy_quote_volume"])
    if px.empty:
        return pd.DataFrame()
    px = px[px["volume"] > 0]
    prem = _hourly(sym, "premiumIndexKlines", ["close"])["close"].rename("premium")
    mark = _hourly(sym, "markPriceKlines", ["high", "low", "close"])
    mpath = cc.METRICS_HOURLY / f"{sym}.csv.gz"
    met = None
    if mpath.exists():
        met = pd.read_csv(mpath)
        met["hour"] = pd.to_datetime(met["hour"], utc=True)
        met = met.set_index("hour")
    out = daily_from_hourly(px, prem, mark, met, cc.read_funding(sym))
    out["symbol"] = sym
    return out.reset_index()


def daily_from_hourly(px: pd.DataFrame, prem: pd.Series, mark: pd.Series, met: pd.DataFrame | None,
                      fund: pd.DataFrame) -> pd.DataFrame:
    """시간 자료 -> 하루 표. 자료를 읽지 않는 순수 계산이라 테스트로 시각 규칙을 확인할 수 있다."""
    # 연속된 1시간 축
    idx = pd.date_range(px.index.min().floor("D"), px.index.max().ceil("D"), freq="h", tz="UTC")
    close = px["close"].reindex(idx)
    vwap = (px["quote_volume"] / px["volume"]).reindex(idx)
    qv = px["quote_volume"].reindex(idx)
    has_bar = close.notna()
    ret = close / close.shift(1) - 1.0  # 직전 봉이 비면 NaN
    premium = prem.reindex(idx)

    # 결정 시각 T 목록 (매일 00:00)
    T = pd.date_range(idx[0].ceil("D"), idx[-1].floor("D"), freq="D", tz="UTC")
    out = pd.DataFrame(index=T)
    out.index.name = "T"

    # rolling(window) 값은 그 봉을 '포함'한 과거 window 개. T 직전 봉(T-1h)까지 포함하도록 T-1h에서 읽는다.
    roll_bars = has_bar.astype(float).rolling(24, min_periods=1).sum()
    roll_sigma = ret.rolling(24, min_periods=12).std()
    roll_prem = premium.rolling(72, min_periods=1).mean()
    roll_prem_n = premium.notna().astype(float).rolling(72, min_periods=1).sum()
    roll_qv30 = qv.fillna(0.0).rolling(24 * 30, min_periods=1).sum()
    prev = T - H
    out["n_bars_24h"] = roll_bars.reindex(prev).to_numpy()
    out["sigma_24h"] = roll_sigma.reindex(prev).to_numpy()
    out["premium_72h"] = roll_prem.reindex(prev).to_numpy()
    out["n_premium_72h"] = roll_prem_n.reindex(prev).to_numpy()
    out["close_T"] = close.reindex(prev).to_numpy()  # T에 끝나는 봉의 종가
    # 테이커 매수 불균형 = (2 x 테이커 매수 거래대금 - 전체 거래대금) / 전체 거래대금, 직전 24·72시간
    tb = px["taker_buy_quote_volume"].reindex(idx).fillna(0.0)
    q0 = qv.fillna(0.0)
    for hrs in (24, 72):
        num = (2.0 * tb - q0).rolling(hrs, min_periods=1).sum()
        den = q0.rolling(hrs, min_periods=1).sum()
        out[f"taker_imb_{hrs}h"] = (num / den.where(den > 0)).reindex(prev).to_numpy()
    out["qv_30d"] = roll_qv30.reindex(prev).to_numpy()

    # 체결 봉 [T, T+1h)
    out["has_exec_bar"] = has_bar.reindex(T).fillna(False).to_numpy()
    out["vwap_exec"] = vwap.ffill().reindex(T).to_numpy()
    out["qv_exec"] = qv.ffill().reindex(T).to_numpy()
    any_bar = has_bar.astype(float).rolling(25, min_periods=1).sum()  # [T-24h, T+1h) = T 봉 포함 과거 25개
    out["tradable"] = (any_bar.reindex(T).fillna(0.0) > 0).to_numpy()

    # 청산 점검용: [T, T+1일+1h) 25개 봉의 mark 최고·최저(없으면 가격 봉 최고·최저)
    mk = mark.reindex(idx) if len(mark) else pd.DataFrame(index=idx, columns=["high", "low", "close"], dtype=float)
    hi = mk["high"].where(mk["high"].notna(), px["high"].reindex(idx))
    lo = mk["low"].where(mk["low"].notna(), px["low"].reindex(idx))
    # rolling(25)은 그 봉 포함 과거 25개 -> T+24h 봉에서 읽으면 [T, T+25h)
    out["mark_hi_25h"] = hi.rolling(25, min_periods=1).max().reindex(T + 24 * H).to_numpy()
    out["mark_lo_25h"] = lo.rolling(25, min_periods=1).min().reindex(T + 24 * H).to_numpy()

    # metrics (1시간 묶음, 한 시간 늦게: T-2h 묶음)
    if met is not None and len(met):
        met = met.reindex(idx)
        oi = met["sum_open_interest"].where(met["sum_open_interest"] > 0)
        acct = np.log(met["count_long_short_ratio"].where(met["count_long_short_ratio"] > 0))
        lag = T - 2 * H
        out["oi_now"] = oi.reindex(lag).to_numpy()
        out["oi_3d"] = oi.reindex(lag - 3 * D).to_numpy()
        out["acct_72h"] = acct.rolling(72, min_periods=1).mean().reindex(lag).to_numpy()
        out["n_acct_72h"] = acct.notna().astype(float).rolling(72, min_periods=1).sum().reindex(lag).to_numpy()
    else:
        out[["oi_now", "oi_3d", "acct_72h"]] = np.nan
        out["n_acct_72h"] = 0.0

    # 펀딩 정산
    if len(fund):
        st = fund["calc_time"].dt.floor("min")
        rate = fund["last_funding_rate"].astype(float).to_numpy()
        # 정산 mark: 정산 직전 1시간 mark 봉 종가, 없으면 같은 봉 가격 종가
        bar = st - H
        m = (mark["close"] if len(mark) else pd.Series(dtype=float)).reindex(bar).to_numpy(dtype=float)
        c = close.reindex(bar).to_numpy(dtype=float)
        mk = np.where(np.isfinite(m), m, c)
        f = pd.DataFrame({"st": st.reset_index(drop=True), "rate": rate, "mark": mk})
        # (T, T+1일]에 속하는 T: 정산 시각이 정확히 00:00이면 전날 T, 아니면 그날 T
        f["T"] = (f["st"] - pd.Timedelta(microseconds=1)).dt.floor("D")
        vw = out["vwap_exec"]
        f["entry"] = vw.reindex(pd.DatetimeIndex(f["T"])).to_numpy(dtype=float)
        f["ff"] = f["rate"] * f["mark"] / f["entry"]
        f = f.sort_values("st")
        ff = f.groupby("T")["ff"].sum(min_count=1)
        out["fund_factor"] = ff.reindex(T).fillna(0.0).to_numpy()
        # 하루 중 정산 순서별 누적 펀딩 극값(오전 지급이 오후 수취에 가려지지 않도록 청산 점검에 사용)
        f_fin = f.assign(ff0=f["ff"].where(np.isfinite(f["ff"]), 0.0))
        f_fin["cum"] = f_fin.groupby("T")["ff0"].cumsum()
        out["fund_cum_max"] = f_fin.groupby("T")["cum"].max().clip(lower=0.0).reindex(T).fillna(0.0).to_numpy()
        out["fund_cum_min"] = f_fin.groupby("T")["cum"].min().clip(upper=0.0).reindex(T).fillna(0.0).to_numpy()
        out["n_fund_missing_mark"] = f.assign(miss=~np.isfinite(f["ff"])).groupby("T")["miss"].sum().reindex(T).fillna(0).to_numpy()
        # 해석용 캐리: (T-7일, T] 정산 합
        rs = pd.Series(rate, index=pd.DatetimeIndex(st))
        cs = rs.groupby(level=0).sum().sort_index().cumsum()
        def cum_at(ts):
            pos = cs.index.searchsorted(ts, side="right") - 1
            v = np.where(pos >= 0, cs.to_numpy()[np.clip(pos, 0, None)], 0.0)
            return v
        out["funding_7d"] = cum_at(T) - cum_at(T - 7 * D)
    else:
        out["fund_factor"] = 0.0
        out["fund_cum_max"] = 0.0
        out["fund_cum_min"] = 0.0
        out["n_fund_missing_mark"] = 0
        out["funding_7d"] = np.nan

    return out


def run_build() -> None:
    syms = sorted(pd.read_csv(cd.OUT / "monthly_universe.csv")["symbol"].unique())
    frames = []
    with cf.ProcessPoolExecutor(8) as ex:
        for i, df in enumerate(ex.map(build_symbol, syms), start=1):
            if len(df):
                frames.append(df)
            if i % 100 == 0:
                print(f"  {i}/{len(syms)} 코인", flush=True)
    feat = pd.concat(frames, ignore_index=True)
    feat.to_csv(FEATURES, index=False)
    print(f"하루 표: {len(feat):,}줄, 코인 {feat['symbol'].nunique()}개, 기간 {feat['T'].min()} ~ {feat['T'].max()}")


def load_features() -> pd.DataFrame:
    df = pd.read_csv(FEATURES)
    df["T"] = pd.to_datetime(df["T"], utc=True)
    return df


if __name__ == "__main__":
    run_build()
