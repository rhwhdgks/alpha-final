"""크립토 쏠림 롱숏(메인 신호) 백테스트. 규칙은 docs/crypto_crowding/preregistration_main_signal.md 를 따른다.

    python -m finda_perp.experiments.crypto_crowding_backtest explore   # 탐색 구간 12개 조합 + 하나 고르기

확인 구간은 탐색 결과(선택 파일)가 기록된 뒤에만 계산할 수 있다.

하루 d(결정 시각 T_d = 그날 00:00 UTC)의 순서:
  1) T_d 이전 자료로 신호 -> 그날 새 포트폴리오 p_d (롱 +0.5, 숏 -0.5)
  2) 목표 비중 w_d = 최근 H일 p 의 평균, 거래 불가 코인은 0
  3) 체결: [T_d, T_d+1h) VWAP. 체결 금액 = |w_d - 보유 중 가격 변화로 바뀐 직전 비중|
  4) 손익: w_d x (VWAP_{d+1}/VWAP_d - 1) - w_d x fund_factor_d - 수수료 - 시장 충격
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from finda_perp.experiments import crypto_crowding_data as cd
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features

OUT = cd.ROOT / "results/runs/crypto_crowding/main_signal"
SELECTION_FILE = OUT / "explore_selection.json"
MIN_BARS_72H = 60  # 72시간 평균을 낼 때 필요한 최소 관측 수(재료가 '있다'의 기준)


# ---------------------------------------------------------------- 자료 -> 하루 패널

def build_panels(feat: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, pd.DataFrame]:
    """[start, end + 1일] 구간의 코인 x 날짜 패널. end 다음 날은 마지막 날 손익의 청산 가격에만 쓴다."""
    last = end.floor("D") + pd.Timedelta(days=1)
    f = feat[(feat["T"] >= start - pd.Timedelta(days=10)) & (feat["T"] <= last)]
    days = pd.date_range(start.floor("D"), last, freq="D", tz="UTC")

    def wide(col: str) -> pd.DataFrame:
        return f.pivot(index="T", columns="symbol", values=col).reindex(days)

    pan = {c: wide(c) for c in [
        "n_bars_24h", "sigma_24h", "premium_72h", "n_premium_72h", "oi_now", "oi_3d", "acct_72h", "n_acct_72h",
        "vwap_exec", "qv_exec", "fund_factor", "close_T", "qv_30d", "funding_7d", "taker_imb_24h", "taker_imb_72h",
        "mark_hi_25h", "mark_lo_25h",
    ]}
    # 폐지·중단 후에는 마지막 가격·거래대금을 이어 쓴다(보유분 평가·폐지 정리용). 상장 전은 NaN 그대로.
    pan["vwap_exec"] = f.pivot(index="T", columns="symbol", values="vwap_exec").reindex(
        days.union(f["T"].unique())).sort_index().ffill().reindex(days)
    pan["qv_exec"] = f.pivot(index="T", columns="symbol", values="qv_exec").reindex(
        days.union(f["T"].unique())).sort_index().ffill().reindex(days)
    pan["tradable"] = wide("tradable").fillna(False).astype(bool)
    if "has_exec_bar" in f.columns:
        pan["has_exec_bar"] = wide("has_exec_bar").fillna(False).astype(bool)
    else:
        pan["has_exec_bar"] = pan["tradable"].copy()
    pan["fund_factor"] = pan["fund_factor"].fillna(0.0)
    if "fund_cum_max" in f.columns:
        pan["fund_cum_max"] = wide("fund_cum_max").fillna(0.0)
    if "fund_cum_min" in f.columns:
        pan["fund_cum_min"] = wide("fund_cum_min").fillna(0.0)

    uni = pd.read_csv(cd.OUT / "monthly_universe.csv")
    uni["month"] = pd.to_datetime(uni["month"]).dt.tz_localize("UTC")
    member = pd.DataFrame(False, index=days, columns=pan["vwap_exec"].columns)
    month_of_day = days.to_period("M").to_timestamp().tz_localize("UTC")
    for m, g in uni.groupby("month"):
        rows = month_of_day == m
        cols = [c for c in g["symbol"] if c in member.columns]
        member.loc[rows, cols] = True
    pan["member"] = member
    return pan


def signals(pan: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """신호 4가지. 클수록 롱 쪽으로 쏠림. 적격이 아닌 칸은 NaN."""
    base = pan["member"] & (pan["n_bars_24h"] >= P.MIN_HOURLY_BARS_24H)
    prem = pan["premium_72h"].where(pan["n_premium_72h"] >= MIN_BARS_72H)
    oig = np.log(pan["oi_now"]) - np.log(pan["oi_3d"])
    acct = pan["acct_72h"].where(pan["n_acct_72h"] >= MIN_BARS_72H)
    out = {
        "premium": prem.where(base),
        "oi_growth": oig.where(base),
        "acct_ratio": acct.where(base),
    }
    allthree = out["premium"].notna() & out["oi_growth"].notna() & out["acct_ratio"].notna()
    ranks = [out[k].where(allthree).rank(axis=1, pct=True) for k in ("premium", "oi_growth", "acct_ratio")]
    out["combined"] = ((ranks[0] + ranks[1] + ranks[2]) / 3.0).where(allthree)
    return out


def daily_portfolios(sig: pd.DataFrame) -> pd.DataFrame:
    """매일 상위 20% 숏(-0.5), 하위 20% 롱(+0.5), 같은 금액. 적격 종목이 30개 미만이면 0."""
    w = pd.DataFrame(0.0, index=sig.index, columns=sig.columns)
    for t, row in sig.iterrows():
        s = row.dropna()
        n = len(s)
        if n < P.MIN_CROSS_SECTION:
            continue
        k = max(1, int(np.floor(n * P.QUANTILE)))
        # 동점은 종목 코드 순서로 고정(재현성)
        order = s.sort_index(kind="mergesort").sort_values(kind="mergesort")
        w.loc[t, order.index[:k]] = 0.5 / k
        w.loc[t, order.index[-k:]] = -0.5 / k
    return w


def target_weights(p: pd.DataFrame, holding_days: int, tradable: pd.DataFrame) -> pd.DataFrame:
    """최근 H일 포트폴리오의 평균. 시작 전 날짜는 빈 포트폴리오로 본다. 거래 불가 코인은 0."""
    w = p.rolling(holding_days, min_periods=1).sum() / holding_days
    return w.where(tradable.reindex_like(w).fillna(False), 0.0)


# ---------------------------------------------------------------- 손익

def strategy_arrays(w: pd.DataFrame, pan: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    """손익 계산에 쓰는 날짜 x 코인 배열: 다음 체결가까지 수익률 R, 변동성 S, 체결 봉 거래대금 Q, 펀딩 F."""
    days, cols = w.index, w.columns
    px = pan["vwap_exec"].reindex(index=pan["vwap_exec"].index, columns=cols)
    r = (px.shift(-1).reindex(days) / px.reindex(days) - 1.0).fillna(0.0)
    sigma_full = pan["sigma_24h"].reindex(columns=cols)
    sigma = sigma_full.reindex(index=days).fillna(P.SIGMA_FALLBACK)
    qv_full = pan["qv_exec"].reindex(columns=cols)
    qv30_full = pan["qv_30d"].reindex(columns=cols) / (24 * 30)
    qv_full = qv_full.where(qv_full > 0).fillna(qv30_full)
    qv = qv_full.reindex(index=days)
    qv_causal = qv30_full.reindex(index=days)
    ff = pan["fund_factor"].reindex(index=days, columns=cols).fillna(0.0)
    ff_arr = ff.to_numpy(dtype=float)
    if "fund_cum_max" in pan:
        f_cum_max = pan["fund_cum_max"].reindex(index=days, columns=cols).fillna(0.0).to_numpy(dtype=float)
        f_cum_max = np.maximum(f_cum_max, np.maximum(ff_arr, 0.0))
    else:
        f_cum_max = np.maximum(ff_arr, 0.0)
    if "fund_cum_min" in pan:
        f_cum_min = pan["fund_cum_min"].reindex(index=days, columns=cols).fillna(0.0).to_numpy(dtype=float)
        f_cum_min = np.minimum(f_cum_min, np.minimum(ff_arr, 0.0))
    else:
        f_cum_min = np.minimum(ff_arr, 0.0)
    if "tradable" in pan:
        trad = pan["tradable"].reindex(index=days, columns=cols).fillna(False).to_numpy(dtype=bool)
    else:
        trad = np.ones((len(days), len(cols)), dtype=bool)
    if "has_exec_bar" in pan:
        has_exec = pan["has_exec_bar"].reindex(index=days, columns=cols).fillna(False).to_numpy(dtype=bool)
    else:
        has_exec = trad.copy()
    next_day = days[-1] + pd.Timedelta(days=1) if len(days) else None
    if next_day is not None and next_day in sigma_full.index:
        s_end = sigma_full.loc[next_day].fillna(sigma.iloc[-1]).fillna(P.SIGMA_FALLBACK).to_numpy(dtype=float)
    elif len(days):
        s_end = sigma.iloc[-1].to_numpy(dtype=float)
    else:
        s_end = np.zeros(len(cols), dtype=float)
    if next_day is not None and next_day in qv_full.index:
        q_end = qv_full.loc[next_day].fillna(qv.iloc[-1]).to_numpy(dtype=float)
    elif len(days):
        q_end = qv.iloc[-1].to_numpy(dtype=float)
    else:
        q_end = np.zeros(len(cols), dtype=float)
    return {
        "W": w.to_numpy(dtype=float), "R": r.to_numpy(dtype=float), "S": sigma.to_numpy(dtype=float),
        "Q": qv.to_numpy(dtype=float), "Q_causal": qv_causal.to_numpy(dtype=float),
        "F": ff_arr, "F_cum_max": f_cum_max, "F_cum_min": f_cum_min,
        "trad": trad, "has_exec": has_exec, "S_end": s_end, "Q_end": q_end,
    }


def drifted(w_prev: np.ndarray, r_prev: np.ndarray, nav_ret_prev: float | None = None) -> np.ndarray:
    """전일 실제 체결 수량이 가격·펀딩·비용을 반영한 현재 순자산에서 차지하는 거래 전 비중."""
    denom = 1.0 + (float(np.dot(w_prev, r_prev)) if nav_ret_prev is None else float(nav_ret_prev))
    if denom <= 0.0:
        return np.zeros_like(w_prev, dtype=float)
    return w_prev * (1.0 + r_prev) / denom


def apply_exec_rules(w_pre: np.ndarray, w_target: np.ndarray, trad_i: np.ndarray,
                     has_exec_i: np.ndarray) -> np.ndarray:
    """거래 가능·체결봉 유무 규칙:
    - tradable=False(폐지·24h 중단): 보유분은 마지막 관측가로 전량 정리(0), 신규 진입 불가.
    - tradable=True, has_exec_bar=False(체결봉 누락): 신규 주문·리밸런싱 차단, 기존 수량(w_pre) 유지.
    - tradable=True, has_exec_bar=True: 목표 비중으로 체결.
    """
    return np.where(~trad_i, 0.0, np.where(has_exec_i, w_target, w_pre))


def terminal_close_costs(wi: np.ndarray, r_last: np.ndarray, s_end: np.ndarray, q_end: np.ndarray,
                         nav_start: float, fee_side: float) -> tuple[float, float, float, float]:
    """마지막 날 다음 체결가(T_last+1일)에서 전량 청산할 때의 (회전율, 수수료, 충격비용, 최대 참여율)."""
    if nav_start <= 0.0:
        return 0.0, 0.0, 0.0, np.nan
    close_w = np.abs(wi) * np.maximum(1.0 + r_last, 0.0)
    close_usd = close_w * nav_start
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(close_usd > 0.0, close_usd / q_end, 0.0)
    part = np.where(np.isfinite(part) & (part > 0.0), part, 0.0)
    close_fee = float(close_w.sum() * fee_side)
    close_impact = float(np.sum(close_w * P.IMPACT_HALF * P.IMPACT_Y * s_end * np.sqrt(part)))
    traded = close_usd > 1.0
    close_part_max = float(np.max(part[traded])) if traded.any() else np.nan
    return float(close_w.sum()), close_fee, close_impact, close_part_max


def day_step(w_pre: np.ndarray, wi: np.ndarray, Ri: np.ndarray, Si: np.ndarray, Qi: np.ndarray, Fi: np.ndarray,
             nav: float, fee_side: float) -> dict:
    """하루 손익 구성(순자산 대비 비율). 비용은 체결 금액 = |목표 비중 - 바뀐 비중| x nav 로 계산한다."""
    trade = np.abs(wi - w_pre)
    trade_usd = trade * nav
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(trade_usd > 0, trade_usd / Qi, 0.0)
    part = np.where(np.isfinite(part) & (part > 0.0), part, 0.0)
    fee = float(trade.sum() * fee_side)
    impact = float(np.sum(trade * P.IMPACT_HALF * P.IMPACT_Y * Si * np.sqrt(part)))
    price = float(np.dot(wi, Ri))
    funding = float(-np.dot(wi, Fi))
    traded_mask = trade_usd > 1.0
    return {
        "net": price + funding - fee - impact, "price": price, "funding": funding, "fee": fee, "impact": impact,
        "turnover": float(trade.sum()), "gross": float(np.abs(wi).sum()),
        "n_long": int((wi > 0).sum()), "n_short": int((wi < 0).sum()),
        "part_median": float(np.median(part[traded_mask])) if traded_mask.any() else np.nan,
        "part_max": float(np.max(part[traded_mask])) if traded_mask.any() else np.nan,
    }


def simulate(w: pd.DataFrame, pan: dict[str, pd.DataFrame], fee_side: float, aum: float = P.AUM_USD,
             close_at_end: bool = True, return_weights: bool = False):
    """목표 비중 w(날짜 x 코인)로 하루 손익을 계산한다. w의 마지막 날 다음 날 가격이 pan에 있어야 한다."""
    a = strategy_arrays(w, pan)
    rows = []
    exec_w = np.zeros_like(a["W"])
    nav = float(aum)
    w_prev = np.zeros(w.shape[1])
    r_prev = np.zeros(w.shape[1])
    net_prev = 0.0
    last_i = len(w) - 1
    for i, t in enumerate(w.index):
        if nav <= 0.0:
            wi = np.zeros(w.shape[1])
            d = day_step(wi, wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], 0.0, fee_side)
            d["close_fee"] = 0.0
            d["close_impact"] = 0.0
            d["close_part_max"] = np.nan
            rows.append({"T": t, **d, "nav_start": 0.0})
            w_prev, r_prev, net_prev = wi, np.zeros(w.shape[1]), 0.0
            continue
        w_pre = drifted(w_prev, r_prev, net_prev)
        wi = apply_exec_rules(w_pre, a["W"][i], a["trad"][i], a["has_exec"][i])
        exec_w[i] = wi
        d = day_step(w_pre, wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], nav, fee_side)
        if close_at_end and i == last_i:
            c_turn, c_fee, c_imp, c_pmax = terminal_close_costs(wi, a["R"][i], a["S_end"], a["Q_end"], nav, fee_side)
            d["fee"] += c_fee
            d["impact"] += c_imp
            d["turnover"] += c_turn
            d["net"] -= c_fee + c_imp
            d["close_fee"] = c_fee
            d["close_impact"] = c_imp
            d["close_part_max"] = c_pmax
        else:
            d["close_fee"] = 0.0
            d["close_impact"] = 0.0
            d["close_part_max"] = np.nan
        if d["net"] <= -1.0:
            d["net"] = -1.0
        rows.append({"T": t, **d, "nav_start": nav})
        nav = max(nav * (1.0 + d["net"]), 0.0)
        w_prev, r_prev, net_prev = wi, a["R"][i], d["net"]
    res = pd.DataFrame(rows).set_index("T")
    if return_weights:
        return res, pd.DataFrame(exec_w, index=w.index, columns=w.columns)
    return res


# ---------------------------------------------------------------- 요약 통계

def newey_west_t(x: np.ndarray, lags: int) -> float:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    e = x - x.mean()
    s = np.dot(e, e) / n
    for L in range(1, lags + 1):
        s += 2.0 * (1.0 - L / (lags + 1)) * np.dot(e[L:], e[:-L]) / n
    return float(x.mean() / np.sqrt(s / n))


def summarize(res: pd.DataFrame) -> dict:
    x = res["net"].to_numpy()
    nav = np.cumprod(1.0 + x)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    yrs = len(x) / 365.0
    return {
        "days": len(x),
        "ann_net_pct": 100 * x.mean() * 365,
        "ann_vol_pct": 100 * x.std(ddof=1) * np.sqrt(365),
        "net_sharpe_annualized": x.mean() / x.std(ddof=1) * np.sqrt(365) if x.std(ddof=1) > 0 else np.nan,
        "nw_t_10": newey_west_t(x, 10),
        "cagr_pct": 100 * (nav[-1] ** (1 / yrs) - 1),
        "max_dd_pct": 100 * dd.min(),
        "ann_price_pct": 100 * res["price"].mean() * 365,
        "ann_funding_pct": 100 * res["funding"].mean() * 365,
        "ann_fee_pct": 100 * res["fee"].mean() * 365,
        "ann_impact_pct": 100 * res["impact"].mean() * 365,
        "ann_turnover_x": res["turnover"].sum() / yrs,
        "avg_names_per_side": float((res["n_long"] + res["n_short"]).mean() / 2),
        "days_with_position_pct": 100 * float((res["gross"] > 0).mean()),
        "participation_median_pct": 100 * float(res["part_median"].median()),
        "participation_p95_of_daily_max_pct": 100 * float(res["part_max"].quantile(0.95)),
    }


# ---------------------------------------------------------------- 실행

def run_period(start: pd.Timestamp, end: pd.Timestamp, label: str) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    feat = load_features()
    pan = build_panels(feat, start, end)
    sig = signals(pan)
    days = pd.date_range(start.floor("D"), end.floor("D"), freq="D", tz="UTC")
    rows, daily = [], {}
    for sname in P.SIGNALS:
        p = daily_portfolios(sig[sname].reindex(days))
        for h in P.HOLDING_DAYS:
            w = target_weights(p, h, pan["tradable"].reindex(days))
            base = simulate(w, pan, P.BASE_FEE_SIDE)
            stress = simulate(w, pan, P.STRESS_FEE_SIDE)
            key = f"{sname}_h{h}"
            daily[key] = base
            s = summarize(base)
            s["ann_net_stress_pct"] = 100 * stress["net"].mean() * 365
            rows.append({"combo": key, "signal": sname, "holding_days": h, **s})
            print(f"  {label} {key}: 비용 후 샤프 {s['net_sharpe_annualized']:.2f}", flush=True)
    return pd.DataFrame(rows), daily


def run_explore(overwrite_selection: bool = True) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    table, daily = run_period(P.EXPLORE_START, P.EXPLORE_END, "탐색")
    table.to_csv(OUT / "explore_summary.csv", index=False)
    pd.concat({k: v["net"] for k, v in daily.items()}, axis=1).to_csv(OUT / "explore_daily_net.csv")
    for k, v in daily.items():
        v.to_csv(OUT / f"explore_daily_{k}.csv")
    best = table.sort_values(P.SELECTION_METRIC, ascending=False).iloc[0]
    selection = {
        "selected_combo": best["combo"],
        "selection_metric": P.SELECTION_METRIC,
        "value": float(best[P.SELECTION_METRIC]),
        "explore_mean_net_positive": bool(best["ann_net_pct"] > 0),
        "decided_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "rule": "탐색 구간 비용 후 연환산 샤프지수 최대. 평균 순수익이 0 이하이면 탐색 단계 기각.",
    }
    if overwrite_selection or not SELECTION_FILE.exists():
        SELECTION_FILE.write_text(json.dumps(selection, ensure_ascii=False, indent=2))
        shown_sel = selection
    else:
        shown_sel = json.loads(SELECTION_FILE.read_text())
        print(f"[보존] 기존 선택 파일 유지: {SELECTION_FILE} (재계산 1위: {selection['selected_combo']})")
    cols = ["combo", "ann_net_pct", "net_sharpe_annualized", "nw_t_10", "max_dd_pct", "ann_price_pct",
            "ann_funding_pct", "ann_fee_pct", "ann_impact_pct", "ann_turnover_x", "ann_net_stress_pct"]
    print(table[cols].round(2).to_string(index=False))
    print(json.dumps(shown_sel, ensure_ascii=False, indent=2))


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "explore":
        run_explore(overwrite_selection="--keep-selection" not in argv[2:])
    else:
        raise SystemExit("사용법: explore [--keep-selection] (확인 구간은 선택 파일이 기록된 뒤 별도 명령으로 추가한다)")


if __name__ == "__main__":
    main(sys.argv)
