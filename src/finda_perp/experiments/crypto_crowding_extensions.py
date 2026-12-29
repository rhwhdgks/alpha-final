"""주문흐름 결합(Ridge)과 위험 관리 규칙. 규칙은 docs/crypto_crowding/preregistration_orderflow_overlay.md.

    python -m finda_perp.experiments.crypto_crowding_extensions explore   # 탐색 구간에서만 맞추고 고르기
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features

OUT = bt.OUT
FIT_FILE = OUT / "extensions_explore_fit.json"
MAIN_SIGNAL, MAIN_H = "acct_ratio", 7
RIDGE_INPUTS = ("acct_ratio", "taker_imb_24h", "taker_imb_72h", "oi_growth")
RIDGE_LAMBDAS = (0.0, 10.0, 100.0, 1_000.0, 10_000.0, 100_000.0)
FWD_DAYS = 7
N_FOLDS = 5
OVERLAY_CANDIDATES = ("market_premium", "market_oi_growth")
OVERLAY_WINDOW, OVERLAY_MIN, OVERLAY_Q, OVERLAY_CUT = 180, 60, 0.90, 0.5
VOL_WINDOW, VOL_MIN = 30, 20
INDICATOR_START = pd.Timestamp("2021-03-01", tz="UTC")


# ---------------------------------------------------------------- 주문흐름 결합

def ridge_inputs(pan: dict[str, pd.DataFrame], sig: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    base = sig["acct_ratio"].notna()  # 적격 + 메인 재료 있음
    raw = {
        "acct_ratio": sig["acct_ratio"],
        "oi_growth": sig["oi_growth"],
        "taker_imb_24h": pan["taker_imb_24h"].where(base),
        "taker_imb_72h": pan["taker_imb_72h"].where(base),
    }
    allin = np.logical_and.reduce([raw[k].notna() for k in RIDGE_INPUTS])
    return {k: raw[k].where(allin).rank(axis=1, pct=True) - 0.5 for k in RIDGE_INPUTS}


def forward_target(pan: dict[str, pd.DataFrame], days: pd.DatetimeIndex) -> pd.DataFrame:
    """앞으로 7일 롱 총수익(가격 - 펀딩)의 그날 순위 - 0.5. 7일 뒤 가격이 패널에 없으면 NaN."""
    px = pan["vwap_exec"]
    fwd = px.shift(-FWD_DAYS) / px - 1.0
    fund = pan["fund_factor"].rolling(FWD_DAYS).sum().shift(-(FWD_DAYS - 1))
    tot = (fwd - fund).reindex(days)
    return tot.rank(axis=1, pct=True) - 0.5


def _stack(X: dict[str, pd.DataFrame], y: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    cols = {k: X[k].reindex(days).stack() for k in RIDGE_INPUTS}
    df = pd.DataFrame(cols)
    df["y"] = y.reindex(days).stack()
    return df.dropna()


def ridge_fit(df: pd.DataFrame, lam: float) -> np.ndarray:
    X = df[list(RIDGE_INPUTS)].to_numpy()
    y = df["y"].to_numpy()
    return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)


def daily_rank_ic(df: pd.DataFrame, beta: np.ndarray) -> float:
    d = df.copy()
    d["score"] = d[list(RIDGE_INPUTS)].to_numpy() @ beta
    ics = d.groupby(level=0).apply(lambda g: g["score"].rank().corr(g["y"].rank()) if len(g) >= P.MIN_CROSS_SECTION else np.nan)
    return float(ics.mean())


def ridge_cv(df: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    days = df.index.get_level_values(0).unique().sort_values()
    folds = np.array_split(np.arange(len(days)), N_FOLDS)
    rows = []
    for lam in RIDGE_LAMBDAS:
        ics = []
        for f in folds:
            test_days = days[f]
            lo, hi = test_days.min() - pd.Timedelta(days=FWD_DAYS), test_days.max() + pd.Timedelta(days=FWD_DAYS)
            d0 = df.index.get_level_values(0)
            train = df[(d0 < lo) | (d0 > hi)]
            test = df[d0.isin(test_days)]
            ics.append(daily_rank_ic(test, ridge_fit(train, lam)))
        rows.append({"lambda": lam, "cv_mean_ic": float(np.mean(ics)), **{f"fold{i+1}": v for i, v in enumerate(ics)}})
    cv = pd.DataFrame(rows)
    best = cv.sort_values(["cv_mean_ic", "lambda"], ascending=[False, False]).iloc[0]
    return float(best["lambda"]), cv


def combined_signal(X: dict[str, pd.DataFrame], beta: np.ndarray) -> pd.DataFrame:
    score = sum(b * X[k] for b, k in zip(beta, RIDGE_INPUTS))
    # 점수는 '롱 수익 예상'이 클수록 크다. daily_portfolios는 신호가 큰 쪽을 숏하므로 부호를 뒤집는다.
    return -score


# ---------------------------------------------------------------- 위험 관리 규칙

def market_indicators(feat: pd.DataFrame, end: pd.Timestamp) -> pd.DataFrame:
    pan = bt.build_panels(feat, INDICATOR_START, end)
    sig = bt.signals(pan)
    return pd.DataFrame({
        "market_premium": sig["premium"].median(axis=1),
        "market_oi_growth": sig["oi_growth"].median(axis=1),
    })


def threshold_scale(x: pd.Series) -> pd.Series:
    """x가 직전 180일(그날 제외) 90% 분위보다 크면 0.5, 아니면 1. 자료가 부족하면 1."""
    q = x.shift(1).rolling(OVERLAY_WINDOW, min_periods=OVERLAY_MIN).quantile(OVERLAY_Q)
    return pd.Series(np.where((x > q) & q.notna(), OVERLAY_CUT, 1.0), index=x.index)


def vol_scale(main_net: pd.Series) -> pd.Series:
    # d일 순수익은 d+1일 00:00~01:00 VWAP까지 쓰므로, d일 결정에는 d-2일까지의 순수익만 쓴다(한 시간 미래 차단).
    sd = main_net.shift(2).rolling(VOL_WINDOW, min_periods=VOL_MIN).std()
    return threshold_scale(sd).where(sd.notna(), 1.0)


def es95(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, float))
    k = int(np.ceil(0.05 * len(x)))
    return float(-x[:k].mean())


def scaled_run(w: pd.DataFrame, scale: pd.Series, pan) -> pd.DataFrame:
    return bt.simulate(w.mul(scale.reindex(w.index).fillna(1.0), axis=0), pan, P.BASE_FEE_SIDE)


def overlay_metrics(res: pd.DataFrame, scale: pd.Series) -> dict:
    s = bt.summarize(res)
    return {"es95_pct": 100 * es95(res["net"].to_numpy()), "ann_net_pct": s["ann_net_pct"],
            "sharpe": s["net_sharpe_annualized"], "max_dd_pct": s["max_dd_pct"],
            "avg_scale": float(scale.mean()), "cut_days_pct": 100 * float((scale < 1).mean())}


# ---------------------------------------------------------------- 탐색

def run_explore(overwrite_fit: bool = True) -> None:
    feat = load_features()
    start, end = P.EXPLORE_START, P.EXPLORE_END
    days = pd.date_range(start.floor("D"), end.floor("D"), freq="D", tz="UTC")
    pan = bt.build_panels(feat, start, end)
    sig = bt.signals(pan)

    # 메인 전략(비교 기준)
    p_main = bt.daily_portfolios(sig[MAIN_SIGNAL].reindex(days))
    w_main = bt.target_weights(p_main, MAIN_H, pan["tradable"].reindex(days))
    main = bt.simulate(w_main, pan, P.BASE_FEE_SIDE)

    # A. Ridge
    X = ridge_inputs(pan, sig)
    y = forward_target(pan, days)
    train_days = days[days <= end.floor("D") - pd.Timedelta(days=FWD_DAYS)]
    df = _stack(X, y, train_days)
    lam, cv = ridge_cv(df)
    beta = ridge_fit(df, lam)
    p_comb = bt.daily_portfolios(combined_signal(X, beta).reindex(days))
    w_comb = bt.target_weights(p_comb, MAIN_H, pan["tradable"].reindex(days))
    comb = bt.simulate(w_comb, pan, P.BASE_FEE_SIDE)
    diff = comb["net"] - main["net"]

    # B. 위험 관리 규칙
    ind = market_indicators(feat, end)
    vs = vol_scale(main["net"])
    over_rows, best = [], None
    for c in OVERLAY_CANDIDATES:
        sc = threshold_scale(ind[c]).reindex(days).fillna(1.0)
        r_ovl = scaled_run(w_main, sc, pan)
        r_vol = scaled_run(w_main, vs, pan)
        const = pd.Series(sc.mean(), index=days)
        r_const = scaled_run(w_main, const, pan)
        m = {"candidate": c, **{f"overlay_{k}": v for k, v in overlay_metrics(r_ovl, sc).items()},
             **{f"vol_{k}": v for k, v in overlay_metrics(r_vol, vs).items()},
             **{f"const_{k}": v for k, v in overlay_metrics(r_const, const).items()}}
        m["es95_gain_vs_vol"] = m["vol_es95_pct"] - m["overlay_es95_pct"]
        m["es95_gain_vs_const"] = m["const_es95_pct"] - m["overlay_es95_pct"]
        m["min_gain"] = min(m["es95_gain_vs_vol"], m["es95_gain_vs_const"])
        over_rows.append(m)
    ov = pd.DataFrame(over_rows)
    top = ov.sort_values("min_gain", ascending=False).iloc[0]
    overlay_selected = top["candidate"] if top["min_gain"] > 0 else None

    fit = {
        "decided_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "ridge": {"inputs": list(RIDGE_INPUTS), "lambda": lam, "beta": [float(b) for b in beta],
                  "train_days": [str(train_days.min().date()), str(train_days.max().date())],
                  "n_rows": int(len(df))},
        "overlay": {"selected": overlay_selected, "rule": "직전 180일 90% 분위 초과 시 배율 0.5",
                    "explore_rejected": overlay_selected is None},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    if overwrite_fit or not FIT_FILE.exists():
        FIT_FILE.write_text(json.dumps(fit, ensure_ascii=False, indent=2))
        shown_fit = fit
    else:
        shown_fit = json.loads(FIT_FILE.read_text())
        beta_keep = np.array(shown_fit["ridge"]["beta"])
        p_comb = bt.daily_portfolios(combined_signal(X, beta_keep).reindex(days))
        w_comb = bt.target_weights(p_comb, MAIN_H, pan["tradable"].reindex(days))
        comb = bt.simulate(w_comb, pan, P.BASE_FEE_SIDE)
        diff = comb["net"] - main["net"]
        print(f"[보존] 기존 적합 파일 유지: {FIT_FILE} (일별 결과도 보존 계수 기준으로 생성)")
    cv.to_csv(OUT / "extensions_explore_ridge_cv.csv", index=False)
    ov.to_csv(OUT / "extensions_explore_overlay.csv", index=False)
    pd.DataFrame({"main": main["net"], "combined": comb["net"]}).to_csv(OUT / "extensions_explore_daily.csv")

    sm, sc_ = bt.summarize(main), bt.summarize(comb)
    print("Ridge λ 교차검증\n" + cv.round(4).to_string(index=False))
    print("β:", dict(zip(RIDGE_INPUTS, np.round(beta, 4))))
    print(f"메인: 연 {sm['ann_net_pct']:.2f}%, 샤프 {sm['net_sharpe_annualized']:.2f} | "
          f"결합(탐색 안에서 맞춘 값): 연 {sc_['ann_net_pct']:.2f}%, 샤프 {sc_['net_sharpe_annualized']:.2f}, "
          f"차이 연 {100 * diff.mean() * 365:.2f}%p, 회전율 {sc_['ann_turnover_x']:.0f}배")
    cols = ["candidate", "overlay_es95_pct", "vol_es95_pct", "const_es95_pct", "min_gain",
            "overlay_ann_net_pct", "vol_ann_net_pct", "const_ann_net_pct", "overlay_avg_scale", "vol_avg_scale",
            "overlay_cut_days_pct", "vol_cut_days_pct"]
    print("위험 관리 후보\n" + ov[cols].round(3).to_string(index=False))
    print(json.dumps(shown_fit, ensure_ascii=False, indent=2))


def main(argv: list[str]) -> None:
    if len(argv) > 1 and argv[1] == "explore":
        run_explore(overwrite_fit="--keep-fit" not in argv[2:])
    else:
        raise SystemExit("사용법: explore [--keep-fit]")


if __name__ == "__main__":
    main(sys.argv)
