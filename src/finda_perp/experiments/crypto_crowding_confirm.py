"""확인 구간 판정: 메인 신호, 주문흐름 결합, 위험 관리 규칙, 국채토큰 담보 원장을 한 번에 계산한다.

    python -m finda_perp.experiments.crypto_crowding_confirm dryrun    # 탐색 구간으로 코드 시험(결과 파일 이름에 dryrun)
    python -m finda_perp.experiments.crypto_crowding_confirm confirm   # 확인 구간 1회 실행

먼저 backtest explore, extensions explore를 돌려 선택 파일과 고정 계수 파일이 있어야 한다(둘 다 Git에 있음).

판정 규칙은 사전등록 문서 두 개(메인, 주문흐름·위험 관리)를 그대로 따른다. 미개봉 구간은 계산하지 않는다.
"""

from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_extensions as ext
from finda_perp.experiments import crypto_crowding_ledger as lg
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features

OUT = bt.OUT


# ---------------------------------------------------------------- 부트스트랩

def circular_block_indices(n: int, block: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """원형 블록 부트스트랩 인덱스 (reps x n)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(reps, nb))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(reps, -1)[:, :n]


def mean_lower_bound(x: np.ndarray, block: int, reps: int = P.BOOTSTRAP_REPS, seed: int = P.BOOTSTRAP_SEED) -> float:
    """평균의 단측 95% 하한 = 부트스트랩 평균 분포의 5% 분위."""
    rng = np.random.default_rng(seed)
    idx = circular_block_indices(len(x), block, reps, rng)
    return float(np.quantile(x[idx].mean(axis=1), 1 - P.ONE_SIDED_LEVEL))


def es95_rows(m: np.ndarray) -> np.ndarray:
    """행마다 하위 5% 평균 손실."""
    k = int(np.ceil(0.05 * m.shape[1]))
    return -np.sort(m, axis=1)[:, :k].mean(axis=1)


def es_gain_lower_bound(control: np.ndarray, rule: np.ndarray, block: int,
                        reps: int = P.BOOTSTRAP_REPS, seed: int = P.BOOTSTRAP_SEED) -> tuple[float, float]:
    """같은 날짜를 함께 뽑아 (비교 대상 ES95 - 규칙 ES95)의 점추정과 단측 95% 하한."""
    rng = np.random.default_rng(seed)
    idx = circular_block_indices(len(rule), block, reps, rng)
    gain = es95_rows(control[idx]) - es95_rows(rule[idx])
    point = ext.es95(control) - ext.es95(rule)
    return float(point), float(np.quantile(gain, 1 - P.ONE_SIDED_LEVEL))


def hansen_spa_pvalue(D: np.ndarray, reps: int = P.BOOTSTRAP_REPS, mean_block: float = 10.0,
                      seed: int = P.BOOTSTRAP_SEED) -> float:
    """Hansen(2005) SPA 검정(일관 버전), 기준 = 수익 0. D: (n일 x k개 전략) 하루 순수익.
    귀무가설: 어떤 전략도 평균 순수익이 0보다 크지 않다."""
    n, k = D.shape
    rng = np.random.default_rng(seed)
    mu = D.mean(axis=0)
    # 정상 부트스트랩(평균 블록 길이 mean_block)
    p = 1.0 / mean_block
    idx = np.empty((reps, n), dtype=int)
    idx[:, 0] = rng.integers(0, n, reps)
    new = rng.random((reps, n)) < p
    rnd = rng.integers(0, n, (reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], rnd[:, t], (idx[:, t - 1] + 1) % n)
    boot_mu = np.concatenate([D[idx[i:i + 500]].mean(axis=1) for i in range(0, reps, 500)])  # reps x k
    omega = np.sqrt(n) * boot_mu.std(axis=0, ddof=1)
    omega = np.where(omega > 0, omega, np.nan)
    t_stat = np.nanmax(np.sqrt(n) * mu / omega)
    # 귀무가설에 맞춘 평균: 분명히 음수인 전략만 그 평균을 남기고, 나머지는 0으로 본다(Hansen의 일관 버전).
    thresh = -omega / np.sqrt(n) * np.sqrt(2 * np.log(np.log(n)))
    mu_null = np.where(mu < thresh, mu, 0.0)
    z = np.sqrt(n) * (boot_mu - mu + mu_null) / omega
    t_boot = np.maximum(np.nanmax(z, axis=1), 0.0)
    return float(np.mean(t_boot >= max(t_stat, 0.0)))


# ---------------------------------------------------------------- 해석용 단순 팩터

def control_factors(feat: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
                    days: pd.DatetimeIndex) -> pd.DataFrame:
    """같은 명단, 상하위 20%, 1일 보유, 비용 전(가격+펀딩) 수익. 관례 방향으로 부호를 맞춘다.
    모멘텀(28일) 계산에 구간 시작 전 가격이 필요해 패널을 40일 앞에서 시작한다(모두 과거 자료)."""
    pan = bt.build_panels(feat, start - pd.Timedelta(days=40), end)
    base = pan["member"] & (pan["n_bars_24h"] >= P.MIN_HOURLY_BARS_24H)
    close = pan["close_T"]
    sigs = {
        # daily_portfolios는 신호가 큰 쪽을 숏한다. 관례 방향(괄호)이 되도록 부호를 정한다.
        "momentum": -(close / close.shift(P.CONTROL_MOMENTUM_DAYS) - 1.0),   # (승자 롱, 패자 숏)
        "reversal": close / close.shift(P.CONTROL_REVERSAL_DAYS) - 1.0,      # (어제 패자 롱, 승자 숏)
        "size": np.log(pan["qv_30d"].where(pan["qv_30d"] > 0)),               # (작은 코인 롱, 큰 코인 숏)
        "carry": pan["funding_7d"],                                          # (펀딩 낮은 코인 롱, 높은 코인 숏)
    }
    trad_days = pan["tradable"].reindex(days)
    out = {}
    for name, s in sigs.items():
        p = bt.daily_portfolios(s.where(base).reindex(days))
        w = bt.target_weights(p, 1, trad_days)
        # 메인 전략과 동일하게 체결봉 누락일은 신규 주문을 막고 기존 수량을 이월한다(비용 전 평가)
        a = bt.strategy_arrays(w, pan)
        w_prev = np.zeros(w.shape[1])
        r_prev = np.zeros(w.shape[1])
        net_prev = 0.0
        rets = np.zeros(len(days))
        for i in range(len(days)):
            w_pre = bt.drifted(w_prev, r_prev, net_prev)
            wi = bt.apply_exec_rules(w_pre, a["W"][i], a["trad"][i], a["has_exec"][i])
            rets[i] = float(np.dot(wi, a["R"][i]) - np.dot(wi, a["F"][i]))
            w_prev, r_prev, net_prev = wi, a["R"][i], rets[i]
        out[name] = rets
    btc = bt.strategy_arrays(pd.DataFrame({"BTCUSDT": 1.0}, index=days), pan)
    out["market_btc"] = btc["R"][:, 0] - btc["F"][:, 0]
    return pd.DataFrame(out, index=days)


def spanning(y: pd.Series, X: pd.DataFrame, lags: int = 10) -> dict:
    Z = np.column_stack([np.ones(len(X)), X.to_numpy()])
    yv = y.to_numpy()
    beta, *_ = np.linalg.lstsq(Z, yv, rcond=None)
    e = yv - Z @ beta
    n = len(yv)
    ZZi = np.linalg.inv(Z.T @ Z)
    S = (Z * e[:, None]).T @ (Z * e[:, None]) / n
    for L in range(1, lags + 1):
        G = (Z[L:] * e[L:, None]).T @ (Z[:-L] * e[:-L, None]) / n
        S += (1 - L / (lags + 1)) * (G + G.T)
    V = n * ZZi @ S @ ZZi
    se = np.sqrt(np.diag(V))
    names = ["alpha"] + list(X.columns)
    out = {f"{k}_coef": float(b) for k, b in zip(names, beta)}
    out.update({f"{k}_nw_t": float(b / s) for k, b, s in zip(names, beta, se)})
    out["alpha_ann_pct"] = 100 * float(beta[0]) * 365
    out["r2"] = float(1 - e.var() / yv.var())
    return out


# ---------------------------------------------------------------- 실행

def run(mode: str) -> None:
    if mode == "confirm":
        start, end, tag = P.CONFIRM_START, P.CONFIRM_END, "confirm"
    elif mode == "dryrun":
        start, end, tag = P.EXPLORE_START, P.EXPLORE_END, "dryrun_explore"
    else:
        raise SystemExit("사용법: dryrun | confirm")
    sel = json.loads(bt.SELECTION_FILE.read_text())
    fit = json.loads(ext.FIT_FILE.read_text())
    assert sel["selected_combo"] == f"{ext.MAIN_SIGNAL}_h{ext.MAIN_H}", "선택 파일과 코드의 메인 전략이 다르다"
    assert end < P.UNOPENED_START
    feat = load_features()
    feat = feat[feat["T"] <= end.floor("D") + pd.Timedelta(days=1)]  # 미개봉 구간 자료는 아예 빼고 시작
    days = pd.date_range(start.floor("D"), end.floor("D"), freq="D", tz="UTC")
    result: dict = {"mode": mode, "period": [str(days[0].date()), str(days[-1].date())],
                    "run_at_utc": pd.Timestamp.now(tz="UTC").isoformat()}

    # 1) 12개 조합 (메인 판정 + 참고). 자르지 않은 자료를 다시 읽지 않도록 여기서 직접 돌린다.
    pan = bt.build_panels(feat, start, end)
    sig = bt.signals(pan)
    trad = pan["tradable"].reindex(days)
    rows, daily, weights = [], {}, {}
    for sname in P.SIGNALS:
        p = bt.daily_portfolios(sig[sname].reindex(days))
        for h in P.HOLDING_DAYS:
            key = f"{sname}_h{h}"
            weights[key] = bt.target_weights(p, h, trad)
            daily[key] = bt.simulate(weights[key], pan, P.BASE_FEE_SIDE)
            srow = bt.summarize(daily[key])
            srow["ann_net_stress_pct"] = 100 * bt.simulate(weights[key], pan, P.STRESS_FEE_SIDE)["net"].mean() * 365
            rows.append({"combo": key, "signal": sname, "holding_days": h, **srow})
            print(f"  {tag} {key}: 비용 후 샤프 {srow['net_sharpe_annualized']:.2f}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{tag}_summary.csv", index=False)
    D = pd.concat({k: v["net"] for k, v in daily.items()}, axis=1)
    D.to_csv(OUT / f"{tag}_daily_net.csv")
    main = daily[sel["selected_combo"]]
    x = main["net"].to_numpy()
    lbs = {f"block{b}": mean_lower_bound(x, b) for b in P.BOOTSTRAP_BLOCKS_DAYS}
    result["main"] = {"combo": sel["selected_combo"], **bt.summarize(main),
                      "mean_daily_net": float(x.mean()), "lower_bounds": lbs,
                      "pass": bool(all(v > 0 for v in lbs.values()))}
    result["all12_spa_pvalue"] = hansen_spa_pvalue(D.to_numpy())

    # 2) 해석용
    cf = control_factors(feat, start, end, days)
    cf.to_csv(OUT / f"{tag}_control_factors.csv")
    result["main_spanning"] = spanning(main["net"], cf)
    w_main = weights[sel["selected_combo"]]
    result["main_stress_ann_net_pct"] = float(table.set_index("combo").loc[sel["selected_combo"], "ann_net_stress_pct"])
    yr = main["net"].groupby(main.index.year).mean() * 365 * 100
    result["main_by_year_ann_pct"] = {str(k): float(v) for k, v in yr.items()}
    btc = cf["market_btc"]
    result["main_btc_beta"] = float(np.cov(main["net"], btc)[0, 1] / btc.var())

    # 3) 주문흐름 결합
    X = ext.ridge_inputs(pan, sig)
    beta = np.array(fit["ridge"]["beta"])
    w_comb = bt.target_weights(bt.daily_portfolios(ext.combined_signal(X, beta).reindex(days)), ext.MAIN_H, trad)
    comb = bt.simulate(w_comb, pan, P.BASE_FEE_SIDE)
    diff = (comb["net"] - main["net"]).to_numpy()
    dlb = {f"block{b}": mean_lower_bound(diff, b) for b in P.BOOTSTRAP_BLOCKS_DAYS}
    result["orderflow"] = {"combined": bt.summarize(comb), "diff_ann_pct": 100 * float(diff.mean()) * 365,
                           "diff_lower_bounds": dlb, "pass": bool(all(v > 0 for v in dlb.values()))}

    # 4) 위험 관리 규칙
    ov_selected = fit["overlay"]["selected"]
    sc = None
    if ov_selected is None:
        ov = {"indicator": None, "skipped": "explore_rejected", "pass": False, "tests": {}}
        tests = {}
    else:
        ind = ext.market_indicators(feat, end)
        sc = ext.threshold_scale(ind[ov_selected]).reindex(days).fillna(1.0)
        # 변동성 규칙: 직전 기간(탐색) 메인 순수익을 이어 붙여 창을 채운다(모두 과거 자료, 연속 운용 기준 close_at_end=False).
        prev_net = pd.Series(dtype=float)
        if mode == "confirm":
            e_days = pd.date_range(P.EXPLORE_START.floor("D"), P.EXPLORE_END.floor("D"), freq="D", tz="UTC")
            e_pan = bt.build_panels(feat, P.EXPLORE_START, P.EXPLORE_END)
            e_w = bt.target_weights(bt.daily_portfolios(bt.signals(e_pan)[ext.MAIN_SIGNAL].reindex(e_days)), ext.MAIN_H,
                                    e_pan["tradable"].reindex(e_days))
            prev_net = bt.simulate(e_w, e_pan, P.BASE_FEE_SIDE, close_at_end=False)["net"]
            saved_path = OUT / f"explore_daily_{sel['selected_combo']}.csv"
            if saved_path.exists():
                saved = pd.read_csv(saved_path, index_col=0)["net"].to_numpy()
                chk = bt.simulate(e_w, e_pan, P.BASE_FEE_SIDE, close_at_end=True)["net"].to_numpy()
                assert np.allclose(chk, saved, atol=1e-12), "탐색 메인 순수익이 기록과 다르다"
        vs = ext.vol_scale(pd.concat([prev_net, main["net"]])).reindex(days).fillna(1.0)
        const = pd.Series(sc.mean(), index=days)
        r_rule = ext.scaled_run(w_main, sc, pan)
        r_vol = ext.scaled_run(w_main, vs, pan)
        r_const = ext.scaled_run(w_main, const, pan)
        ov = {"indicator": ov_selected,
              "rule": ext.overlay_metrics(r_rule, sc), "vol": ext.overlay_metrics(r_vol, vs),
              "const": ext.overlay_metrics(r_const, const)}
        tests = {}
        for cname, rc in (("vol", r_vol), ("const", r_const)):
            for b in P.BOOTSTRAP_BLOCKS_DAYS:
                pt, lb = es_gain_lower_bound(rc["net"].to_numpy(), r_rule["net"].to_numpy(), b)
                tests[f"{cname}_block{b}"] = {"es95_gain_point_pp": 100 * pt, "lower_bound_pp": 100 * lb}
        ov["tests"] = tests
        ov["pass"] = bool(all(v["lower_bound_pp"] > 0 for v in tests.values()))
    result["overlay"] = ov

    # 5) 원장
    pas = lg.passive(days)
    led = {}
    ledger_cases = [("main_oes", w_main, True), ("main_usdt", w_main, False), ("orderflow_oes", w_comb, True)]
    if sc is not None:
        ledger_cases.insert(2, ("overlay_oes", w_main.mul(sc, axis=0), True))
    for name, w, oes in ledger_cases:
        L = lg.run_ledger(w, pan, oes=oes)
        L.to_csv(OUT / f"{tag}_ledger_{name}.csv")
        led[name] = lg.ledger_summary(L, pas)
    result["ledger"] = led

    (OUT / f"{tag}_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float))
    print(json.dumps({k: result[k] for k in ("mode", "period")}, ensure_ascii=False))
    m = result["main"]
    print(f"메인 {m['combo']}: 연 {m['ann_net_pct']:.2f}%, 샤프 {m['net_sharpe_annualized']:.2f}, "
          f"하한 {m['lower_bounds']}, 통과 {m['pass']}")
    print(f"12개 SPA p값: {result['all12_spa_pvalue']:.3f}")
    o = result["orderflow"]
    print(f"주문흐름 결합: 차이 연 {o['diff_ann_pct']:.2f}%p, 하한 {o['diff_lower_bounds']}, 통과 {o['pass']}")
    print(f"위험 관리: 통과 {ov['pass']}, " + ", ".join(f"{k} {v['es95_gain_point_pp']:.3f}/{v['lower_bound_pp']:.3f}" for k, v in tests.items()))
    print(pd.DataFrame(led).T[["cagr_pct", "passive_cagr_pct", "diff_vs_passive_pp", "max_dd_pct", "liquidations",
                               "min_margin_ratio_worst"]].round(3).to_string())


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "")
