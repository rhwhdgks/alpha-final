"""판정 뒤 점검(사전등록 밖, 판정에 영향 없음): 체결 가능성.

코인별 하루 주문을 체결 시간(00:00~01:00) 1시간 거래대금의 일정 비율 이하로 제한하고,
운용 규모를 바꿔 메인 전략 수익이 얼마나 남는지 본다. 방법은 docs/crypto_crowding/confirm_results.md 6절.

    python -m finda_perp.experiments.crypto_crowding_capacity
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_extensions as ext
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features

CAPS = (None, 0.20, 0.10, 0.05)  # None = 제한 없음(원래 결과)
AUMS = (1e6, 1e7, 5e7)
OUT = bt.OUT


def simulate_capped(w: pd.DataFrame, pan: dict[str, pd.DataFrame], fee_side: float, aum: float,
                    cap: float | None, close_at_end: bool = True) -> pd.DataFrame:
    """bt.simulate와 같되, 코인별 하루 체결 금액을 cap x 1시간 거래대금 이하로 자른다. 못 산 만큼은 버린다."""
    a = bt.strategy_arrays(w, pan)
    trad = a["trad"]
    has_exec = a["has_exec"]
    rows = []
    nav = float(aum)
    w_prev = np.zeros(w.shape[1])
    r_prev = np.zeros(w.shape[1])
    net_prev = 0.0
    last_i = len(w) - 1
    for i, t in enumerate(w.index):
        if nav <= 0.0:
            wi = np.zeros(w.shape[1])
            d = bt.day_step(wi, wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], 0.0, fee_side)
            d["close_fee"] = 0.0
            d["close_impact"] = 0.0
            d["close_part_max"] = np.nan
            rows.append({"T": t, **d, "wanted": 0.0, "gap": 0.0, "target_gross": 0.0, "nav_start": 0.0})
            w_prev, r_prev, net_prev = wi, np.zeros(w.shape[1]), 0.0
            continue
        w_pre = bt.drifted(w_prev, r_prev, net_prev)
        w_des = np.where(trad[i], a["W"][i], 0.0)
        want = w_des - w_pre
        if cap is None:
            wi = bt.apply_exec_rules(w_pre, w_des, trad[i], has_exec[i])
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                lim = cap * a["Q"][i] / nav
            lim = np.where(np.isfinite(lim) & (lim > 0.0), lim, 0.0)
            done = np.clip(want, -lim, lim)
            # 체결봉이 없는 코인은 신규/리밸런싱 주문을 차단(done=0), 폐지·24h 중단 코인은 마지막 관측가로 정리(-w_pre)
            done = np.where(~trad[i], -w_pre, np.where(has_exec[i], done, 0.0))
            wi = w_pre + done
        d = bt.day_step(w_pre, wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], nav, fee_side)
        wanted_turn = float(np.abs(want).sum())
        if close_at_end and i == last_i:
            c_turn, c_fee, c_imp, c_pmax = bt.terminal_close_costs(wi, a["R"][i], a["S_end"], a["Q_end"], nav, fee_side)
            d["fee"] += c_fee
            d["impact"] += c_imp
            d["turnover"] += c_turn
            d["net"] -= c_fee + c_imp
            wanted_turn += c_turn
            d["close_fee"] = c_fee
            d["close_impact"] = c_imp
            d["close_part_max"] = c_pmax
        else:
            d["close_fee"] = 0.0
            d["close_impact"] = 0.0
            d["close_part_max"] = np.nan
        if d["net"] <= -1.0:
            d["net"] = -1.0
        rows.append({"T": t, **d, "wanted": wanted_turn, "gap": float(np.abs(wi - w_des).sum()),
                     "target_gross": float(np.abs(w_des).sum()), "nav_start": nav})
        nav = max(nav * (1.0 + d["net"]), 0.0)
        w_prev, r_prev, net_prev = wi, a["R"][i], d["net"]
    return pd.DataFrame(rows).set_index("T")


def run() -> pd.DataFrame:
    feat = load_features()
    feat = feat[feat["T"] <= P.CONFIRM_END.floor("D") + pd.Timedelta(days=1)]  # 미개봉 구간은 읽지 않는다
    rows = []
    for lab, s, e in (("탐색", P.EXPLORE_START, P.EXPLORE_END), ("확인", P.CONFIRM_START, P.CONFIRM_END)):
        days = pd.date_range(s.floor("D"), e.floor("D"), freq="D", tz="UTC")
        pan = bt.build_panels(feat, s, e)
        w = bt.target_weights(bt.daily_portfolios(bt.signals(pan)[ext.MAIN_SIGNAL].reindex(days)), ext.MAIN_H,
                              pan["tradable"].reindex(days))
        for aum in AUMS:
            for cap in CAPS:
                res = simulate_capped(w, pan, P.BASE_FEE_SIDE, aum, cap)
                sm = bt.summarize(res)
                rows.append({
                    "period": lab, "aum_musd": aum / 1e6, "cap_pct": np.nan if cap is None else 100 * cap,
                    "ann_net_pct": sm["ann_net_pct"], "sharpe": sm["net_sharpe_annualized"],
                    "max_dd_pct": sm["max_dd_pct"], "ann_price_pct": sm["ann_price_pct"],
                    "ann_funding_pct": sm["ann_funding_pct"], "ann_fee_pct": sm["ann_fee_pct"],
                    "ann_impact_pct": sm["ann_impact_pct"], "avg_gross": float(res["gross"].mean()),
                    "fill_pct": 100 * float(res["turnover"].sum() / res["wanted"].sum()),
                    # 실제 비중이 목표 비중과 다른 정도(목표 총노출 대비). 못 산 주문이 다음 날 다시 세어지는 체결률보다 읽기 쉽다.
                    "gap_vs_target_pct": 100 * float(res["gap"].sum() / res["target_gross"].sum()),
                    "part_p95_of_daily_max_pct": sm["participation_p95_of_daily_max_pct"],
                })
                print(f"  {lab} {aum / 1e6:.0f}백만 달러, 제한 {cap}: 연 {sm['ann_net_pct']:.1f}%", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "capacity_check.csv", index=False)
    return table


if __name__ == "__main__":
    t = run()
    print(t.round(2).to_string(index=False))
