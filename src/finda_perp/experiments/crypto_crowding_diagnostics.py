"""판정 뒤 점검(사전등록 밖, 판정에 영향 없음): 메인 전략 수익이 어떤 코인·날짜에 몰렸는지, 체결 비율.

    python -m finda_perp.experiments.crypto_crowding_diagnostics
"""

from __future__ import annotations

import pandas as pd

from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_extensions as ext
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features


def run() -> None:
    feat = load_features()
    feat = feat[feat["T"] <= P.CONFIRM_END.floor("D") + pd.Timedelta(days=1)]
    for lab, s, e in (("탐색", P.EXPLORE_START, P.EXPLORE_END), ("확인", P.CONFIRM_START, P.CONFIRM_END)):
        days = pd.date_range(s.floor("D"), e.floor("D"), freq="D", tz="UTC")
        pan = bt.build_panels(feat, s, e)
        sig_main = bt.signals(pan)[ext.MAIN_SIGNAL].reindex(days)
        trad = pan["tradable"].reindex(days)
        w = bt.target_weights(bt.daily_portfolios(sig_main), ext.MAIN_H, trad)
        a = bt.strategy_arrays(w, pan)
        res, w_exec = bt.simulate(w, pan, P.BASE_FEE_SIDE, return_weights=True)
        we = w_exec.to_numpy()
        price = pd.DataFrame(we * a["R"], index=days, columns=w.columns)
        fund = pd.DataFrame(-we * a["F"], index=days, columns=w.columns)
        tot = (price + fund).sum()
        gross_total = tot.sum()
        net_total = res["net"].sum()
        print(f"\n===== {lab} ({len(days)}일): 비용 전 합계 {100*gross_total:.1f}%, 비용 후 합계 {100*net_total:.1f}% (단순합)")
        top = tot.sort_values(ascending=False)
        df = pd.DataFrame({"합계%": 100 * top, "가격%": 100 * price.sum()[top.index], "펀딩%": 100 * fund.sum()[top.index],
                           "롱일수": (w_exec[top.index] > 0).sum(), "숏일수": (w_exec[top.index] < 0).sum()})
        print("상위 10코인\n", df.head(10).round(2).to_string())
        print("하위 5코인\n", df.tail(5).round(2).to_string())
        print(f"상위 10코인 비중(비용 전 합계 대비): {100*top.head(10).sum()/gross_total:.0f}%, 상위 1: {100*top.iloc[0]/gross_total:.0f}%")
        d = res["net"].sort_values(ascending=False)
        print(f"최고 10일 합 / 전체 순수익 합: {100*d.head(10).sum()/net_total:.0f}%,  최고 10일 빼면 연 {100*d.iloc[10:].mean()*365:.1f}%")
        for k in (5, 10, 20):
            dropped = list(top.head(k).index)
            contrib_ann = 100 * (res["net"].sum() - top.head(k).sum()) / len(days) * 365
            sig_ex = sig_main.drop(columns=dropped)
            w_ex = bt.target_weights(bt.daily_portfolios(sig_ex), ext.MAIN_H, trad.drop(columns=dropped))
            res_ex = bt.simulate(w_ex, pan, P.BASE_FEE_SIDE)
            rebt_ann = 100 * res_ex["net"].mean() * 365
            print(
                f"  상위 {k}코인 제외 비교: "
                f"비용 전 기여도 단순 차감(해당 종목 거래비용 잔존) 연 {contrib_ann:.1f}% | "
                f"종목 제외 재백테스트(유니버스 제외·재구성) 연 {rebt_ann:.1f}%"
            )
        fd = fund.sum(axis=1)
        print(f"펀딩 수입 최고 10일 합 / 펀딩 합: {100*fd.sort_values(ascending=False).head(10).sum()/fd.sum():.0f}%")
        # 펀딩을 많이 준 코인의 하루 펀딩률(롱 기준 받은 비율)
        big = fund.stack()
        big = big[big > 0].sort_values(ascending=False).head(8)
        print("펀딩 수입이 가장 큰 날·코인(순자산 대비 %)\n", (100 * big).round(3).to_string())
        # 체결 비율
        print(f"하루 최대 주문/1시간 거래대금 > 100%인 날: {100*(res['part_max'] > 1).mean():.1f}%, > 300%: {100*(res['part_max'] > 3).mean():.1f}%")


if __name__ == "__main__":
    run()
