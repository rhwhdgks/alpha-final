"""판정 뒤 보완: 거래소 코인별 포지션 한도를 반영한 원장. 방법은 docs/crypto_crowding/ledger_design.md 변경 기록.

    python -m finda_perp.experiments.crypto_crowding_ledger_limits
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_extensions as ext
from finda_perp.experiments import crypto_crowding_ledger as lg
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features

OUT = bt.OUT


def period_weights(feat: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, with_refs: bool):
    """메인 비중(+ 참고 원장용: 위험 관리 규칙 적용 비중, 주문흐름 결합 비중). confirm 실행과 같은 계산."""
    w_main, pan, days = lg.main_weights(feat, start, end)
    out = {"main": w_main}
    if with_refs:
        fit = json.loads(ext.FIT_FILE.read_text())
        ind = ext.market_indicators(feat, end)
        sc = ext.threshold_scale(ind[fit["overlay"]["selected"]]).reindex(days).fillna(1.0)
        out["overlay"] = w_main.mul(sc, axis=0)
        X = ext.ridge_inputs(pan, bt.signals(pan))
        p = bt.daily_portfolios(ext.combined_signal(X, np.array(fit["ridge"]["beta"])).reindex(days))
        out["orderflow"] = bt.target_weights(p, ext.MAIN_H, pan["tradable"].reindex(days))
    return out, pan, days


def run() -> pd.DataFrame:
    feat = load_features()
    feat = feat[feat["T"] <= P.CONFIRM_END.floor("D") + pd.Timedelta(days=1)]  # 미개봉 구간은 읽지 않는다
    rows = []
    for lab, s, e, refs in (("탐색", P.EXPLORE_START, P.EXPLORE_END, False),
                            ("확인", P.CONFIRM_START, P.CONFIRM_END, True)):
        ws, pan, days = period_weights(feat, s, e, refs)
        pas = {aum: lg.passive(days, aum) for aum in (1e6, 1e7, 5e7)}
        cases = [("main", True, 1e7), ("main", False, 1e7), ("main", True, 1e6), ("main", True, 5e7)]
        if refs:
            cases += [("overlay", True, 1e7), ("orderflow", True, 1e7)]
        for name, oes, aum in cases:
            for limits in (False, True):
                L = lg.run_ledger(ws[name], pan, oes=oes, aum=aum, exchange_limits=limits)
                sm = lg.ledger_summary(L, pas[aum], aum)
                tag = f"{name}_{'oes' if oes else 'usdt'}_{aum / 1e6:.0f}m_{'limits' if limits else 'orig'}"
                L.to_csv(OUT / f"ledger_limits_{'explore' if lab == '탐색' else 'confirm'}_{tag}.csv")
                rows.append({"period": lab, "strategy": name, "collateral": "OES" if oes else "무이자 USDT",
                             "aum_musd": aum / 1e6, "exchange_limits": limits, **sm})
                print(f"  {lab} {tag}: 연복리 {sm['cagr_pct']:.2f}%", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "ledger_limits_summary.csv", index=False)
    return table


if __name__ == "__main__":
    t = run()
    cols = ["period", "strategy", "collateral", "aum_musd", "exchange_limits", "cagr_pct", "passive_cagr_pct",
            "max_dd_pct", "liquidations", "min_margin_ratio_worst", "avg_pledged_pct", "avg_margin_need_pct",
            "effective_leverage", "exchange_min_binds_days_pct", "cut_pct_of_target", "custody_pct_of_aum", "interest_pct_of_aum"]
    print(t[cols].round(3).to_string(index=False))
