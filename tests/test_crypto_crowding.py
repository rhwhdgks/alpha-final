"""크립토 쏠림 롱숏: 시각 규칙(미래 정보 차단), 펀딩 배정, 포트폴리오, 손익 계산 테스트."""

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_backtest import daily_portfolios, simulate, target_weights
from finda_perp.experiments.crypto_crowding_features import daily_from_hourly

DECISION_COLS = ["n_bars_24h", "sigma_24h", "premium_72h", "n_premium_72h", "oi_now", "oi_3d",
                 "acct_72h", "n_acct_72h", "close_T", "qv_30d", "funding_7d", "taker_imb_24h", "taker_imb_72h"]


def _synthetic(seed=0, days=12):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2024-01-01", periods=24 * days, freq="h", tz="UTC")
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, len(idx))))
    vol = rng.uniform(1e4, 2e4, len(idx))
    px = pd.DataFrame({"high": close * 1.002, "low": close * 0.998, "close": close, "volume": vol,
                       "quote_volume": close * vol * (1 + rng.normal(0, 1e-3, len(idx))),
                       "taker_buy_quote_volume": close * vol * 0.5}, index=idx)
    prem = pd.Series(rng.normal(0, 1e-4, len(idx)), index=idx, name="premium")
    mk = close * (1 + rng.normal(0, 1e-4, len(idx)))
    mark = pd.DataFrame({"high": mk * 1.001, "low": mk * 0.999, "close": mk}, index=idx)
    met = pd.DataFrame({"sum_open_interest": rng.uniform(1e5, 2e5, len(idx)),
                        "count_long_short_ratio": rng.uniform(0.8, 2.5, len(idx))}, index=idx)
    st = pd.date_range("2024-01-01 08:00", periods=3 * days, freq="8h", tz="UTC")
    fund = pd.DataFrame({"calc_time": st, "funding_interval_hours": 8,
                         "last_funding_rate": rng.normal(1e-4, 1e-4, len(st))})
    return px, prem, mark, met, fund


def test_decision_values_do_not_use_future_data():
    px, prem, mark, met, fund = _synthetic()
    T0 = pd.Timestamp("2024-01-09", tz="UTC")
    a = daily_from_hourly(px, prem, mark, met, fund)
    # T0 이후 봉(T0에 시작하는 체결 봉 포함), metrics는 T0-1h 묶음부터, 펀딩은 T0 초과 정산을 바꾼다.
    px2, prem2, mark2, met2, fund2 = (x.copy() for x in (px, prem, mark, met, fund))
    px2.loc[px2.index >= T0, ["close", "quote_volume", "taker_buy_quote_volume"]] *= 3.0
    px2.loc[px2.index >= T0, "taker_buy_quote_volume"] *= 0.1
    prem2[prem2.index >= T0] += 0.01
    met2.loc[met2.index >= T0 - pd.Timedelta(hours=1)] *= 5.0
    fund2.loc[fund2["calc_time"] > T0, "last_funding_rate"] += 0.01
    b = daily_from_hourly(px2, prem2, mark2, met2, fund2)
    pd.testing.assert_series_equal(a.loc[T0, DECISION_COLS], b.loc[T0, DECISION_COLS])
    # 반대로 체결 가격은 바뀌어야 한다(테스트가 실제로 미래 자료를 건드렸는지 확인)
    assert a.loc[T0, "vwap_exec"] != b.loc[T0, "vwap_exec"]


def test_funding_settlement_belongs_to_previous_decision_day():
    px, prem, mark, met, fund = _synthetic()
    t_mid = pd.Timestamp("2024-01-05 08:00", tz="UTC")
    t_midnight = pd.Timestamp("2024-01-06 00:00:00.015", tz="UTC")  # 정각보다 15ms 늦은 정산
    times = [t for t in fund["calc_time"] if t != pd.Timestamp("2024-01-06", tz="UTC")] + [t_midnight]
    fund = pd.DataFrame({"calc_time": sorted(times), "funding_interval_hours": 8, "last_funding_rate": 0.0})
    fund.loc[fund["calc_time"] == t_mid, "last_funding_rate"] = 0.001
    fund.loc[fund["calc_time"] == t_midnight, "last_funding_rate"] = 0.002
    out = daily_from_hourly(px, prem, mark, met, fund)
    d5 = pd.Timestamp("2024-01-05", tz="UTC")
    d6 = pd.Timestamp("2024-01-06", tz="UTC")
    # 1/5 08:00 정산과 1/6 00:00 정산은 모두 1/5 결정분의 (T, T+1일] 구간이다.
    assert out.loc[d5, "fund_factor"] == pytest.approx((0.001 + 0.002), rel=0.05)
    assert out.loc[d6, "fund_factor"] == pytest.approx(0.0, abs=1e-12)


def test_daily_portfolio_quintiles_and_minimum_names():
    idx = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    sig = pd.DataFrame(np.nan, index=idx, columns=[f"C{i:02d}" for i in range(50)])
    sig.iloc[0, :50] = np.arange(50)  # 50종목 -> 각 쪽 10종목
    sig.iloc[1, :29] = np.arange(29)  # 29종목 -> 포지션 없음
    w = daily_portfolios(sig)
    assert (w.iloc[0] > 0).sum() == 10 and (w.iloc[0] < 0).sum() == 10
    assert w.iloc[0].clip(lower=0).sum() == pytest.approx(0.5)
    assert w.iloc[0].clip(upper=0).sum() == pytest.approx(-0.5)
    assert w.iloc[0][["C00", "C09"]].gt(0).all() and w.iloc[0][["C40", "C49"]].lt(0).all()
    assert (w.iloc[1] == 0).all()


def test_target_weights_overlap_and_untradable():
    idx = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    p = pd.DataFrame(0.0, index=idx, columns=["A", "B"])
    p.loc[idx[0], "A"] = 0.5
    trad = pd.DataFrame(True, index=idx, columns=["A", "B"])
    w = target_weights(p, 3, trad)
    assert w["A"].tolist() == pytest.approx([0.5 / 3, 0.5 / 3, 0.5 / 3, 0.0, 0.0])
    trad.loc[idx[1], "A"] = False
    w2 = target_weights(p, 3, trad)
    assert w2.loc[idx[1], "A"] == 0.0


def test_simulate_price_funding_fee_impact():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    pan = {
        "vwap_exec": pd.DataFrame({"A": [100.0, 110.0, 110.0]}, index=idx),
        "sigma_24h": pd.DataFrame({"A": [0.01, 0.01, 0.01]}, index=idx),
        "qv_exec": pd.DataFrame({"A": [1e8, 1e8, 1e8]}, index=idx),
        "qv_30d": pd.DataFrame({"A": [7.2e10, 7.2e10, 7.2e10]}, index=idx),
        "fund_factor": pd.DataFrame({"A": [0.001, 0.0, 0.0]}, index=idx),
    }
    w = pd.DataFrame({"A": [0.5, 0.5]}, index=idx[:2])
    res = simulate(w, pan, fee_side=0.0002, aum=1e7, close_at_end=False)
    d0 = res.iloc[0]
    assert d0["price"] == pytest.approx(0.05)          # 0.5 x 10%
    assert d0["funding"] == pytest.approx(-0.0005)     # 롱은 양의 펀딩을 낸다
    assert d0["fee"] == pytest.approx(0.5 * 0.0002)
    exp_imp = 0.5 * P.IMPACT_HALF * P.IMPACT_Y * 0.01 * np.sqrt(0.5 * 1e7 / 1e8)
    assert d0["impact"] == pytest.approx(exp_imp)
    # 둘째 날: 가격뿐 아니라 펀딩·수수료·시장충격까지 반영한 순자산 기준 보유 비중
    w_pre = 0.5 * 1.1 / (1.0 + d0["net"])
    assert res.iloc[1]["turnover"] == pytest.approx(abs(0.5 - w_pre))
    # 마지막 날 전량 청산 비용(close_at_end=True 기본값) 반영 확인
    res_close = simulate(w, pan, fee_side=0.0002, aum=1e7)
    assert res_close.iloc[1]["close_fee"] == pytest.approx(0.5 * 0.0002)
    assert res_close.iloc[1]["close_impact"] > 0.0
    assert res_close.iloc[1]["net"] == pytest.approx(
        res.iloc[1]["net"] - res_close.iloc[1]["close_fee"] - res_close.iloc[1]["close_impact"]
    )


# ---------------------------------------------------------------- 원장

def _ledger_pan(days, hi_mult=1.01, lo_mult=0.99, sym="A"):
    one = lambda v: pd.DataFrame({sym: v}, index=days)
    n = len(days)
    return {
        "vwap_exec": pd.DataFrame({sym: 100.0}, index=days.union([days[-1] + pd.Timedelta(days=1)])),
        "sigma_24h": one([0.01] * n), "qv_exec": one([1e9] * n), "qv_30d": one([7.2e11] * n),
        "fund_factor": one([0.0] * n), "mark_hi_25h": one([100.0 * hi_mult] * n), "mark_lo_25h": one([100.0 * lo_mult] * n),
    }


def test_ledger_without_positions_is_tokens_plus_idle_cash():
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger
    days = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    rates = pd.Series(0.0001, index=days)
    w = pd.DataFrame({"A": 0.0}, index=days)
    led = run_ledger(w, _ledger_pan(days), rates=rates, aum=1e7)
    # 순자산이 늘면 현금 목표(5%)도 커져 토큰 일부를 현금으로 바꾼다(이동 중 무이자). 차이는 아주 작아야 한다.
    expected = 0.95e7 * (1.0001 ** 30) + 0.05e7
    assert led["nav_end"].iloc[-1] == pytest.approx(expected, rel=1e-6)
    assert led["nav_end"].iloc[-1] <= expected
    assert led["custody"].sum() == 0.0 and not led["liquidated"].any()


def test_ledger_liquidates_when_short_squeeze_exceeds_collateral():
    from finda_perp.experiments.crypto_crowding_ledger import Brackets, run_ledger, HAIRCUT, LIQ_SLIP
    days = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    rates = pd.Series(0.0, index=days)
    w = pd.DataFrame({"BTCUSDT": [-0.5, 0.0]}, index=days)  # 순자산 50% 숏
    led = run_ledger(w, _ledger_pan(days, hi_mult=2.0, sym="BTCUSDT"), rates=rates, aum=1e7)  # 하루 중 2배 급등
    d0 = led.iloc[0]
    assert bool(d0["liquidated"])
    br = Brackets()
    mm = br.mm("BTCUSDT", 0.5e7 * 2.0)
    assert d0["strategy_pnl"] == pytest.approx(-0.5e7 - mm - LIQ_SLIP * 1e7)
    # 급등이 작으면 청산되지 않는다
    led2 = run_ledger(w, _ledger_pan(days, hi_mult=1.05, sym="BTCUSDT"), rates=rates, aum=1e7)
    assert not led2["liquidated"].any()


def test_bootstrap_helpers_behave_as_expected():
    from finda_perp.experiments.crypto_crowding_confirm import (circular_block_indices, es_gain_lower_bound,
                                                                hansen_spa_pvalue, mean_lower_bound)
    rng = np.random.default_rng(1)
    idx = circular_block_indices(10, 4, 3, rng)
    assert idx.shape == (3, 10)
    assert set(np.diff(idx[:, :4], axis=1).ravel() % 10) == {1}  # 블록 안은 연속(끝에서 처음으로 이어짐)
    n = 800
    good = rng.normal(0.002, 0.01, n)   # 평균이 분명히 양수
    zero = rng.normal(0.0, 0.01, n) - 0.0005
    assert mean_lower_bound(good, 5, reps=2000) > 0
    assert mean_lower_bound(zero, 5, reps=2000) < 0
    pt, lb = es_gain_lower_bound(zero, zero, 5, reps=500)
    assert pt == 0.0 and lb == pytest.approx(0.0)
    pt, lb = es_gain_lower_bound(zero, 0.5 * zero, 5, reps=500)  # 노출을 절반으로 줄이면 꼬리 손실도 절반
    assert pt > 0 and lb > 0
    noise = rng.normal(-0.0005, 0.01, (n, 6))
    assert hansen_spa_pvalue(noise, reps=1000) > 0.2
    assert hansen_spa_pvalue(np.column_stack([noise, good]), reps=1000) < 0.05


def test_capped_simulation_matches_uncapped_and_limits_trades():
    from finda_perp.experiments.crypto_crowding_capacity import simulate_capped
    rng = np.random.default_rng(3)
    days = pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC")
    allp = days.union([days[-1] + pd.Timedelta(days=1)])
    cols = ["A", "B", "C"]
    pan = {
        "vwap_exec": pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.03, (len(allp), 3)), axis=0)), index=allp, columns=cols),
        "sigma_24h": pd.DataFrame(0.01, index=days, columns=cols),
        "qv_exec": pd.DataFrame([[1e8, 2e5, 1e6]] * len(days), index=days, columns=cols),
        "qv_30d": pd.DataFrame(7.2e10, index=days, columns=cols),
        "fund_factor": pd.DataFrame(rng.normal(0, 0.001, (len(days), 3)), index=days, columns=cols),
        "tradable": pd.DataFrame(True, index=days, columns=cols),
    }
    w = pd.DataFrame(rng.choice([-0.3, 0.0, 0.3], (len(days), 3)), index=days, columns=cols)
    base = simulate(w, pan, fee_side=0.0002, aum=1e7)
    same = simulate_capped(w, pan, fee_side=0.0002, aum=1e7, cap=None)
    pd.testing.assert_series_equal(base["net"], same["net"])
    capped = simulate_capped(w, pan, fee_side=0.0002, aum=1e7, cap=0.10)
    assert (capped["part_max"].dropna() <= 0.10 + 1e-12).all()  # 하루 주문이 1시간 거래대금의 10%를 넘지 않는다
    assert capped["turnover"].sum() < capped["wanted"].sum()
    # 거래할 수 없는 날에는 제한 없이 모두 정리
    pan["tradable"].iloc[5:, 1] = False
    w2 = w.copy(); w2.iloc[5:, 1] = 0.0
    c2 = simulate_capped(w2, pan, fee_side=0.0002, aum=1e7, cap=0.10)
    assert c2["n_long"].iloc[6:].le(2).all() and c2["n_short"].iloc[6:].le(2).all()


def test_exchange_position_limits():
    from finda_perp.experiments.crypto_crowding_ledger import Brackets, run_ledger
    br = Brackets()
    # MYX 구간표: ~1만(10배), ~6만(5배), ~7만(4배), ~70만(3배), ~500만(2배), ~950만(1배)
    assert br.leverage_for("MYXUSDT", 50_000) == (5.0, 50_000)
    assert br.leverage_for("MYXUSDT", 180_000) == (3.0, 180_000)
    assert br.leverage_for("MYXUSDT", 6_000_000) == (1.0, 6_000_000)
    assert br.leverage_for("MYXUSDT", 20_000_000) == (1.0, 9_500_000)  # 1배 최대 금액까지만
    days = pd.date_range("2024-01-01", periods=5, freq="D", tz="UTC")
    rates = pd.Series(0.0, index=days)
    assert br.leverage_for("MYXUSDT", 5_000_000) == (2.0, 5_000_000)  # 구간 상한은 그 구간에 포함
    w = pd.DataFrame({"MYXUSDT": 0.55}, index=days)
    pan = _ledger_pan(days, sym="MYXUSDT")
    orig = run_ledger(w, pan, rates=rates, aum=1e7)
    lim = run_ledger(w, pan, rates=rates, aum=1e7, exchange_limits=True)
    # 550만 달러 포지션: 원래는 증거금 137.5만(4배), 한도 반영 시 1배 구간이라 550만
    assert orig["margin_need"].iloc[0] == pytest.approx(5.5e6 / 4)
    assert lim["margin_need"].iloc[0] == pytest.approx(5.5e6)
    assert lim["cut_gross"].iloc[0] == 0.0
    # 작은 포지션: 거래소 최소(4만 달러 → 5배 → 8천)가 우리 규칙(1만)보다 작으면 우리 규칙대로
    small = run_ledger(w * 0.004 / 0.55, pan, rates=rates, aum=1e7, exchange_limits=True)
    assert small["margin_need"].iloc[0] == pytest.approx(40_000 / 4)
    # 10만 달러 → 3배 → 3.33만이 우리 규칙(2.5만)보다 크면 거래소 최소대로
    mid = run_ledger(w * 0.01 / 0.55, pan, rates=rates, aum=1e7, exchange_limits=True)
    assert mid["margin_need"].iloc[0] == pytest.approx(100_000 / 3)
    big = run_ledger(w * 2.0, pan, rates=rates, aum=1e7, exchange_limits=True)  # 1,100만 달러 > 1배 최대 950만
    assert big["gross_usd"].iloc[0] == pytest.approx(9.5e6)
    assert big["cut_gross"].iloc[0] == pytest.approx(0.15)


# ---------------------------------------------------------------- Issue #4 회귀 테스트

def test_issue4_drifted_weight_includes_funding_and_costs():
    from finda_perp.experiments.crypto_crowding_capacity import simulate_capped
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger

    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    # 1) 순자산 100만, 롱 50만(w=0.5), 가격 불변, 펀딩 2%(롱 지불 1만) -> 다음 날 순자산 99만, 목표 50%면 5천 매도
    pan_flat = {
        "vwap_exec": pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx),
        "sigma_24h": pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=idx),
        "qv_exec": pd.DataFrame({"A": [1e9, 1e9, 1e9]}, index=idx),
        "qv_30d": pd.DataFrame({"A": [7.2e11, 7.2e11, 7.2e11]}, index=idx),
        "fund_factor": pd.DataFrame({"A": [0.02, 0.0, 0.0]}, index=idx),
        "tradable": pd.DataFrame({"A": [True, True, True]}, index=idx),
        "has_exec_bar": pd.DataFrame({"A": [True, True, True]}, index=idx),
        "mark_hi_25h": pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx),
        "mark_lo_25h": pd.DataFrame({"A": [100.0, 100.0, 100.0]}, index=idx),
    }
    w = pd.DataFrame({"A": [0.5, 0.5]}, index=idx[:2])
    res = simulate(w, pan_flat, fee_side=0.0, aum=1_000_000.0, close_at_end=False)
    assert res.iloc[1]["nav_start"] == pytest.approx(990_000.0)
    assert res.iloc[1]["turnover"] * res.iloc[1]["nav_start"] == pytest.approx(5_000.0)

    # 원장에서도 펀딩·수수료·수탁비 차감 후 순자산 기준으로 거래 금액이 계산되어야 한다
    led = run_ledger(w, pan_flat, oes=True, aum=1_000_000.0, fee_side=0.001,
                     rates=pd.Series(0.0, index=idx[:2]), close_at_end=False)
    exp_nav1 = 1_000_000.0 - 500.0 - 10_000.0 - led.iloc[0]["custody"]
    assert led.iloc[1]["nav_start"] == pytest.approx(exp_nav1)
    assert led.iloc[1]["cost"] == pytest.approx((500_000.0 - 0.5 * exp_nav1) * 0.001)

    # 2) 다음 날 체결을 0으로 제한하고 가격 10% 상승 -> 기존 50만 수량의 손익은 50,000달러(49,500 아님)
    pan_up = {**pan_flat, "vwap_exec": pd.DataFrame({"A": [100.0, 100.0, 110.0]}, index=idx),
              "qv_exec": pd.DataFrame({"A": [1e9, 0.0, 1e9]}, index=idx),
              "qv_30d": pd.DataFrame({"A": [7.2e11, 0.0, 7.2e11]}, index=idx)}
    cap0 = simulate_capped(w, pan_up, fee_side=0.0, aum=1_000_000.0, cap=0.05, close_at_end=False)
    assert cap0.iloc[1]["turnover"] == pytest.approx(0.0)
    assert cap0.iloc[1]["price"] * cap0.iloc[1]["nav_start"] == pytest.approx(50_000.0)


def test_issue4_ledger_separates_unsettled_redemption_from_available_margin():
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger

    days = pd.date_range("2024-01-02", periods=5, freq="D", tz="UTC")
    rates = pd.Series(0.0, index=days)
    w = pd.DataFrame({"MYXUSDT": 0.15}, index=days)
    pan = _ledger_pan(days, hi_mult=1.0, lo_mult=1.0, sym="MYXUSDT")
    led = run_ledger(w, pan, oes=False, aum=10_000_000.0, fee_side=0.0,
                     rates=rates, exchange_limits=True, close_at_end=False)
    d0 = led.iloc[0]
    # 0일차 가용 현금은 50만 달러뿐이므로 최소 증거금 75만이 필요한 150만 포지션이 전액 체결될 수 없다
    assert d0["gross_usd"] < 1_500_000.0
    assert d0["margin_need"] <= 500_000.0 + 1e-6
    assert d0["margin_cut_gross"] > 0.0
    assert d0["in_transit"] > 0.0
    # 환매 현금이 도착한 뒤(영업일 정산 완료)에는 목표 비중 15% 전액 보유 가능
    assert led.iloc[-1]["gross_usd"] == pytest.approx(0.15 * led.iloc[-1]["nav_start"])
    assert led.iloc[-1]["margin_cut_gross"] == pytest.approx(0.0)


def test_issue4_ledger_liquidates_after_funding_and_mark_drop():
    from finda_perp.experiments.crypto_crowding_ledger import Brackets, run_ledger

    days = pd.date_range("2024-01-02", periods=2, freq="D", tz="UTC")
    allp = days.union([days[-1] + pd.Timedelta(days=1)])
    rates = pd.Series(0.0, index=days)
    # 초기자본 1,000만, BTCUSDT 롱 1배(1,000만), OES 유효담보(250만)+현금(50만)=300만
    # 가격 100 -> 71, 펀딩 0.6%(6만 지급) -> 평가액 300만 - 6만 - 290만 = 4만 < 유지증거금 59,000 -> 청산
    pan = {
        "vwap_exec": pd.DataFrame({"BTCUSDT": [100.0, 71.0, 71.0]}, index=allp),
        "sigma_24h": pd.DataFrame({"BTCUSDT": [0.0, 0.0]}, index=days),
        "qv_exec": pd.DataFrame({"BTCUSDT": [1e12, 1e12]}, index=days),
        "qv_30d": pd.DataFrame({"BTCUSDT": [1e15, 1e15]}, index=days),
        "fund_factor": pd.DataFrame({"BTCUSDT": [0.006, 0.0]}, index=days),
        "mark_hi_25h": pd.DataFrame({"BTCUSDT": [100.0, 71.0]}, index=days),
        "mark_lo_25h": pd.DataFrame({"BTCUSDT": [71.0, 71.0]}, index=days),
    }
    br = Brackets()
    assert br.mm("BTCUSDT", 7_100_000.0) == pytest.approx(59_000.0)
    w = pd.DataFrame({"BTCUSDT": [1.0, 0.0]}, index=days)
    led = run_ledger(w, pan, oes=True, aum=10_000_000.0, fee_side=0.0, rates=rates, close_at_end=False)
    assert bool(led.iloc[0]["liquidated"])
    assert led.iloc[0]["margin_ratio_worst"] == pytest.approx(40_000.0 / 59_000.0, rel=1e-4)

    # 펀딩 지급만으로 유지증거금 미달 시에도 청산
    pan_fund_only = {**pan,
                     "vwap_exec": pd.DataFrame({"BTCUSDT": [100.0, 100.0, 100.0]}, index=allp),
                     "mark_lo_25h": pd.DataFrame({"BTCUSDT": [100.0, 100.0]}, index=days),
                     "fund_factor": pd.DataFrame({"BTCUSDT": [0.30, 0.0]}, index=days)}
    led_f = run_ledger(w, pan_fund_only, oes=True, aum=10_000_000.0, fee_side=0.0, rates=rates, close_at_end=False)
    assert bool(led_f.iloc[0]["liquidated"])

    # 양의 펀딩 수취가 장중 최악 가격 청산을 소급 구제하지 않아야 한다
    pan_pos_fund = {**pan,
                    "mark_lo_25h": pd.DataFrame({"BTCUSDT": [70.0, 71.0]}, index=days),
                    "fund_factor": pd.DataFrame({"BTCUSDT": [-0.05, 0.0]}, index=days)}
    led_p = run_ledger(w, pan_pos_fund, oes=True, aum=10_000_000.0, fee_side=0.0, rates=rates, close_at_end=False)
    assert bool(led_p.iloc[0]["liquidated"])


def test_issue4_missing_exec_bar_blocks_new_orders_and_holds_existing():
    from finda_perp.experiments.crypto_crowding_capacity import simulate_capped
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger

    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    # 0일차: 직전 24h 봉 있음(tradable=True), 체결봉만 없음(has_exec_bar=False), 직전 VWAP 100·거래대금 1,000만 이월
    # 1일차: 가격 110 관측. 참여율 상한 5%에서도 0일차 신규 매수 10만 달러가 체결되면 안 된다.
    pan = {
        "vwap_exec": pd.DataFrame({"A": [100.0, 110.0, 110.0]}, index=idx),
        "sigma_24h": pd.DataFrame({"A": [0.01, 0.01, 0.01]}, index=idx),
        "qv_exec": pd.DataFrame({"A": [1e7, 1e7, 1e7]}, index=idx),
        "qv_30d": pd.DataFrame({"A": [7.2e9, 7.2e9, 7.2e9]}, index=idx),
        "fund_factor": pd.DataFrame({"A": [0.0, 0.0, 0.0]}, index=idx),
        "tradable": pd.DataFrame({"A": [True, True, True]}, index=idx),
        "has_exec_bar": pd.DataFrame({"A": [False, True, True]}, index=idx),
        "mark_hi_25h": pd.DataFrame({"A": [110.0, 110.0, 110.0]}, index=idx),
        "mark_lo_25h": pd.DataFrame({"A": [100.0, 110.0, 110.0]}, index=idx),
    }
    w = pd.DataFrame({"A": [0.01, 0.0]}, index=idx[:2])
    for res in (
        simulate(w, pan, fee_side=0.0, aum=1e7, close_at_end=False),
        simulate_capped(w, pan, fee_side=0.0, aum=1e7, cap=0.05, close_at_end=False),
    ):
        assert res.iloc[0]["turnover"] == pytest.approx(0.0)
        assert res.iloc[0]["gross"] == pytest.approx(0.0)
        assert res.iloc[0]["net"] == pytest.approx(0.0)

    led = run_ledger(w, pan, oes=True, aum=1e7, fee_side=0.0, rates=pd.Series(0.0, index=idx[:2]), close_at_end=False)
    assert led.iloc[0]["gross_usd"] == pytest.approx(0.0)
    assert led.iloc[0]["strategy_pnl"] == pytest.approx(0.0)

    # 이미 보유 중인 종목은 체결봉이 빠진 날(tradable=True, has_exec_bar=False) 리밸런싱 없이 기존 수량 유지,
    # 폐지(tradable=False) 시에만 마지막 관측가로 정리
    pan_hold = {**pan,
                "has_exec_bar": pd.DataFrame({"A": [True, False, False]}, index=idx),
                "tradable": pd.DataFrame({"A": [True, True, False]}, index=idx)}
    w_hold = pd.DataFrame({"A": [0.20, 0.0, 0.0]}, index=idx)
    res_h = simulate(w_hold, pan_hold, fee_side=0.0, aum=1e7, close_at_end=False)
    assert res_h.iloc[1]["turnover"] == pytest.approx(0.0)
    assert res_h.iloc[1]["gross"] > 0.0
    assert res_h.iloc[2]["gross"] == pytest.approx(0.0)


def test_issue4_daily_from_hourly_missing_exec_bar_flag():
    px, prem, mark, met, fund = _synthetic(days=5)
    t0 = pd.Timestamp("2024-01-03", tz="UTC")
    px_gap = px.drop(index=[t0])
    out = daily_from_hourly(px_gap, prem, mark, met, fund)
    assert bool(out.loc[t0, "tradable"]) is True
    assert bool(out.loc[t0, "has_exec_bar"]) is False


def test_issue4_causal_stable_price_check_preserves_past_universe():
    from finda_perp.experiments import crypto_crowding_data as cd

    dates = pd.date_range("2021-03-01", "2021-08-01", freq="D")
    rows = []
    for d in dates:
        # PEGUSDT: 2021-03~04에는 5달러(비-스테이블), 2021-05부터 1달러에 고정 -> 전체 기간 비율은 낮지만 미래에는 1달러
        # 반대로 2021-03~04엔 5달러, 이후 2021-05~2022-12 600일간 1달러면 전체 기간 기준 >= 95%
        rows.append({"symbol": "BTCUSDT", "date": d, "close": 50_000.0, "quote_volume": 1e9})
        rows.append({"symbol": "PEGUSDT", "date": d, "close": 5.0 if d < pd.Timestamp("2021-05-01") else 1.0,
                     "quote_volume": 5e8})
    # 미래 3년치를 1달러로 추가해 전체 기간 stable_share >= 0.95로 만든다
    future_dates = pd.date_range("2021-08-02", "2024-12-31", freq="D")
    for d in future_dates:
        rows.append({"symbol": "BTCUSDT", "date": d, "close": 50_000.0, "quote_volume": 1e9})
        rows.append({"symbol": "PEGUSDT", "date": d, "close": 1.0, "quote_volume": 5e8})
    panel = pd.DataFrame(rows)
    assert cd.stable_price_check(panel).loc["PEGUSDT"] >= 0.95
    assert cd.stable_price_check(panel, as_of=pd.Timestamp("2021-05-01")).loc["PEGUSDT"] == 0.0
    life = cd.life_table(panel, panel["date"].max())
    uni = cd.build_universe(panel, life, {"BTCUSDT", "PEGUSDT"}, causal_stable=True,
                            first_month="2021-04-01", last_month="2024-12-01")
    m_apr = set(uni[uni["month"] == pd.Timestamp("2021-04-01").date()]["symbol"])
    m_may = set(uni[uni["month"] == pd.Timestamp("2021-05-01").date()]["symbol"])
    m_late = set(uni[uni["month"] == pd.Timestamp("2024-12-01").date()]["symbol"])
    assert "PEGUSDT" in m_apr and "PEGUSDT" in m_may
    assert "PEGUSDT" not in m_late


def test_issue4_audit_bankruptcy_halts_positions_and_returns():
    from finda_perp.experiments.crypto_crowding_capacity import simulate_capped
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger

    idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
    # 0일차 롱 2배에서 60% 하락(-120%) -> 파산 후 1·2일차에는 포지션과 손익이 모두 0으로 고정되어야 한다
    pan = {
        "vwap_exec": pd.DataFrame({"BTCUSDT": [100.0, 40.0, 80.0, 80.0]}, index=idx),
        "sigma_24h": pd.DataFrame({"BTCUSDT": [0.0, 0.0, 0.0, 0.0]}, index=idx),
        "qv_exec": pd.DataFrame({"BTCUSDT": [1e12, 1e12, 1e12, 1e12]}, index=idx),
        "qv_30d": pd.DataFrame({"BTCUSDT": [1e15, 1e15, 1e15, 1e15]}, index=idx),
        "fund_factor": pd.DataFrame({"BTCUSDT": [0.0, 0.0, 0.0, 0.0]}, index=idx),
        "mark_hi_25h": pd.DataFrame({"BTCUSDT": [100.0, 80.0, 80.0, 80.0]}, index=idx),
        "mark_lo_25h": pd.DataFrame({"BTCUSDT": [40.0, 40.0, 80.0, 80.0]}, index=idx),
    }
    w = pd.DataFrame({"BTCUSDT": [2.0, 1.0, 1.0]}, index=idx[:3])
    for res in (
        simulate(w, pan, fee_side=0.0, aum=1e6, close_at_end=False),
        simulate_capped(w, pan, fee_side=0.0, aum=1e6, cap=None, close_at_end=False),
    ):
        assert res.iloc[0]["net"] == pytest.approx(-1.0)
        assert res.iloc[1]["nav_start"] == pytest.approx(0.0)
        assert res.iloc[1]["gross"] == pytest.approx(0.0)
        assert res.iloc[1]["net"] == pytest.approx(0.0)
        assert res.iloc[2]["net"] == pytest.approx(0.0)

    # 원장에서도 음수 순자산 이후 신규 포지션의 부호가 뒤집히지 않아야 한다
    pan_crash = {**pan,
                 "vwap_exec": pd.DataFrame({"BTCUSDT": [100.0, 10.0, 20.0, 20.0]}, index=idx),
                 "mark_lo_25h": pd.DataFrame({"BTCUSDT": [10.0, 10.0, 20.0, 20.0]}, index=idx)}
    w_big = pd.DataFrame({"BTCUSDT": [2.0, 0.5, 0.5]}, index=idx[:3])
    led = run_ledger(w_big, pan_crash, oes=True, aum=1e6, fee_side=0.0,
                     rates=pd.Series(0.0, index=idx[:3]), close_at_end=False)
    assert led.iloc[0]["nav_end"] <= 0.0
    assert led.iloc[1]["gross_usd"] == pytest.approx(0.0)
    assert led.iloc[1]["strategy_pnl"] == pytest.approx(0.0)


def test_issue4_audit_intraday_funding_outflow_and_priority():
    from finda_perp.experiments.crypto_crowding_ledger import Brackets, LIQ_SLIP, run_ledger

    # 1) 오전 +30% 지불, 오후 -30% 수취(일 합산 fund_factor=0) -> fund_cum_max=+0.30으로 청산 포착
    px, prem, mark, met, fund = _synthetic(days=4)
    d2 = pd.Timestamp("2024-01-02", tz="UTC")
    fund = pd.DataFrame({
        "calc_time": [d2 + pd.Timedelta(hours=8), d2 + pd.Timedelta(hours=16)],
        "funding_interval_hours": [8, 8],
        "last_funding_rate": [0.30, -0.30],
    })
    out = daily_from_hourly(px, prem, mark, met, fund)
    assert out.loc[d2, "fund_factor"] == pytest.approx(0.0, abs=0.05)
    assert out.loc[d2, "fund_cum_max"] > 0.25

    # 2) liq_fund와 liq_worst가 동시 참이면 펀딩 시점 청산이 우선되어 이후 가격 급락이 이중 가산되지 않아야 한다
    days = pd.date_range("2024-01-02", periods=2, freq="D", tz="UTC")
    allp = days.union([days[-1] + pd.Timedelta(days=1)])
    pan = {
        "vwap_exec": pd.DataFrame({"BTCUSDT": [100.0, 70.0, 70.0]}, index=allp),
        "sigma_24h": pd.DataFrame({"BTCUSDT": [0.0, 0.0]}, index=days),
        "qv_exec": pd.DataFrame({"BTCUSDT": [1e12, 1e12]}, index=days),
        "qv_30d": pd.DataFrame({"BTCUSDT": [1e15, 1e15]}, index=days),
        "fund_factor": pd.DataFrame({"BTCUSDT": [0.0, 0.0]}, index=days),
        "fund_cum_max": pd.DataFrame({"BTCUSDT": [0.30, 0.0]}, index=days),
        "fund_cum_min": pd.DataFrame({"BTCUSDT": [0.0, 0.0]}, index=days),
        "mark_hi_25h": pd.DataFrame({"BTCUSDT": [100.0, 70.0]}, index=days),
        "mark_lo_25h": pd.DataFrame({"BTCUSDT": [70.0, 70.0]}, index=days),
    }
    w = pd.DataFrame({"BTCUSDT": [1.0, 0.0]}, index=days)
    led = run_ledger(w, pan, oes=True, aum=1e7, fee_side=0.0, rates=pd.Series(0.0, index=days), close_at_end=False)
    br = Brackets()
    mm_entry = br.mm("BTCUSDT", 1e7)
    assert bool(led.iloc[0]["liquidated"])
    assert led.iloc[0]["strategy_pnl"] == pytest.approx(-3e6 - mm_entry - LIQ_SLIP * 1e7)


def test_issue4_audit_margin_scaling_finds_interior_feasible_and_uses_causal_q():
    from finda_perp.experiments.crypto_crowding_ledger import run_ledger

    days = pd.date_range("2024-01-02", periods=2, freq="D", tz="UTC")
    allp = days.union([days[-1] + pd.Timedelta(days=1)])
    # 0일차: MYXUSDT 15% 목표, oes=False, qv_exec만 크게 바꿔도(00:00~01:00 미래 거래대금)
    # 00:00 주문 승인 크기(gross_usd)는 사전 30일 거래대금(qv_30d)만 쓰므로 동일해야 한다
    base_pan = {
        "vwap_exec": pd.DataFrame({"MYXUSDT": [100.0, 100.0, 100.0]}, index=allp),
        "sigma_24h": pd.DataFrame({"MYXUSDT": [0.02, 0.02]}, index=days),
        "qv_exec": pd.DataFrame({"MYXUSDT": [1e6, 1e6]}, index=days),
        "qv_30d": pd.DataFrame({"MYXUSDT": [7.2e9, 7.2e9]}, index=days),
        "fund_factor": pd.DataFrame({"MYXUSDT": [0.0, 0.0]}, index=days),
        "mark_hi_25h": pd.DataFrame({"MYXUSDT": [100.0, 100.0]}, index=days),
        "mark_lo_25h": pd.DataFrame({"MYXUSDT": [100.0, 100.0]}, index=days),
    }
    alt_pan = {**base_pan, "qv_exec": pd.DataFrame({"MYXUSDT": [1e10, 1e10]}, index=days)}
    w = pd.DataFrame({"MYXUSDT": [0.15, 0.15]}, index=days)
    r1 = run_ledger(w, base_pan, oes=False, aum=1e7, fee_side=0.0002,
                    rates=pd.Series(0.0, index=days), exchange_limits=True, close_at_end=False)
    r2 = run_ledger(w, alt_pan, oes=False, aum=1e7, fee_side=0.0002,
                    rates=pd.Series(0.0, index=days), exchange_limits=True, close_at_end=False)
    assert r1.iloc[0]["gross_usd"] == pytest.approx(r2.iloc[0]["gross_usd"])
    assert r1.iloc[0]["gross_usd"] < 1.5e6
