"""무기한선물 롱숏 + 국채토큰 담보(OES) 원장, 교차증거금. 규칙은 docs/crypto_crowding/ledger_design.md.

    python -m finda_perp.experiments.crypto_crowding_ledger explore   # 탐색 구간에서 원장 시험

모든 금액은 달러. 하루 단위로 계산하고, 청산은 하루 중 최악 가격이 동시에 왔다고 보는 보수적 점검이다.
"""

from __future__ import annotations

import datetime as dt
import json
import sys

import numpy as np
import pandas as pd

from finda_perp.collateral.calendar import build_fedwire_open_dates, next_redemption_settlement_et
from finda_perp.experiments import crypto_crowding_backtest as bt
from finda_perp.experiments import crypto_crowding_protocol as P
from finda_perp.experiments.crypto_crowding_features import load_features
from finda_perp.experiments.crypto_dynamic_collateral import load_strict_causal_dtb3_hourly

BRACKETS_FILE = bt.cd.ROOT / "data/manifests/binance_mmr_brackets_crowding_2026-12-21.json"
OUT = bt.OUT
CASH_TARGET = 0.05
CASH_SWEEP_MULT = 1.5
ACCOUNT_LEVERAGE = 4.0  # 맡길 증거금 = 총노출 / 4
HAIRCUT = 0.02
CUSTODY_ANN = 0.0025
TOKEN_FEE_ANN = 0.0020
LIQ_SLIP = 0.001  # configs/crypto_arb.toml 의 liq_slip


class Brackets:
    """유지증거금 = 명목 x 유지증거금률 - 누적 공제액(구간표). 없는 코인은 가장 보수적인 표."""

    def __init__(self, path=BRACKETS_FILE):
        raw = json.loads(path.read_text())["brackets"]
        self.tables = {s: sorted(t, key=lambda b: b["floor"]) for s, t in raw.items()}

        def mmr_at(t, x):
            for b in t:
                if b["floor"] <= x < b["cap"]:
                    return b["mmr"]
            return t[-1]["mmr"]

        self.fallback_symbol = max(self.tables, key=lambda s: mmr_at(self.tables[s], 500_000.0))
        self.fallback = self.tables[self.fallback_symbol]

    def leverage_for(self, symbol: str, notional: float) -> tuple[float, float]:
        """이 금액을 들 수 있는 가장 높은 레버리지와 실제로 들 수 있는 금액.
        금액이 들어가는 구간의 최대 레버리지를 쓴다. 1배로도 최대 금액을 넘으면 최대 금액까지만 든다."""
        t = self.tables.get(symbol, self.fallback)
        x = abs(notional)
        ok = [b["max_lev"] for b in t if b["cap"] >= x]
        if ok:
            return float(max(ok)), x
        top = max(t, key=lambda b: b["cap"])
        return float(top["max_lev"]), float(top["cap"])

    def mm(self, symbol: str, notional: float) -> float:
        t = self.tables.get(symbol, self.fallback)
        x = abs(notional)
        for b in t:
            if b["floor"] <= x < b["cap"]:
                return x * b["mmr"] - b["cum"]
        b = t[-1]
        return x * b["mmr"] - b["cum"]


def token_daily_rates(days: pd.DatetimeIndex) -> pd.Series:
    """국채토큰 하루 수익률 = (1 + max(DTB3 - 20bp, 0))^(1/365) - 1. DTB3는 H.15 공표 이후 값만."""
    dtb3 = load_strict_causal_dtb3_hourly(days)
    return np.expm1(np.log1p((dtb3 - TOKEN_FEE_ANN).clip(lower=0.0)) / 365.0)


def _arrival(t: pd.Timestamp, fed: pd.DatetimeIndex) -> pd.Timestamp:
    et = next_redemption_settlement_et(t.to_pydatetime(), fed)
    return pd.Timestamp(et).tz_convert("UTC")


def _margin_requirement(wi: np.ndarray, nav0: float, cols: list[str], br: Brackets,
                        exchange_limits: bool) -> tuple[float, float]:
    """(필요 증거금, 거래소 최소 증거금) 달러. 거래소 최소 증거금은 exchange_limits=True일 때 계산."""
    if nav0 <= 0.0:
        return 0.0, 0.0
    gross_usd = float(np.abs(wi).sum()) * nav0
    exch_min = 0.0
    if exchange_limits:
        for j in np.flatnonzero(wi != 0.0):
            notional = abs(float(wi[j])) * nav0
            L, _ = br.leverage_for(cols[j], notional)
            exch_min += notional / L
    return max(gross_usd / ACCOUNT_LEVERAGE, exch_min), exch_min


def _trade_cost_usd(w_pre: np.ndarray, wi: np.ndarray, Si: np.ndarray, Qi: np.ndarray,
                    nav0: float, fee_side: float) -> float:
    if nav0 <= 0.0:
        return 0.0
    trade = np.abs(wi - w_pre)
    trade_usd = trade * nav0
    with np.errstate(divide="ignore", invalid="ignore"):
        part = np.where(trade_usd > 0.0, trade_usd / Qi, 0.0)
    part = np.where(np.isfinite(part) & (part > 0.0), part, 0.0)
    fee = float(trade.sum() * fee_side)
    impact = float(np.sum(trade * P.IMPACT_HALF * P.IMPACT_Y * Si * np.sqrt(part)))
    return (fee + impact) * nav0


def run_ledger(w: pd.DataFrame, pan: dict[str, pd.DataFrame], oes: bool = True, aum: float = P.AUM_USD,
               fee_side: float = P.BASE_FEE_SIDE, brackets: Brackets | None = None,
               rates: pd.Series | None = None, exchange_limits: bool = False,
               close_at_end: bool = True) -> pd.DataFrame:
    """exchange_limits=True면 코인별 포지션 한도를 반영한다(ledger_design.md 변경 기록).
    - 주문 시점 가용 증거금(미도착 환매금 pend 제외)을 먼저 확인해 부족분은 감액한다.
    - 체결봉이 없는 코인은 신규 주문·리밸런싱을 차단한다.
    - 청산 판정은 펀딩 지급 직후, 펀딩 반영 최악 mark, 일말 평가 시점을 모두 점검한다.
    """
    days, cols = w.index, list(w.columns)
    a = bt.strategy_arrays(w, pan)
    vw = pan["vwap_exec"].reindex(index=days, columns=cols).to_numpy()
    hi = pan["mark_hi_25h"].reindex(index=days, columns=cols).to_numpy()
    lo = pan["mark_lo_25h"].reindex(index=days, columns=cols).to_numpy()
    rate = (token_daily_rates(days) if rates is None else rates.reindex(days)).to_numpy()
    fed = build_fedwire_open_dates(str((days[0] - pd.Timedelta(days=10)).date()), str((days[-1] + pd.Timedelta(days=40)).date()))
    br = brackets or Brackets()

    tok, cash = aum * (1 - CASH_TARGET), aum * CASH_TARGET
    pend: list[tuple[pd.Timestamp, str, float]] = []
    pos_usd_prev = np.zeros(len(cols))
    r_prev = np.zeros(len(cols))
    last_i = len(days) - 1
    rows = []
    for i, t in enumerate(days):
        # 1) 도착
        keep = []
        for at, kind, amt in pend:
            if at <= t:
                if kind == "cash":
                    cash += amt
                else:
                    tok += amt
            else:
                keep.append((at, kind, amt))
        pend = keep
        nav0 = tok + cash + sum(x[2] for x in pend)
        if nav0 <= 0.0:
            # 순자산이 0 이하로 파산한 뒤에는 신규·이월 포지션을 모두 중단한다
            interest = tok * rate[i]
            tok += interest
            nav1 = tok + cash + sum(x[2] for x in pend)
            rows.append({"T": t, "nav_start": nav0, "nav_end": nav1, "ret": 0.0,
                         "strategy_pnl": 0.0, "cost": 0.0, "close_cost": 0.0,
                         "interest": interest, "custody": 0.0,
                         "cash": cash, "tokens": tok, "pledged": 0.0, "in_transit": sum(x[2] for x in pend),
                         "gross_usd": 0.0, "margin_ratio_worst": np.nan, "liquidated": False,
                         "margin_need": 0.0, "exchange_min_margin": 0.0,
                         "target_gross": float(np.abs(a["W"][i]).sum()),
                         "cut_gross": float(np.abs(a["W"][i]).sum()),
                         "margin_cut_gross": float(np.abs(a["W"][i]).sum())})
            pos_usd_prev = np.zeros(len(cols))
            r_prev = np.zeros(len(cols))
            continue

        w_pre = pos_usd_prev * (1.0 + r_prev) / nav0

        # 2) 거래: 체결봉 규칙 -> 거래소 코인별 최대 금액 -> 주문 시점 가용 증거금(미도착 환매금 제외, 사전 유동성 기준) 확인
        exec_mask = a["trad"][i] & a["has_exec"][i]
        wi = bt.apply_exec_rules(w_pre, a["W"][i], a["trad"][i], a["has_exec"][i]).copy()
        cut = 0.0
        if exchange_limits:
            for j in np.flatnonzero(exec_mask & (wi != 0.0)):
                _, ok_usd = br.leverage_for(cols[j], wi[j] * nav0)
                if ok_usd < abs(wi[j]) * nav0:
                    cut += abs(wi[j]) - ok_usd / nav0
                    wi[j] = np.sign(wi[j]) * ok_usd / nav0

        desired_margin_need, _ = _margin_requirement(wi, nav0, cols, br, exchange_limits)
        # 주문 승인 시점(00:00)에는 00:00~01:00 실현 거래대금이 아닌 직전 30일 시간평균 거래대금으로 비용을 추정한다
        q_est = np.where(np.isfinite(a["Q_causal"][i]) & (a["Q_causal"][i] > 0.0), a["Q_causal"][i], a["Q"][i])

        def _margin_slack(w_cand: np.ndarray) -> tuple[bool, float, float]:
            c_usd = _trade_cost_usd(w_pre, w_cand, a["S"][i], q_est, nav0, fee_side)
            avail = (cash - c_usd + (1.0 - HAIRCUT) * tok) if oes else (cash - c_usd)
            m_need, _ = _margin_requirement(w_cand, nav0, cols, br, exchange_limits)
            feasible = (avail >= -1e-9) and (m_need <= avail + 1e-9)
            return feasible, avail - m_need, m_need

        margin_cut = 0.0
        ok_target, _, _ = _margin_slack(wi)
        if not ok_target:
            # 기존 보유분(w_pre)이 있으면 s=0 방향 거래비용이 오히려 커질 수 있으므로 격자 탐색 + 국소 이분법 사용
            grid = np.linspace(0.0, 1.0, 41)
            best_s: float | None = None
            best_idx = -1
            for k_idx, s_val in enumerate(grid):
                ok_s, _, _ = _margin_slack(np.where(exec_mask, s_val * wi, wi))
                if ok_s:
                    best_s = float(s_val)
                    best_idx = k_idx
            if best_s is not None:
                lo_s = best_s
                hi_s = float(grid[best_idx + 1]) if best_idx + 1 < len(grid) else 1.0
                for _ in range(35):
                    mid = 0.5 * (lo_s + hi_s)
                    if _margin_slack(np.where(exec_mask, mid * wi, wi))[0]:
                        lo_s = mid
                    else:
                        hi_s = mid
                wi_new = np.where(exec_mask, lo_s * wi, wi)
            else:
                # 0~1 스케일 중 가능 해가 없으면 w_pre 유지 및 w_pre->wi 부분 체결 후보까지 점검해 증거금 부족을 최소화
                cand_list = [np.where(exec_mask, 0.0, wi), np.where(exec_mask, w_pre, wi)]
                for a_val in np.linspace(0.05, 0.95, 19):
                    cand_list.append(np.where(exec_mask, w_pre + a_val * (wi - w_pre), wi))
                feasible_cands = [c for c in cand_list if _margin_slack(c)[0]]
                if feasible_cands:
                    wi_new = min(feasible_cands, key=lambda c: float(np.abs(c - wi).sum()))
                else:
                    wi_new = max(cand_list, key=lambda c: (_margin_slack(c)[1], -_margin_slack(c)[2]))
            margin_cut = max(float(np.abs(wi[exec_mask]).sum() - np.abs(wi_new[exec_mask]).sum()), 0.0)
            cut += margin_cut
            wi = wi_new

        d = bt.day_step(w_pre, wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], nav0, fee_side)
        cost = (d["fee"] + d["impact"]) * nav0
        cash -= cost
        gross_usd = d["gross"] * nav0

        # 3) 담보와 현금 맞추기 (맡기지 않은 토큰부터 환매, 주문 가능 증거금을 훼손하는 스윕 금지)
        margin_need, exch_min = _margin_requirement(wi, nav0, cols, br, exchange_limits)
        if oes:
            needed_pledge = max(margin_need, margin_need - cash)
            pledged = min(needed_pledge / (1.0 - HAIRCUT), tok)
            cash_needed_for_margin = max(margin_need - (1.0 - HAIRCUT) * pledged, 0.0)
        else:
            pledged = 0.0
            cash_needed_for_margin = margin_need
        target = max(CASH_TARGET * nav0 + (0.0 if oes else max(margin_need, desired_margin_need)),
                     cash_needed_for_margin)
        incoming = sum(x[2] for x in pend if x[1] == "cash")
        if cash + incoming < target:
            redeemable = max(tok - pledged, 0.0) if oes else tok
            amt = min(target - cash - incoming, redeemable)
            if amt > 0.0:
                tok -= amt
                pend.append((_arrival(t, fed), "cash", amt))
        elif cash > CASH_SWEEP_MULT * target:
            sweep_floor = max(target, cash_needed_for_margin)
            amt = max(cash - sweep_floor, 0.0)
            if amt > 0.0:
                cash -= amt
                pend.append((_arrival(t, fed), "tok", amt))

        # 4) 보수적 청산 점검: 일중 누적 펀딩 최악 유출(오전 지급이 오후 수취에 가려지지 않음), 펀딩 반영 최악 mark, 일말 평가
        notional = wi * nav0
        with np.errstate(divide="ignore", invalid="ignore"):
            move = np.where(wi > 0, lo[i] / vw[i] - 1.0, np.where(wi < 0, hi[i] / vw[i] - 1.0, 0.0))
        move = np.where(np.isfinite(move), move, 0.0)
        worst_pnl = float(np.sum(np.minimum(notional * move, 0.0)))
        worst_notional = np.abs(notional) * np.maximum(1.0 + move, 0.0)
        end_notional = np.abs(notional) * np.maximum(1.0 + a["R"][i], 0.0)
        held = np.flatnonzero(wi != 0)
        mm_entry = float(sum(br.mm(cols[j], abs(notional[j])) for j in held))
        mm_worst = float(sum(br.mm(cols[j], worst_notional[j]) for j in held))
        mm_end = float(sum(br.mm(cols[j], end_notional[j]) for j in held))

        funding_pnl = d["funding"] * nav0
        price_pnl = d["price"] * nav0
        # 롱은 F_cum_max(>=0) 지불, 숏은 F_cum_min(<=0) 지불 -> 최악 일중 누적 펀딩 손익(<=0)
        worst_fund_vec = np.where(wi > 0.0, -wi * a["F_cum_max"][i], np.where(wi < 0.0, -wi * a["F_cum_min"][i], 0.0))
        worst_fund = min(float(np.sum(worst_fund_vec) * nav0), min(funding_pnl, 0.0))
        base_eq = cash + (1.0 - HAIRCUT) * pledged
        eq_post_fund = base_eq + worst_fund
        eq_worst = base_eq + worst_fund + worst_pnl
        eq_end = base_eq + funding_pnl + price_pnl

        ratios = []
        if mm_entry > 0.0:
            ratios.append(eq_post_fund / mm_entry)
        if mm_worst > 0.0:
            ratios.append(eq_worst / mm_worst)
        if mm_end > 0.0:
            ratios.append(eq_end / mm_end)
        ratio = min(ratios) if ratios else np.inf

        liq_fund = mm_entry > 0.0 and eq_post_fund < mm_entry
        liq_worst = mm_worst > 0.0 and eq_worst < mm_worst
        liq_end = mm_end > 0.0 and eq_end < mm_end
        liquidated = liq_fund or liq_worst or liq_end
        if liquidated:
            if liq_fund:
                # 펀딩 정산만으로 이미 청산된 경우 이후 가격 하락 손실을 이중 반영하지 않는다
                strat_pnl = worst_fund - mm_entry - LIQ_SLIP * float(np.abs(notional[held]).sum())
            elif liq_worst:
                strat_pnl = worst_fund + worst_pnl - mm_worst - LIQ_SLIP * float(worst_notional[held].sum())
            else:
                strat_pnl = funding_pnl + price_pnl - mm_end - LIQ_SLIP * float(end_notional[held].sum())
        else:
            strat_pnl = price_pnl + funding_pnl
        cash += strat_pnl

        close_cost = 0.0
        if close_at_end and i == last_i and not liquidated:
            _, c_fee, c_imp, _ = bt.terminal_close_costs(wi, a["R"][i], a["S_end"], a["Q_end"], nav0, fee_side)
            close_cost = (c_fee + c_imp) * nav0
            cash -= close_cost
            cost += close_cost

        # 5) 토큰 이자와 수탁비
        interest = tok * rate[i]
        custody = pledged * CUSTODY_ANN / 365.0
        tok += interest - custody

        nav1 = tok + cash + sum(x[2] for x in pend)
        rows.append({"T": t, "nav_start": nav0, "nav_end": nav1, "ret": (nav1 / nav0 - 1.0) if nav0 > 0 else 0.0,
                     "strategy_pnl": strat_pnl, "cost": cost, "close_cost": close_cost,
                     "interest": interest, "custody": custody,
                     "cash": cash, "tokens": tok, "pledged": pledged, "in_transit": sum(x[2] for x in pend),
                     "gross_usd": gross_usd, "margin_ratio_worst": ratio, "liquidated": liquidated,
                     "margin_need": margin_need, "exchange_min_margin": exch_min,
                     "target_gross": float(np.abs(a["W"][i]).sum()), "cut_gross": cut,
                     "margin_cut_gross": margin_cut})
        pos_usd_prev = np.zeros(len(cols)) if liquidated else (wi * nav0)
        r_prev = np.zeros(len(cols)) if liquidated else a["R"][i]
    return pd.DataFrame(rows).set_index("T")


def passive(days: pd.DatetimeIndex, aum: float = P.AUM_USD) -> pd.Series:
    r = token_daily_rates(days)
    return aum * np.cumprod(1.0 + r)


def ledger_summary(led: pd.DataFrame, pas: pd.Series, aum: float = P.AUM_USD) -> dict:
    yrs = len(led) / 365.0
    nav = led["nav_end"]
    cagr = (nav.iloc[-1] / aum) ** (1 / yrs) - 1
    cagr_p = (pas.iloc[-1] / aum) ** (1 / yrs) - 1
    dd = (nav / nav.cummax() - 1).min()
    return {
        "cagr_pct": 100 * cagr, "passive_cagr_pct": 100 * cagr_p, "diff_vs_passive_pp": 100 * (cagr - cagr_p),
        "max_dd_pct": 100 * dd, "liquidations": int(led["liquidated"].sum()),
        "min_margin_ratio_worst": float(led["margin_ratio_worst"].replace(np.inf, np.nan).min()),
        "strategy_pnl_pct_of_aum": 100 * led["strategy_pnl"].sum() / aum,
        "cost_pct_of_aum": 100 * led["cost"].sum() / aum,
        "interest_pct_of_aum": 100 * led["interest"].sum() / aum,
        "custody_pct_of_aum": 100 * led["custody"].sum() / aum,
        "avg_cash_pct": 100 * float((led["cash"] / led["nav_end"]).mean()),
        "min_cash_pct": 100 * float((led["cash"] / led["nav_end"]).min()),
        "avg_pledged_pct": 100 * float((led["pledged"] / led["nav_end"]).mean()),
        "avg_margin_need_pct": 100 * float((led["margin_need"] / led["nav_start"]).mean()),
        "effective_leverage": float(led["gross_usd"].sum() / led["margin_need"].sum()) if led["margin_need"].sum() > 0 else np.nan,
        "exchange_min_binds_days_pct": 100 * float((led["exchange_min_margin"] > led["gross_usd"] / ACCOUNT_LEVERAGE + 1e-6).mean()),
        "cut_pct_of_target": 100 * float(led["cut_gross"].sum() / led["target_gross"].sum()) if led["target_gross"].sum() > 0 else 0.0,
    }


def main_weights(feat: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp):
    days = pd.date_range(start.floor("D"), end.floor("D"), freq="D", tz="UTC")
    pan = bt.build_panels(feat, start, end)
    sig = bt.signals(pan)
    p = bt.daily_portfolios(sig["acct_ratio"].reindex(days))
    return bt.target_weights(p, 7, pan["tradable"].reindex(days)), pan, days


def run_explore() -> None:
    feat = load_features()
    w, pan, days = main_weights(feat, P.EXPLORE_START, P.EXPLORE_END)
    pas = passive(days)
    out = {}
    for name, oes in (("OES", True), ("무이자 USDT 증거금", False)):
        led = run_ledger(w, pan, oes=oes)
        led.to_csv(OUT / f"ledger_explore_{'oes' if oes else 'usdt'}.csv")
        out[name] = ledger_summary(led, pas)
    zero = run_ledger(w * 0.0, pan, oes=True)
    out["포지션 없음(현금 5%만)"] = ledger_summary(zero, pas)
    table = pd.DataFrame(out).T
    table.to_csv(OUT / "ledger_explore_summary.csv")
    print(table.round(3).to_string())


def main(argv: list[str]) -> None:
    if len(argv) > 1 and argv[1] == "explore":
        run_explore()
    else:
        raise SystemExit("사용법: explore")


if __name__ == "__main__":
    main(sys.argv)
