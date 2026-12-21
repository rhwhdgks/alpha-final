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


def run_ledger(w: pd.DataFrame, pan: dict[str, pd.DataFrame], oes: bool = True, aum: float = P.AUM_USD,
               fee_side: float = P.BASE_FEE_SIDE, brackets: Brackets | None = None,
               rates: pd.Series | None = None, exchange_limits: bool = False) -> pd.DataFrame:
    """exchange_limits=True면 코인별 포지션 한도를 반영한다(ledger_design.md 변경 기록). 기본값은 원래 규칙."""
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
    w_prev = np.zeros(len(cols))
    r_prev = np.zeros(len(cols))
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

        # 2) 거래
        wi = a["W"][i]
        held_t = np.flatnonzero(wi != 0)
        lev = np.ones(len(cols))
        cut = 0.0
        if exchange_limits and held_t.size:
            wi = wi.copy()
            for j in held_t:
                L, ok_usd = br.leverage_for(cols[j], wi[j] * nav0)
                lev[j] = L
                if ok_usd < abs(wi[j]) * nav0:
                    cut += abs(wi[j]) - ok_usd / nav0
                    wi[j] = np.sign(wi[j]) * ok_usd / nav0
        d = bt.day_step(bt.drifted(w_prev, r_prev), wi, a["R"][i], a["S"][i], a["Q"][i], a["F"][i], nav0, fee_side)
        cost = (d["fee"] + d["impact"]) * nav0
        cash -= cost
        gross_usd = d["gross"] * nav0

        # 3) 담보와 현금 맞추기
        # 거래소 최소 증거금(허용되는 가장 높은 레버리지 기준)은 최소 기준이다. 우리 규칙(총노출 / 4)보다 클 때만 더 맡긴다.
        exch_min = float(np.sum(np.abs(wi[held_t]) * nav0 / lev[held_t])) if (exchange_limits and held_t.size) else 0.0
        margin_need = max(gross_usd / ACCOUNT_LEVERAGE, exch_min)
        pledged = min(margin_need / (1 - HAIRCUT), tok) if oes else 0.0
        target = CASH_TARGET * nav0 + (0.0 if oes else margin_need)
        incoming = sum(x[2] for x in pend if x[1] == "cash")
        if cash + incoming < target:
            amt = min(target - cash - incoming, tok)
            tok -= amt
            pend.append((_arrival(t, fed), "cash", amt))
            if oes:
                pledged = min(pledged, tok)
        elif cash > CASH_SWEEP_MULT * target:
            amt = cash - target
            cash -= amt
            pend.append((_arrival(t, fed), "tok", amt))

        # 4) 보수적 청산 점검: 모든 코인의 최악 가격이 동시에
        notional = wi * nav0
        with np.errstate(divide="ignore", invalid="ignore"):
            move = np.where(wi > 0, lo[i] / vw[i] - 1.0, np.where(wi < 0, hi[i] / vw[i] - 1.0, 0.0))
        move = np.where(np.isfinite(move), move, 0.0)
        worst_pnl = float(np.sum(np.minimum(notional * move, 0.0)))
        worst_notional = np.abs(notional) * (1.0 + move)
        held = np.flatnonzero(wi != 0)
        mm_worst = float(sum(br.mm(cols[j], worst_notional[j]) for j in held))
        equity_worst = cash + (1 - HAIRCUT) * pledged + worst_pnl
        ratio = equity_worst / mm_worst if mm_worst > 0 else np.inf
        liquidated = mm_worst > 0 and equity_worst < mm_worst
        if liquidated:
            strat_pnl = worst_pnl - mm_worst - LIQ_SLIP * float(worst_notional[held].sum())
        else:
            strat_pnl = (d["price"] + d["funding"]) * nav0
        cash += strat_pnl

        # 5) 토큰 이자와 수탁비
        interest = tok * rate[i]
        custody = pledged * CUSTODY_ANN / 365.0
        tok += interest - custody

        nav1 = tok + cash + sum(x[2] for x in pend)
        rows.append({"T": t, "nav_start": nav0, "nav_end": nav1, "ret": nav1 / nav0 - 1.0,
                     "strategy_pnl": strat_pnl, "cost": cost, "interest": interest, "custody": custody,
                     "cash": cash, "tokens": tok, "pledged": pledged, "in_transit": sum(x[2] for x in pend),
                     "gross_usd": gross_usd, "margin_ratio_worst": ratio, "liquidated": liquidated,
                     "margin_need": margin_need, "exchange_min_margin": exch_min,
                     "target_gross": float(np.abs(a["W"][i]).sum()), "cut_gross": cut})
        w_prev = np.zeros(len(cols)) if liquidated else wi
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
