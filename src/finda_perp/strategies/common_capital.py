"""Event-time paired spot/perp carry with one spendable treasury and isolated shorts."""

from __future__ import annotations

import datetime
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from finda_perp.strategies.equity_carry_sim import next_equity_settlement_time


class _Treasury:
    def __init__(
        self,
        symbols,
        equities,
        buffer,
        margin_haircut=0.0,
        margin_yield_equities=True,
        mmr_brackets=None,
        aum_usd=0.0,
        on_ledger_impact_aum=0.0,
        impact_y=0.7,
        release_collateral_to_token_when_wire_closed=False,
    ):
        self.symbols = np.array(symbols)
        self.equity = np.array([s in equities for s in symbols])
        self.buffer = float(buffer)
        self.mmr_brackets = mmr_brackets
        self.aum_usd = float(aum_usd)
        self.on_ledger_impact_aum = float(on_ledger_impact_aum)
        self.impact_y = float(impact_y)
        self.release_collateral_to_token_when_wire_closed = bool(release_collateral_to_token_when_wire_closed)
        # Apply OES haircut only to assets eligible for tokenized-treasury margin collateral.
        self.haircut = np.where(self.equity & (not margin_yield_equities), 0.0, float(margin_haircut))
        self.cash, self.token, self.broker = self.buffer, 1.0 - self.buffer, 0.0
        self.pending = defaultdict(float)
        self.receivable = defaultdict(float)
        self.short, self.spot, self.deposit, self.entry = np.zeros((4, len(symbols)))
        # Additional collateral locked due to OES haircut (M * h / (1 - h)).
        # Unpledged haircut reserve returns to `token` upon isolated margin liquidation.
        self.haircut_lock = np.zeros(len(symbols))
        # Gross pledged BUIDL collateral principal (= eff_posted / (1 - haircut)).
        self.posted_principal = np.zeros(len(symbols))
        self.next_resize = np.zeros(len(symbols), dtype=int)
        self.next_entry = np.zeros(len(symbols), dtype=int)
        self.unwind_at = np.zeros(len(symbols), dtype=int)
        self.orders = []

    def mature(self, now, wire):
        for queue in (self.pending, self.receivable):
            for ts in [ts for ts in queue if ts <= now]:
                self.broker += queue.pop(ts)
        if wire:
            self.cash += self.broker
            self.broker = 0.0

    def liquid(self, wire):
        return self.cash + (self.token if wire else 0.0)

    def spend(self, amount, wire):
        if amount > self.liquid(wire) + 1e-11:
            raise ArithmeticError("Unfunded common cash payment")
        draw = max(0.0, amount - self.cash)
        self.cash = max(0.0, self.cash - amount)
        self.token -= draw

    def perp_equity(self, price):
        return self.deposit + self.short * (self.entry - price)

    def nav(self, spot_price, perp_price):
        return (
            self.cash
            + self.token
            + self.broker
            + sum(self.pending.values())
            + sum(self.receivable.values())
            + (self.spot * spot_price + self.perp_equity(perp_price) + self.haircut_lock).sum()
        )

    def sweep(self, nav, wire, target_buffer=None):
        if wire:
            buf = self.buffer if target_buffer is None else float(target_buffer)
            liquid = self.liquid(True)
            self.cash = min(liquid, buf * nav)
            self.token = liquid - self.cash

    def plan(
        self,
        eligible,
        exits,
        prices,
        fee,
        leverage,
        wire,
        cap,
        scale,
        reserved=0.0,
        rebalance_deadband=0.0,
        impact_ctx=None,
        target_buffer=None,
    ):
        """Choose quantities once. Unfilled sales and future cash flows cannot finance buys."""
        spot, perp, mark = prices
        nav = self.nav(spot, perp)
        buf = self.buffer if target_buffer is None else float(target_buffer)
        spendable = max(0.0, self.liquid(wire) - buf * nav - reserved)
        effective = self.perp_equity(perp) + self.haircut_lock
        unit_margin = np.maximum(0.0, mark / leverage + mark - perp) / (1.0 - self.haircut)
        pair_unit = spot + unit_margin
        fee_unit = fee[0] * spot + fee[1] * perp
        planned = np.full(len(spot), np.nan)
        planned[exits] = 0
        cap_vec = np.broadcast_to(np.asarray(cap, dtype=float), len(spot))
        if wire and eligible.any():
            held = (self.spot * spot + effective)[eligible].sum()
            cap_elig = np.maximum(0.0, cap_vec[eligible]) * nav
            # Exact symmetric water-filling across eligible names up to per-symbol caps (order-independent).
            rem_mask = np.ones(len(cap_elig), dtype=bool)
            budget = np.zeros(len(cap_elig), dtype=float)
            rem_pool = spendable + held
            while rem_mask.any() and rem_pool > 1e-15:
                share = rem_pool / rem_mask.sum()
                capped = rem_mask & (cap_elig <= share + 1e-15)
                if capped.any():
                    budget[capped] = cap_elig[capped]
                    rem_pool -= cap_elig[capped].sum()
                    rem_mask[capped] = False
                else:
                    budget[rem_mask] = share
                    break
            budget = budget * scale[eligible]
            old = self.short[eligible]
            increasing = budget >= old * pair_unit[eligible]
            signed_fee = np.where(increasing, fee_unit[eligible], -fee_unit[eligible])
            planned[eligible] = np.maximum(
                0, (budget + old * signed_fee) / (pair_unit[eligible] + signed_fee)
            )
            if rebalance_deadband > 0.0:
                # Skip minor resizes on existing open positions; entries/exits are never skipped.
                open_resize = eligible & (self.short > 0.0) & np.isfinite(planned)
                rel_diff = np.where(open_resize, np.abs(planned - self.short) / np.maximum(self.short, 1e-18), np.inf)
                planned[open_resize & (rel_diff < rebalance_deadband)] = np.nan

        def _causal_impact_vec(dq_v):
            if self.on_ledger_impact_aum <= 0.0 or impact_ctx is None:
                return np.zeros_like(dq_v, dtype=float)
            qv_prev, v1_prev = impact_ctx
            is_cry = ~self.equity & (np.abs(dq_v) > 1e-15)
            q_usd = np.abs(dq_v) * perp * self.on_ledger_impact_aum
            sqrt_pov = np.sqrt(q_usd / np.maximum(qv_prev, 1.0))
            imp_p = np.where(is_cry, 0.00005 + self.impact_y * np.maximum(v1_prev, 0.0) * sqrt_pov, 0.0)
            imp_s = np.where(is_cry, 0.00005 + 0.5 * self.impact_y * np.maximum(v1_prev, 0.0) * sqrt_pov, 0.0)
            return np.abs(dq_v) * (spot * imp_s + perp * imp_p)

        # A US equity sale cannot pay today's margin. Reserve unsettled proceeds
        # explicitly even when reducing a pair. Simultaneous increases share
        # the available budget by requested incremental cost, independently of symbol order.
        def cost(q):
            dq = q - self.short
            spot_out = np.where(self.equity, np.maximum(dq, 0) * spot, dq * spot)
            spot_trade_fee = np.where(self.equity & (dq < 0), 0, abs(dq) * spot * fee[0])
            return spot_out + spot_trade_fee + abs(dq) * perp * fee[1] + _causal_impact_vec(dq) + q * unit_margin - effective

        mask = np.isfinite(planned) & ~exits
        need = np.where(mask, np.maximum(0, cost(planned)), 0)
        total = need.sum()
        if total > spendable:
            envelope = need * (spendable / total)
            for i in np.flatnonzero(mask & (need > envelope + 1e-14)):
                old = self.short[i]

                def bill(q, i, old):
                    d = q - old
                    spot_flow = d * spot[i] if d >= 0 or not self.equity[i] else 0
                    fee_s = abs(d) * spot[i] * fee[0][i] if d >= 0 or not self.equity[i] else 0
                    imp_i = 0.0
                    if self.on_ledger_impact_aum > 0.0 and impact_ctx is not None and (not self.equity[i]) and abs(d) > 1e-15:
                        qv_prev, v1_prev = impact_ctx
                        q_usd = abs(d) * perp[i] * self.on_ledger_impact_aum
                        sqrt_pov = float(np.sqrt(q_usd / max(float(qv_prev[i]), 1.0)))
                        v_i = max(float(v1_prev[i]), 0.0)
                        imp_i = abs(d) * (
                            spot[i] * (0.00005 + 0.5 * self.impact_y * v_i * sqrt_pov)
                            + perp[i] * (0.00005 + self.impact_y * v_i * sqrt_pov)
                        )
                    return (
                        spot_flow + fee_s + abs(d) * perp[i] * fee[1][i] + imp_i + q * unit_margin[i] - effective[i]
                    )

                lo, hi = 0.0, planned[i]
                if bill(lo, i, old) > envelope[i] + 1e-12:
                    planned[i] = np.nan
                    continue
                for _ in range(42):
                    mid = (lo + hi) * 0.5
                    if bill(mid, i, old) <= envelope[i]:
                        lo = mid
                    else:
                        hi = mid
                planned[i] = lo
        planned[(self.short == 0) & (planned * pair_unit <= 1e-12 * nav)] = np.nan
        reserved_cost = np.where(np.isfinite(planned), np.maximum(0, cost(planned)), 0)
        return planned, reserved_cost

    def maintenance_margin(self, risk, mmr):
        """Return required maintenance margin in ledger units (tiered Binance brackets if configured, else flat mmr)."""
        if self.mmr_brackets is None or self.aum_usd <= 0.0:
            return self.short * risk * mmr
        req = self.short * risk * mmr
        for i in np.flatnonzero(self.short > 0):
            sym = str(self.symbols[i])
            br = self.mmr_brackets.get(sym)
            if not br:
                continue
            notional_usd = float(self.short[i] * risk[i] * self.aum_usd)
            mm_usd = notional_usd * float(mmr[i])
            for cap_usd, rate, cum_usd in br:
                if notional_usd <= cap_usd:
                    mm_usd = max(0.0, notional_usd * rate - cum_usd)
                    break
            req[i] = mm_usd / self.aum_usd
        return req

    def execute(
        self,
        planned,
        prices,
        fee,
        leverage,
        wire,
        t,
        decision,
        fill,
        settle,
        flow,
        interval,
        risk_floor,
        claims,
        terminal=False,
        impact_ctx=None,
        bar_open_ts=None,
        phase: str | None = None,
    ):
        rejected_mask = np.zeros(len(self.symbols), dtype=bool)
        spot, perp, mark = prices
        ids = np.flatnonzero(np.isfinite(planned))
        if not len(ids):
            return rejected_mask
        q = planned[ids]
        old = self.short[ids]
        dq = q - old
        sp, fp = spot[ids], perp[ids]
        if not np.all(np.isfinite(sp + fp + mark[ids])) or np.any(sp <= 0) or np.any(fp <= 0):
            raise ValueError("Missing paired fill price")
        eff = self.perp_equity(perp)[ids]
        old_lock = self.haircut_lock[ids]
        eff_posted = q * np.maximum(0.0, mark[ids] / leverage[ids] + mark[ids] - fp)
        gross_posted = eff_posted / (1.0 - self.haircut[ids])
        new_lock = gross_posted - eff_posted
        fee_s, fee_p = abs(dq) * sp * fee[0][ids], abs(dq) * fp * fee[1][ids]
        if self.on_ledger_impact_aum > 0.0 and impact_ctx is not None:
            # Strictly causal: uses completed prior-bar liquidity/volatility only (zero future-within-bar look-ahead).
            qv_prev, v1_prev = impact_ctx
            is_cry = ~self.equity[ids]
            if is_cry.any():
                q_usd = abs(dq) * fp * self.on_ledger_impact_aum
                qv_i = np.maximum(qv_prev[ids], 1.0)
                v1_i = np.maximum(v1_prev[ids], 0.0)
                sqrt_pov = np.sqrt(q_usd / qv_i)
                imp_p = np.where(is_cry & (abs(dq) > 1e-15), 0.00005 + self.impact_y * v1_i * sqrt_pov, 0.0)
                imp_s = np.where(is_cry & (abs(dq) > 1e-15), 0.00005 + 0.5 * self.impact_y * v1_i * sqrt_pov, 0.0)
                fee_s = fee_s + abs(dq) * sp * imp_s
                fee_p = fee_p + abs(dq) * fp * imp_p
        sale = np.where(self.equity[ids] & (dq < 0), -dq * sp - fee_s, 0)
        cost = dq * sp + fee_s + fee_p + gross_posted - (eff + old_lock) + sale
        # P1-5: When Fedwire is closed and `release_collateral_to_token_when_wire_closed=True`,
        # OES collateral principal + haircut released by regular crypto exits/reductions returns
        # to `token` (not spendable free `cash`), preserving exact NAV conservation.
        if (not wire) and (not terminal) and self.release_collateral_to_token_when_wire_closed:
            released_oes = np.where(
                (~self.equity[ids]) & (dq < 0),
                np.maximum(0.0, self.posted_principal[ids] - gross_posted),
                0.0,
            )
            tok_return = np.minimum(np.maximum(0.0, -cost), released_oes)
        else:
            tok_return = np.zeros(len(ids), dtype=float)
        cash_cost = cost + tok_return
        # Release settled proceeds first. If auction gaps exhaust cash, iteratively
        # drop the worst over-budget order(s) and re-evaluate remaining orders
        # against full remaining funds (symbol-order independent).
        accepted = np.ones(len(ids), dtype=bool)
        # Exits/risk reductions may use the buffer. Discretionary increases may not.
        for increasing in (False, True):
            batch = (dq > 0) == increasing
            if not batch.any():
                continue
            if not terminal:
                credit = -cash_cost[batch & (cash_cost < 0)].sum()
                affordable = max(0.0, self.liquid(wire) + credit - (risk_floor if increasing else 0.0))
                while True:
                    act_pos = accepted & batch & (cash_cost > 0)
                    if not act_pos.any() or cash_cost[act_pos].sum() <= affordable + 1e-12:
                        break
                    weights = np.where(act_pos, claims[ids], 0.0)
                    if weights.sum() <= 0.0:
                        weights = act_pos.astype(float)
                    envelope = np.where(act_pos, affordable * weights / weights.sum(), np.inf)
                    over = act_pos & (cash_cost > envelope + 1e-12)
                    if not over.any():
                        break
                    ratios = np.where(over, cash_cost / np.maximum(envelope, 1e-18), -1.0)
                    max_ratio = float(ratios.max())
                    # Drop all tied worst-ratio orders together to preserve exact symbol-order invariance.
                    accepted[over & (ratios >= max_ratio - 1e-12)] = False
            use = np.flatnonzero(accepted & batch)
            if len(use):
                for k in use:
                    if sale[k] > 0:
                        self.pending[settle(ids[k])] += sale[k]
                tok_ret_sum = float(tok_return[use].sum())
                if tok_ret_sum > 0.0:
                    self.token += tok_ret_sum
                net_spend = float(cash_cost[use].sum())
                if terminal and net_spend > self.liquid(wire):
                    # Terminal close-out valuation: fund residual fees across cash -> token -> broker -> unsettled
                    # so no liquid account goes negative while NAV remains strictly conserved.
                    rem = net_spend
                    for attr in ("cash", "token", "broker"):
                        bal = getattr(self, attr)
                        take = min(bal, rem)
                        setattr(self, attr, bal - take)
                        rem -= take
                    if rem > 1e-12:
                        for ts_k in sorted(self.pending):
                            take = min(self.pending[ts_k], rem)
                            self.pending[ts_k] -= take
                            rem -= take
                            if rem <= 1e-12:
                                break
                    if rem > 1e-11:
                        raise ArithmeticError("Terminal close-out fee exceeds positive assets")
                else:
                    self.spend(net_spend, wire)
            for k in np.flatnonzero(batch):
                i = ids[k]
                if not accepted[k]:
                    flow["rejections"] += 1
                    rejected_mask[i] = True
                    kind = "rejected"
                else:
                    self.deposit[i], self.entry[i] = eff_posted[k], fp[k]
                    self.haircut_lock[i] = new_lock[k]
                    self.posted_principal[i] = gross_posted[k]
                    self.spot[i] = self.short[i] = q[k]
                    self.next_resize[i] = t + interval[i]
                    flow["fees"] += fee_s[k] + fee_p[k]
                    kind = (
                        "terminal"
                        if terminal
                        else ("exit" if q[k] == 0 else ("enter" if old[k] == 0 else "resize"))
                    )
                order_phase = phase or ("terminal_fill" if terminal else ("close_fill" if self.equity[i] else "open_fill"))
                self.orders.append(
                    (
                        decision[i],
                        fill[i],
                        self.symbols[i],
                        kind,
                        abs(dq[k]),
                        sp[k],
                        fp[k],
                        old[k],
                        q[k],
                        bar_open_ts if bar_open_ts is not None else pd.Timestamp(fill[i]),
                        order_phase,
                        bool(self.equity[i]),
                    )
                )
        return rejected_mask

    def liquidate(self, risk, mmr, t, when, close_auction, intrabar, flow, exposed=True, bar_open_ts=None, phase: str = "open_liq"):
        mm_req = self.maintenance_margin(risk, mmr)
        failed = exposed & (self.short > 0) & (self.perp_equity(risk) <= mm_req)
        for i in np.flatnonzero(failed):
            self.orders.append(
                (
                    pd.NaT,
                    when,
                    self.symbols[i],
                    "liquidation",
                    self.short[i],
                    np.nan,
                    risk[i],
                    self.short[i],
                    0.0,
                    bar_open_ts if bar_open_ts is not None else pd.Timestamp(when),
                    phase,
                    bool(self.equity[i]),
                )
            )
            # Isolated margin forfeiture: exchange seizes deposit; unpledged haircut reserve returns to token
            self.token += self.haircut_lock[i]
            self.haircut_lock[i] = 0.0
            self.deposit[i] = self.short[i] = self.entry[i] = self.posted_principal[i] = 0.0
            self.next_entry[i] = t + 25
            self.unwind_at[i] = t + int(not self.equity[i] or (intrabar and close_auction[i]))
            flow["liquidations"] += 1
        return failed

    def unwind(self, mask, spot, slip, t, when, settle, flow, impact_ctx=None, bar_open_ts=None, phase: str = "open_unwind"):
        pending = mask & (self.spot > 0) & (self.short == 0) & (self.unwind_at <= t)
        for i in np.flatnonzero(pending):
            gross = self.spot[i] * spot[i]
            extra_imp = 0.0
            if self.on_ledger_impact_aum > 0.0 and impact_ctx is not None and not self.equity[i]:
                qv_prev, v1_prev = impact_ctx
                q_usd = gross * self.on_ledger_impact_aum
                q_eff = float(qv_prev[i]) / 12.0
                v_eff = max(float(v1_prev[i]), 0.0)
                extra_imp = 0.0001 + 0.5 * self.impact_y * v_eff * float(np.sqrt(q_usd / max(q_eff, 1.0)))
            cost = gross * (slip[i] + extra_imp)
            if self.equity[i]:
                self.pending[settle(i)] += gross - cost
            else:
                self.cash += gross - cost
            self.orders.append(
                (
                    pd.NaT,
                    when,
                    self.symbols[i],
                    "unwind",
                    self.spot[i],
                    spot[i],
                    np.nan,
                    0.0,
                    0.0,
                    bar_open_ts if bar_open_ts is not None else pd.Timestamp(when),
                    phase,
                    bool(self.equity[i]),
                )
            )
            flow["fees"] += cost
            self.spot[i] = 0.0

    def top_up(self, active, mark, leverage, wire, t, flow):
        gap = np.where(active, np.maximum(0.0, self.short * mark / leverage - self.perp_equity(mark)), 0.0)
        tot_gap = float(gap.sum())
        if tot_gap <= 0.0:
            return
        # Use free cash first (0% haircut, non-yield-bearing cash rescue); only overflow draws
        # from yield-bearing token collateral when Fedwire is open, applying exact OES haircut & principal.
        cash_frac = min(1.0, self.cash / tot_gap)
        cash_take = gap * cash_frac
        self.cash -= float(cash_take.sum())
        self.deposit += cash_take
        rem_gap = gap - cash_take
        eff_tok = np.zeros_like(gap)
        if wire and rem_gap.sum() > 1e-15 and self.token > 0.0:
            gross_need = rem_gap / (1.0 - self.haircut)
            tok_frac = min(1.0, self.token / float(gross_need.sum()))
            g_used = gross_need * tok_frac
            self.token -= float(g_used.sum())
            eff_tok = g_used * (1.0 - self.haircut)
            self.deposit += eff_tok
            self.haircut_lock += g_used - eff_tok
            self.posted_principal += g_used
        covered = cash_take + eff_tok
        shortfall = np.maximum(0.0, gap - covered)
        self.next_resize[(gap > 0) & (shortfall < 1e-12)] = t + 24
        flow["margin_shortfall"] += float(shortfall.sum())

    def emergency_deleverage(
        self,
        active,
        prices,
        fees,
        leverage,
        alpha_lower,
        target_qty,
        t,
        decision,
        fill,
        interval,
        flow,
        impact_ctx=None,
        bar_open_ts=None,
        phase: str = "open_emerg",
    ):
        """Self-funding 24/7 crypto emergency reduction when collateral share breaches `alpha_lower` after `top_up`.

        Executes pre-planned causal reduction quantity `target_qty[i]` (decided at prior bar close)
        bounded by self-funding spot proceeds so NAV conservation and OES invariants hold exactly.
        When `on_ledger_impact_aum > 0`, 5-minute spot+perp market impact is deducted directly from
        the surviving isolated perp deposit (`new_dep`).
        """
        spot_p, perp_p, mark_p = prices
        spot_fee, perp_fee = fees
        for i in np.flatnonzero(active & ~self.equity & (self.short > 0)):
            q_old = float(self.short[i])
            eq_mk = float(self.deposit[i] + q_old * (self.entry[i] - mark_p[i]))
            spot_val = q_old * float(spot_p[i])
            denom_alpha = spot_val + max(eq_mk, 0.0)
            alpha_cur = eq_mk / denom_alpha if denom_alpha > 0.0 else 0.0
            if alpha_cur >= float(alpha_lower[i]):
                continue
            sp = float(spot_p[i])
            fp = float(perp_p[i])
            sf_i = float(spot_fee[i])
            pf_i = float(perp_fee[i])
            eq_fp = float(self.deposit[i] + q_old * (self.entry[i] - fp))
            # Execute strictly causal pre-planned reduction `target_qty[i]` (decided at prior bar close)
            # without peeking at bar `t` open prices/leverage to size the order.
            if not np.isfinite(target_qty[i]):
                continue
            q_new = max(0.0, min(q_old, float(target_qty[i])))
            dq = q_old - q_new
            if dq <= 1e-15:
                continue

            def _emerg_fee(d_qty: float) -> float:
                base_f = d_qty * (sp * sf_i + fp * pf_i)
                if self.on_ledger_impact_aum > 0.0 and impact_ctx is not None:
                    # Strictly causal: completed prior-bar liquidity (qvol_prev/12) & vol_1h_prev only.
                    qv_prev, v1_prev = impact_ctx
                    q_usd = d_qty * fp * self.on_ledger_impact_aum
                    q_eff = float(qv_prev[i]) / 12.0
                    v_eff = max(float(v1_prev[i]), 0.0)
                    sqrt_pov = float(np.sqrt(q_usd / max(q_eff, 1.0)))
                    imp_p = 0.0001 + self.impact_y * v_eff * sqrt_pov
                    imp_s = 0.0001 + 0.5 * self.impact_y * v_eff * sqrt_pov
                    return base_f + d_qty * (sp * imp_s + fp * imp_p)
                return base_f

            fee_tot = _emerg_fee(dq)
            new_dep = eq_fp + dq * sp - fee_tot
            h_i = float(self.haircut[i])
            old_posted = float(self.posted_principal[i])
            old_lock = float(self.haircut_lock[i])
            if q_new <= 1e-12:
                # Full close-out (pre-planned at prior bar close): only execute if free cash covers
                # any negative net proceeds (never fabricate NAV or raid locked token off-wire).
                q_new = 0.0
                dq = q_old
                fee_tot = _emerg_fee(dq)
                new_dep = eq_fp + dq * sp - fee_tot
                if self.cash + new_dep < -1e-12:
                    continue
                self.token += old_lock
                self.haircut_lock[i] = 0.0
                self.posted_principal[i] = 0.0
                self.cash = max(0.0, self.cash + new_dep)
                self.deposit[i] = 0.0
                self.entry[i] = 0.0
                self.spot[i] = self.short[i] = 0.0
            else:
                # If bar open gapped so sharply (or on-ledger 5m impact eroded proceeds) that the
                # pre-planned partial reduction leaves non-positive deposit, skip rather than rewriting size.
                if new_dep <= 0.0:
                    continue
                # Scale OES principal down at least proportionally to surviving quantity q_new / q_old,
                # cap by post-PnL equity / (1 - h), and never exceed existing haircut_lock.
                surv_posted = min(
                    old_posted * (q_new / q_old),
                    max(0.0, eq_fp) / max(1.0 - h_i, 1e-12),
                )
                new_lock = min(old_lock, surv_posted * h_i)
                self.token += old_lock - new_lock
                self.haircut_lock[i] = new_lock
                self.posted_principal[i] = surv_posted
                self.deposit[i] = new_dep
                self.entry[i] = fp
                self.spot[i] = self.short[i] = q_new
                self.next_resize[i] = t + int(interval[i])
            flow["fees"] += fee_tot
            self.orders.append(
                (
                    decision[i],
                    fill[i],
                    self.symbols[i],
                    "emergency_deleverage",
                    dq,
                    sp,
                    fp,
                    q_old,
                    q_new,
                    bar_open_ts if bar_open_ts is not None else pd.Timestamp(fill[i]),
                    phase,
                    bool(self.equity[i]),
                )
            )


def simulate_common_capital(
    panels,
    equity_symbols,
    token_hourly,
    wire_open,
    buffer=0.02,
    cap=0.15,
    *,
    margin_haircut: float = 0.0,
    margin_yield_on: bool = False,
    margin_yield_equities: bool = True,
    custody_fee_hourly: float = 0.0,
    crypto_fill_lag_bars: int = 0,
    emergency_fill_lag_bars: int | None = None,
    rebalance_deadband: float = 0.0,
    emergency_deleverage_on: bool = True,
    mmr_brackets: dict[str, list[tuple[float, float, float]]] | None = None,
    aum_usd: float = 0.0,
    on_ledger_impact_aum: float = 0.0,
    impact_y: float = 0.7,
    release_collateral_to_token_when_wire_closed: bool = False,
    emergency_taker_fees: tuple[float, float] | None = None,
    buffer_series: pd.Series | None = None,
):
    """Start with NAV=1. Hourly output is end-of-bar, indexed by bar start (UTC).

    The 15% cap limits the target spot-plus-margin capital per name. Fixed,
    presubmitted quantities clear together by phase. No cross-margin offsets.
    Optional OES parameters (`margin_haircut`, `margin_yield_on`, `margin_yield_equities`,
    `custody_fee_hourly`) model real on-ledger OES haircut lockups and net collateral yield.
    `crypto_fill_lag_bars=1` shifts regular crypto fills by one additional hour (`decision_ts < fill_ts`).
    `emergency_fill_lag_bars` independently delays emergency interventions (defaults to `crypto_fill_lag_bars`).
    `mmr_brackets` + `aum_usd` enforce Binance tiered maintenance margin (`notional * rate - cum`).
    `on_ledger_impact_aum > 0` embeds `$10M` square-root market impact directly into ledger fills & margin.
    `buffer_series` optionally supplies a strictly causal hourly target cash fraction in `[0, 1)` aligned
    to the market grid (value at bar `t` must depend only on completed bars `<= t - 1` and deterministic
    calendars); when omitted, scalar `buffer` is used identically everywhere.
    """
    emerg_lag = crypto_fill_lag_bars if emergency_fill_lag_bars is None else int(emergency_fill_lag_bars)
    if not panels or not 0 <= buffer < 1 or not 0 < cap <= 1:
        raise ValueError("Invalid common treasury parameters")
    if (
        not 0 <= margin_haircut < 1
        or custody_fee_hourly < 0
        or crypto_fill_lag_bars < 0
        or emerg_lag < 0
        or not 0 <= rebalance_deadband < 1
        or aum_usd < 0
        or on_ledger_impact_aum < 0
    ):
        raise ValueError("Invalid OES, latency, impact, or deadband parameters")
    symbols = sorted(panels)
    index = panels[symbols[0]].index
    if (
        not index.is_unique
        or index.tz is None
        or not len(index)
        or not index.equals(pd.date_range(index[0], periods=len(index), freq="h"))
        or not set(equity_symbols).issubset(symbols)
    ):
        raise ValueError("Expected a common timezone-aware hourly market grid")
    if any(not p.index.equals(index) for p in [*panels.values(), token_hourly, wire_open]):
        raise ValueError("Misaligned common capital inputs")
    if not np.isfinite(token_hourly).all() or wire_open.isna().any():
        raise ValueError("Incomplete collateral inputs")
    if buffer_series is not None:
        if not buffer_series.index.equals(index):
            raise ValueError("Misaligned buffer_series input")
        buf_arr = buffer_series.to_numpy(dtype=float)
        if not (np.isfinite(buf_arr).all() and (buf_arr >= 0.0).all() and (buf_arr < 1.0).all()):
            raise ValueError("Invalid buffer_series values; require finite values in [0, 1)")
        init_buffer = float(buf_arr[0])
    else:
        buf_arr = None
        init_buffer = float(buffer)
    state = _Treasury(
        symbols,
        equity_symbols,
        init_buffer,
        margin_haircut=margin_haircut,
        margin_yield_equities=margin_yield_equities,
        mmr_brackets=mmr_brackets,
        aum_usd=aum_usd,
        on_ledger_impact_aum=on_ledger_impact_aum,
        impact_y=impact_y,
        release_collateral_to_token_when_wire_closed=release_collateral_to_token_when_wire_closed,
    )
    eq = state.equity

    def column(name, fallback=None):
        return np.column_stack([p[name] if name in p else p[fallback] for p in (panels[s] for s in symbols)])

    spot, perp, mark = column("spot"), column("perp"), column("mark")
    sv, pv = column("spot_value"), column("perp_value", "perp")
    # Strictly causal fallback when mark_open is omitted: use prior-bar close mark (and bar-0 perp open),
    # NEVER same-bar close mark (which would leak future close into opening liquidation checks).
    mo = np.empty_like(mark, dtype=float)
    for j, s in enumerate(symbols):
        if "mark_open" in panels[s]:
            mo[:, j] = panels[s]["mark_open"].to_numpy(dtype=float)
        else:
            mo[0, j] = perp[0, j]
            mo[1:, j] = mark[:-1, j]
    mh = column("mark_high", "mark")
    sp_dec, pp_dec, mp_dec = (
        column("decision_spot", "spot_value").astype(float),
        column("decision_perp", "perp").astype(float),
        column("decision_mark", "mark").astype(float),
    )
    # Independently lag each omitted decision_* field so partial specification never leaks bar-close prices.
    for j, s in enumerate(symbols):
        if "decision_spot" not in panels[s]:
            sp_dec[1:, j] = sv[:-1, j]
        if "decision_perp" not in panels[s]:
            pp_dec[1:, j] = pv[:-1, j]
        if "decision_mark" not in panels[s]:
            mp_dec[1:, j] = mark[:-1, j]
    sf, pf, lev, mmr = column("spot_fee"), column("perp_fee"), column("leverage"), column("mmr")
    if (
        not np.isfinite(sv + pv + mo + mh + mark + sp_dec + pp_dec + mp_dec + lev + sf + pf + mmr).all()
        or (lev < 1).any()
    ):
        raise ValueError("Incomplete common market valuation or leverage")

    def _bool_column(flag_name: str) -> np.ndarray:
        cols_out = []
        for s in symbols:
            ser = panels[s][flag_name]
            if ser.isna().any():
                raise ValueError(f"NaN value in boolean flag '{flag_name}' for {s}")
            if pd.api.types.is_bool_dtype(ser):
                cols_out.append(ser.to_numpy(dtype=bool))
            else:
                vals = ser.to_numpy()
                valid_vals = np.isin(vals, [True, False, 0, 1])
                if not np.all(valid_vals):
                    raise ValueError(f"Non-boolean value in flag '{flag_name}' for {s}")
                cols_out.append(vals.astype(bool))
        return np.column_stack(cols_out)

    enters, exits, tradable, resize = [
        _bool_column(k) for k in ("enter", "exit", "trade", "rebalance")
    ]
    funding = column("funding_cash_per_short_unit").astype(float)
    if not np.isfinite(funding).all():
        raise ValueError("Non-finite funding_cash_per_short_unit in common capital input")
    events_by_hour = defaultdict(list)
    lump_funding = funding.copy()
    for j, s in enumerate(symbols):
        if "funding_events" in panels[s]:
            lump_funding[:, j] = 0.0
            for row, events in enumerate(panels[s].funding_events):
                if not isinstance(events, (list, tuple)):
                    raise ValueError(f"Invalid funding_events entry for {s} at row {row}")
                ev_sum = 0.0
                for offset, rate, price in events:
                    off_i = int(offset)
                    r_f = float(rate)
                    p_f = float(price)
                    if not (0 <= off_i < 3_600_000 and np.isfinite(r_f) and np.isfinite(p_f) and p_f > 0.0):
                        raise ValueError(f"Invalid funding event ({offset}, {rate}, {price}) for {s} at row {row}")
                    ev_sum += r_f * p_f
                    events_by_hour[row].append((off_i, j, r_f, p_f))
                agg_val = float(funding[row, j])
                if abs(agg_val) > 1e-12 and abs(agg_val - ev_sum) > 1e-8 * max(1.0, abs(agg_val), abs(ev_sum)):
                    raise ValueError(
                        f"funding_cash_per_short_unit ({agg_val}) disagrees with funding_events sum ({ev_sum}) for {s} at row {row}"
                    )

    def book_events(t, after_open, now, close, flow):
        failed = np.zeros(len(symbols), dtype=bool)
        phase_name = "post_open_funding_liq" if after_open else "open_funding_liq"
        for offset, j, rate, price in sorted(events_by_hour.get(t, ())):
            if (offset > 0) != after_open or state.short[j] == 0:
                continue
            received = state.short[j] * rate * price
            state.deposit[j] += received
            flow["funding"] += received
            risk = mo[t].copy()
            risk[j] = price
            mm_j = state.maintenance_margin(risk, mmr[t])[j]
            if state.deposit[j] + state.short[j] * (state.entry[j] - price) <= mm_j:
                failed |= state.liquidate(
                    risk,
                    mmr[t],
                    t,
                    now + datetime.timedelta(milliseconds=int(offset)),
                    close,
                    False,
                    flow,
                    exposed=np.arange(len(symbols)) == j,
                    bar_open_ts=now,
                    phase=phase_name,
                )
        return failed

    scale = np.column_stack([panels[s].get("deployment_scale", pd.Series(1.0, index=index)) for s in symbols])
    if not (np.isfinite(scale) & (scale > 0) & (scale <= 1)).all():
        raise ValueError("Invalid exposure scale")
    cap_grid = np.column_stack([panels[s].get("capital_cap", pd.Series(float(cap), index=index)) for s in symbols])
    if not (np.isfinite(cap_grid) & (cap_grid >= 0) & (cap_grid <= 1)).all():
        raise ValueError("Invalid per-symbol capital cap")
    alpha_lower = np.column_stack([panels[s].get("alpha_lower", pd.Series(0.0, index=index)) for s in symbols])
    if not (np.isfinite(alpha_lower) & (alpha_lower >= 0) & (alpha_lower < 1)).all():
        raise ValueError("Invalid lower solvency collateral threshold alpha_lower")
    has_alpha_lower = bool((alpha_lower > 0.0).any())
    if has_alpha_lower and any("mark_open" not in panels[s] for j, s in enumerate(symbols) if (alpha_lower[:, j] > 0.0).any()):
        raise ValueError("alpha_lower requires explicit mark_open column to avoid look-ahead from close mark")
    div = column("dividend_per_unit")
    rates_raw = token_hourly.to_numpy(dtype=float)
    rates = rates_raw - float(custody_fee_hourly)
    wire_flags = wire_open.to_numpy(dtype=bool)
    rows = []
    one_hour = datetime.timedelta(hours=1)
    fifteen_days = datetime.timedelta(days=15)
    empty = np.full(len(symbols), np.nan)
    intervals = np.where(eq, 25, 24)  # hours until next opening margin check after this fill
    slip = np.where(eq, 0.0015, 0.002)
    rf = column("rf_h")
    if not np.allclose(rf, rf[:, [0]], rtol=0, atol=1e-10):
        raise ValueError("Mismatched risk-free paths")
    if on_ledger_impact_aum > 0.0:
        if any("qvol_prev" not in panels[s] or "vol_1h_prev" not in panels[s] for s in symbols):
            raise ValueError("on_ledger_impact_aum > 0 requires explicit prior-bar qvol_prev and vol_1h_prev columns")
        qvol_arr = column("qvol")
        qvol_prev_arr = column("qvol_prev")
        v1h_arr = column("vol_1h")
        v1h_prev_arr = column("vol_1h_prev")
        if not np.isfinite(qvol_arr + qvol_prev_arr + v1h_arr + v1h_prev_arr).all():
            raise ValueError("on_ledger_impact_aum > 0 requires finite qvol/vol_1h panel columns")
    else:
        qvol_arr = qvol_prev_arr = v1h_arr = v1h_prev_arr = None

    # Separate queues so:
    # - `crypto_queue` controls regular entry/exit/resize latency (`crypto_fill_lag_bars`),
    # - `emerg_topup_queue` executes cash top-up immediately at t+1 open (never delayed by 2-leg lag),
    # - `emerg_delev_queue` independently controls 2-leg emergency deleverage latency (`emergency_fill_lag_bars`).
    no_skip = np.zeros(len(symbols), dtype=bool)
    crypto_queue: deque = deque()
    for _ in range(crypto_fill_lag_bars + 1):
        crypto_queue.append(
            (empty.copy(), 0.0, np.zeros(len(symbols)), index[0], no_skip.copy())
        )
    emerg_topup_queue: deque = deque([no_skip.copy()])
    emerg_delev_queue: deque = deque()
    for _ in range(emerg_lag + 1):
        emerg_delev_queue.append((no_skip.copy(), empty.copy(), index[0]))

    for t, now in enumerate(index):
        end = now + one_hour
        wire = wire_flags[t]
        state.mature(now, wire)
        # Strictly causal bar-open impact stats: completed prior bar only (`qvol_prev`, `vol_1h_prev`).
        impact_ctx = (qvol_prev_arr[t], v1h_prev_arr[t]) if on_ledger_impact_aum > 0.0 else None
        flow = {
            "fees": 0.0,
            "funding": 0.0,
            "dividends": 0.0,
            "idle_yield": 0.0,
            "margin_yield": 0.0,
            "liquidations": 0,
            "rejections": 0,
            "margin_shortfall": 0.0,
            "missing_price_emerg_deferrals": 0,
        }

        def settle(i, close_time=end):
            return next_equity_settlement_time(close_time)

        close = eq & tradable[t]
        fees = sf[t], pf[t]

        def stamps(ts):
            return [ts] * len(symbols)

        state.unwind(~eq & tradable[t], spot[t], slip, t, now, settle, flow, impact_ctx=impact_ctx, bar_open_ts=now, phase="open_unwind")
        failed = state.liquidate(mo[t], mmr[t], t, now, close, False, flow, bar_open_ts=now, phase="open_liq")
        received = state.short * lump_funding[t]
        state.deposit += received
        flow["funding"] += received.sum()
        failed |= state.liquidate(mo[t], mmr[t], t, now, close, False, flow, bar_open_ts=now, phase="open_funding_liq")
        failed |= book_events(t, False, now, close, flow)

        crypto_plan, cash_floor_crypto, crypto_claims, plan_decision_ts, crypto_db_skip = crypto_queue.popleft()
        emerg_topup_sig = emerg_topup_queue.popleft()
        crypto_emerg, emerg_qty, emerg_decision_ts = emerg_delev_queue.popleft()
        crypto_plan[
            failed
            | (~tradable[t])
            | (state.spot > state.short)
            | ((state.short == 0) & (t < state.next_entry))
            | ((state.short > 0) & (crypto_plan > 0) & (t < state.next_resize))
        ] = np.nan
        rej_crypto = state.execute(
            crypto_plan,
            (spot[t], perp[t], mo[t]),
            fees,
            lev[t],
            wire,
            t,
            stamps(plan_decision_ts),
            stamps(now),
            settle,
            flow,
            intervals,
            cash_floor_crypto,
            crypto_claims,
            impact_ctx=impact_ctx,
            bar_open_ts=now,
            phase="open_fill",
        )
        # Rescue & record margin shortfall on any open short whose resize was rejected
        if (rej_crypto & (state.short > 0)).any():
            state.top_up(rej_crypto & (state.short > 0), mo[t], lev[t], wire, t, flow)

        # Krestenko §VIII.B lower-bound solvency intervention:
        # 1) Immediate zero-fee `top_up` from free cash (and token if wire open) on `emerg_topup_sig` (un-delayed).
        # 2) If still below `alpha_lower` on `crypto_emerg`, execute 2-leg self-funding spot+perp deleverage
        #    (which may be independently delayed by `emergency_fill_lag_bars`).
        eq_open = state.perp_equity(mo[t])
        sp_open = state.spot * spot[t]
        denom_o = sp_open + np.maximum(eq_open, 0.0)
        alpha_open = np.where(denom_o > 0.0, eq_open / np.maximum(denom_o, 1e-18), 1.0)
        topup_breached = emerg_topup_sig & ~eq & tradable[t] & ~failed & (state.short > 0) & (alpha_open < alpha_lower[t])
        if topup_breached.any():
            state.top_up(topup_breached & ~rej_crypto, mo[t], lev[t], wire, t, flow)
        em_fees = (
            (np.full(len(symbols), float(emergency_taker_fees[0])), np.full(len(symbols), float(emergency_taker_fees[1])))
            if emergency_taker_fees is not None
            else fees
        )
        delev_blocked_missing = crypto_emerg & ~eq & ~tradable[t] & ~failed & (state.short > 0) & (alpha_open < alpha_lower[t])
        if delev_blocked_missing.any() and emergency_deleverage_on:
            flow["missing_price_emerg_deferrals"] += int(delev_blocked_missing.sum())
        delev_breached = crypto_emerg & ~eq & tradable[t] & ~failed & (state.short > 0) & (alpha_open < alpha_lower[t])
        if delev_breached.any() and emergency_deleverage_on:
            # Strictly isolate 2-leg deleverage lag: never trigger an extra top_up from a lagged deleverage signal.
            state.emergency_deleverage(
                delev_breached,
                (spot[t], perp[t], mo[t]),
                em_fees,
                lev[t],
                alpha_lower[t],
                emerg_qty,
                t,
                stamps(emerg_decision_ts),
                stamps(now),
                intervals,
                flow,
                impact_ctx=impact_ctx,
                bar_open_ts=now,
                phase="open_emerg",
            )
            # Re-check immediate open solvency in case on-ledger 5m impact eroded surviving deposit <= MM
            failed |= state.liquidate(mo[t], mmr[t], t, now, close, False, flow, bar_open_ts=now, phase="open_post_emerg_liq")
        active_emerg = topup_breached | delev_breached

        # Margin rescues have access to the cash buffer even when token transfer is shut.
        # Exclude symbols already topped up on rejection or emergency breach in this bar to avoid double-counting.
        due = (t >= state.next_resize) & (state.short > 0) & ~rej_crypto & ~active_emerg
        active_crypto_skip = due & crypto_db_skip & ~failed
        no_gap_crypto_skip = active_crypto_skip & (
            state.short * mo[t] / lev[t] <= state.perp_equity(mo[t]) + 1e-12
        )
        state.top_up(due & ((eq & ~close) | (~eq & ~wire & resize[t]) | active_crypto_skip), mo[t], lev[t], wire, t, flow)
        # Preserve DB0's 24h crypto rebalance cadence when deadband skipped an open resize with zero margin gap.
        if no_gap_crypto_skip.any():
            state.next_resize[no_gap_crypto_skip] = t + intervals[no_gap_crypto_skip]

        # Auction orders: prior official spot and opening derivatives quotes are observable.
        prices = (
            np.where(eq, sp_dec[t], spot[t]),
            np.where(eq, pp_dec[t], perp[t]),
            np.where(eq, mp_dec[t], mo[t]),
        )
        blocked = (state.spot > state.short) | (t < state.next_entry)
        sells = close & ~blocked & exits[t] & (state.short > 0)
        buy = close & ~blocked & ~sells & (((state.short == 0) & enters[t]) | ((state.short > 0) & resize[t]))
        if t == len(index) - 1:
            buy[:] = sells[:] = False
        buf_t = float(buf_arr[t]) if buf_arr is not None else float(buffer)
        equity_plan, reserved = state.plan(
            buy, sells, prices, fees, lev[t], wire, cap_grid[t], scale[t],
            rebalance_deadband=rebalance_deadband, target_buffer=buf_t,
        )
        skipped_eq_resize = wire & buy & (state.short > 0) & ~np.isfinite(equity_plan)
        equity_floor = buf_t * state.nav(prices[0], prices[1])

        failed_late = book_events(t, True, now, close, flow)
        failed_high = state.liquidate(
            mh[t], mmr[t], t, end - datetime.timedelta(milliseconds=1), close, True, flow, bar_open_ts=now, phase="intrabar_liq"
        )
        # Snapshot pre-sweep cash, idle token (including any haircut reserve returned on intrabar liquidation),
        # and surviving posted principal consistently at end-of-hour before crediting yield/custody.
        flow["cash_accrual_base"] = state.cash
        flow["idle_accrual_base"] = state.token
        flow["idle_yield"] = state.token * rates[t]
        state.token += flow["idle_yield"]
        flow["margin_accrual_base"] = state.posted_principal.sum()
        flow["equity_margin_accrual_base"] = state.posted_principal[eq].sum()
        if margin_yield_on:
            elig_margin = state.posted_principal if margin_yield_equities else np.where(eq, 0.0, state.posted_principal)
            m_inc = float(elig_margin.sum()) * rates[t]
            flow["margin_yield"] = m_inc
            if m_inc >= 0.0:
                state.token += m_inc
            else:
                # Net negative custody fee on a 0%-APY hour: deduct from token -> cash -> eligible haircut_lock -> eligible deposit.
                rem = -m_inc
                take = min(state.token, rem)
                state.token -= take
                rem -= take
                if rem > 0.0:
                    take_c = min(state.cash, rem)
                    state.cash -= take_c
                    rem -= take_c
                if rem > 1e-15:
                    elig_mask = np.ones(len(symbols), dtype=bool) if margin_yield_equities else ~eq
                    hl_sum = float(state.haircut_lock[elig_mask].sum())
                    if hl_sum > 0.0:
                        take_hl = min(hl_sum, rem)
                        hl_ded = state.haircut_lock[elig_mask] * (take_hl / hl_sum)
                        state.haircut_lock[elig_mask] -= hl_ded
                        state.posted_principal[elig_mask] = np.maximum(0.0, state.posted_principal[elig_mask] - hl_ded)
                        rem -= take_hl
                if rem > 1e-15:
                    elig_mask = np.ones(len(symbols), dtype=bool) if margin_yield_equities else ~eq
                    dep_sum = float(np.maximum(0.0, state.deposit[elig_mask]).sum())
                    if dep_sum > 0.0:
                        take_dep = min(dep_sum, rem)
                        pos_dep = np.where(elig_mask, np.maximum(0.0, state.deposit), 0.0)
                        dep_ded = pos_dep * (take_dep / dep_sum)
                        state.deposit -= dep_ded
                        state.posted_principal = np.maximum(0.0, state.posted_principal - dep_ded)
                        rem -= take_dep
                if rem > 1e-15 and state.broker > 0.0:
                    take_b = min(state.broker, rem)
                    state.broker -= take_b
                    rem -= take_b
                if rem > 1e-11:
                    raise ArithmeticError(f"Unfunded negative custody fee remainder {rem:.3e} at {now}")
        equity_plan[failed_late | failed_high] = np.nan

        # Crypto orders for the next eligible open (bar t+1 or bar t+1+lag) are decided at bar t close (`end`).
        if t + 1 < len(index):
            k = t + 1
            prices = (
                np.where(eq, sp_dec[t], sv[t]),
                np.where(eq, pp_dec[t], pv[t]),
                np.where(eq, mo[t], mark[t]),
            )
            blocked = (state.spot > state.short) | (k < state.next_entry)
            # Strictly causal planning at bar `t` close: NEVER peek at future `tradable[k]`
            # (fill-time tradability is enforced exclusively at bar `t` open before `execute()`).
            ctrade = ~eq & ~blocked
            sells = ctrade & exits[k] & (state.short > 0)
            buy = (
                ctrade
                & ~sells
                & (
                    ((state.short == 0) & enters[k])
                    | ((state.short > 0) & resize[k] & (k >= state.next_resize))
                )
            )
            buf_k = float(buf_arr[k]) if buf_arr is not None else float(buffer)
            plan_impact_ctx = (qvol_arr[t], v1h_arr[t]) if on_ledger_impact_aum > 0.0 else None
            next_plan, next_claims = state.plan(
                buy,
                sells,
                prices,
                (sf[k], pf[k]),
                lev[k],
                wire_flags[k],
                cap_grid[k],
                scale[k],
                reserved.sum(),
                rebalance_deadband=rebalance_deadband,
                impact_ctx=plan_impact_ctx,
                target_buffer=buf_k,
            )
            skipped_next_crypto = (
                wire_flags[k] & buy & (state.short > 0) & ~np.isfinite(next_plan)
                if rebalance_deadband > 0.0
                else no_skip.copy()
            )
            next_floor = buf_k * state.nav(prices[0], prices[1])
            # Strictly causal Krestenko §VIII.B lower-bound check & target qty at bar t close (`mark[t]`, `sv[t]`, `pv[t]`)
            emerg_target_q = empty.copy()
            if has_alpha_lower:
                eq_close = state.perp_equity(mark[t])
                sp_close = state.spot * sv[t]
                denom_c = sp_close + np.maximum(eq_close, 0.0)
                alpha_close = np.where(denom_c > 0.0, eq_close / np.maximum(denom_c, 1e-18), 1.0)
                emerg_next = ~eq & (state.short > 0) & (alpha_lower[k] > 0.0) & (alpha_close < alpha_lower[k]) & ~sells
                for i_em in np.flatnonzero(emerg_next):
                    q_c = float(state.short[i_em])
                    eq_p = float(state.deposit[i_em] + q_c * (state.entry[i_em] - pv[t, i_em]))
                    sf_em = float(emergency_taker_fees[0]) if emergency_taker_fees is not None else float(sf[k, i_em])
                    pf_em = float(emergency_taker_fees[1]) if emergency_taker_fees is not None else float(pf[k, i_em])
                    net_u = sv[t, i_em] * (1.0 - sf_em) - pv[t, i_em] * pf_em
                    req_u = max(0.0, mark[t, i_em] / lev[k, i_em] + mark[t, i_em] - pv[t, i_em])
                    den_u = req_u + net_u
                    num_u = eq_p + q_c * net_u
                    emerg_target_q[i_em] = 0.0 if (den_u <= 0.0 or num_u <= 0.0) else min(q_c, num_u / den_u)
            else:
                emerg_next = no_skip.copy()
            # Binance 1h kline closes at end - 1ms (strictly before next bar open at `end`).
            dec_ts = end - datetime.timedelta(milliseconds=1)
            crypto_queue.append((next_plan, next_floor, next_claims, dec_ts, skipped_next_crypto))
            emerg_topup_queue.append(emerg_next)
            emerg_delev_queue.append((emerg_next, emerg_target_q, dec_ts))

        for i in np.flatnonzero(eq & (div[t] > 0) & (state.spot > 0)):
            amount = state.spot[i] * div[t, i]
            state.receivable[now + fifteen_days] += amount
            flow["dividends"] += amount
        state.unwind(close, spot[t], slip, t, end, settle, flow, bar_open_ts=now, phase="close_unwind")
        rej_eq = state.execute(
            equity_plan,
            (spot[t], perp[t], mark[t]),
            fees,
            lev[t],
            wire,
            t,
            stamps(now),
            stamps(end),
            settle,
            flow,
            intervals,
            equity_floor,
            reserved,
            bar_open_ts=now,
            phase="close_fill",
        )
        # Rescue & record margin shortfall on any open equity short whose close resize was rejected,
        # blocked by a Fedwire holiday overlapping a NYSE close, or intentionally skipped by rebalance_deadband.
        need_eq_topup = (
            rej_eq
            | (~wire & close & resize[t])
            | (skipped_eq_resize if rebalance_deadband > 0.0 else False)
        ) & (state.short > 0)
        if need_eq_topup.any():
            state.top_up(need_eq_topup, mark[t], lev[t], wire, t, flow)

        if t == len(index) - 1:
            if np.any(eq & (state.spot > 0) & ~close):
                raise ValueError("Equity inventory requires a tradable terminal close")
            for j, s in enumerate(symbols):
                if (
                    "terminal_close_valid" in panels[s]
                    and (not eq[j])
                    and (state.spot[j] > 0 or state.short[j] > 0)
                    and not bool(panels[s]["terminal_close_valid"].iloc[t])
                ):
                    raise ValueError(f"Crypto inventory requires valid raw spot/perp close prices at terminal close-out ({s})")
            state.unwind(~eq | close, sv[t], slip, len(index) + 1, end, settle, flow, impact_ctx=impact_ctx, bar_open_ts=now, phase="terminal_unwind")
            terminal = np.where(state.short > 0, 0.0, np.nan)
            state.execute(
                terminal,
                (sv[t], pv[t], mark[t]),
                fees,
                lev[t],
                wire,
                t,
                stamps(now),
                stamps(end),
                settle,
                flow,
                intervals,
                0,
                np.zeros(len(symbols)),
                terminal=True,
                impact_ctx=impact_ctx,
                bar_open_ts=now,
                phase="terminal_fill",
            )
            if not (np.allclose(state.short, 0.0, atol=1e-11) and np.allclose(state.spot, 0.0, atol=1e-11)):
                raise ArithmeticError("Residual open inventory after terminal close-out")

        # Complete end-of-bar target-leverage deficit across ALL open shorts (including post-rejection positions)
        end_underfunded = float(
            np.where(
                state.short > 0,
                np.maximum(0.0, state.short * mark[t] / lev[t] - state.perp_equity(mark[t])),
                0.0,
            ).sum()
        )
        nav = state.nav(sv[t], pv[t])
        state.sweep(nav, wire, target_buffer=buf_t)
        marked = state.perp_equity(pv[t])
        marked_at_mark = state.perp_equity(mark[t])
        mmr_req_total = float(state.maintenance_margin(mark[t], mmr[t]).sum())
        spent = state.spot * sv[t] + marked + state.haircut_lock
        short = state.short * mark[t]
        if (
            not np.isfinite(nav)
            or nav <= 0
            or not np.isfinite([state.cash, state.token, state.broker]).all()
            or min(state.cash, state.token, state.broker) < -1e-10
        ):
            raise ArithmeticError(f"Invalid common treasury at {now}")
        rows.append(
            dict(
                nav=nav,
                cash=state.cash,
                token=state.token,
                broker=state.broker,
                unsettled=sum(state.pending.values()),
                dividends_due=sum(state.receivable.values()),
                margin=marked.sum(),
                margin_mark=float(marked_at_mark.sum()),
                mmr_req=mmr_req_total,
                haircut_lock=state.haircut_lock.sum(),
                spot_value=(state.spot * sv[t]).sum(),
                crypto_short=short[~eq].sum(),
                equity_short=short[eq].sum(),
                crypto_deployed=spent[~eq].sum(),
                equity_deployed=spent[eq].sum(),
                end_underfunded_target_margin=end_underfunded,
                rf_h=rf[t, 0],
                **flow,
            )
        )
    return pd.DataFrame(rows, index=index), pd.DataFrame(
        state.orders,
        columns=[
            "decision_ts",
            "fill_ts",
            "symbol",
            "kind",
            "qty",
            "spot_price",
            "perp_price",
            "short_before",
            "short_target",
            "bar_open_ts",
            "phase",
            "is_equity",
        ],
    )
