"""Event-time paired spot/perp carry with one spendable treasury and isolated shorts."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from finda_perp.strategies.equity_carry_sim import next_equity_settlement_time


class _Treasury:
    def __init__(self, symbols, equities, buffer):
        self.symbols = np.array(symbols)
        self.equity = np.array([s in equities for s in symbols])
        self.buffer = buffer
        self.cash, self.token, self.broker = buffer, 1.0 - buffer, 0.0
        self.pending = defaultdict(float)
        self.receivable = defaultdict(float)
        self.short, self.spot, self.deposit, self.entry = np.zeros((4, len(symbols)))
        # Memorandum balance for the fixed-order collateral experiment. The
        # settled derivative cash ledger also contains funding and cash top-ups.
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
            + (self.spot * spot_price + self.perp_equity(perp_price)).sum()
        )

    def sweep(self, nav, wire):
        if wire:
            liquid = self.liquid(True)
            self.cash = min(liquid, self.buffer * nav)
            self.token = liquid - self.cash

    def plan(self, eligible, exits, prices, fee, leverage, wire, cap, scale, reserved=0.0):
        """Choose quantities once. Unfilled sales and future cash flows cannot finance buys."""
        spot, perp, mark = prices
        nav = self.nav(spot, perp)
        spendable = max(0.0, self.liquid(wire) - self.buffer * nav - reserved)
        effective = self.perp_equity(perp)
        unit_margin = np.maximum(0, mark / leverage + mark - perp)
        pair_unit = spot + unit_margin
        fee_unit = fee[0] * spot + fee[1] * perp
        planned = np.full(len(spot), np.nan)
        planned[exits] = 0
        if wire and eligible.any():
            held = (self.spot * spot + effective)[eligible].sum()
            budget = min(cap * nav, (spendable + held) / eligible.sum()) * scale[eligible]
            old = self.short[eligible]
            increasing = budget >= old * pair_unit[eligible]
            signed_fee = np.where(increasing, fee_unit[eligible], -fee_unit[eligible])
            planned[eligible] = np.maximum(
                0, (budget + old * signed_fee) / (pair_unit[eligible] + signed_fee)
            )

        # A US equity sale cannot pay today's margin. Reserve unsettled proceeds
        # explicitly even when reducing a pair. Simultaneous increases share
        # the available budget by requested incremental cost, independently of symbol order.
        def cost(q):
            dq = q - self.short
            spot_out = np.where(self.equity, np.maximum(dq, 0) * spot, dq * spot)
            spot_trade_fee = np.where(self.equity & (dq < 0), 0, abs(dq) * spot * fee[0])
            return spot_out + spot_trade_fee + abs(dq) * perp * fee[1] + q * unit_margin - effective

        mask = np.isfinite(planned) & ~exits
        need = np.where(mask, np.maximum(0, cost(planned)), 0)
        total = need.sum()
        if total > spendable:
            envelope = need * (spendable / total)
            for i in np.flatnonzero(mask & (need > envelope + 1e-14)):
                # Below today's holding, equity sale proceeds settle later. A
                # modest reduction can still require cash for collateral reset.
                old = self.short[i]

                def bill(q, i, old):
                    d = q - old
                    spot_flow = d * spot[i] if d >= 0 or not self.equity[i] else 0
                    fee_s = abs(d) * spot[i] * fee[0][i] if d >= 0 or not self.equity[i] else 0
                    return (
                        spot_flow + fee_s + abs(d) * perp[i] * fee[1][i] + q * unit_margin[i] - effective[i]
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
    ):
        spot, perp, mark = prices
        ids = np.flatnonzero(np.isfinite(planned))
        if not len(ids):
            return
        q = planned[ids]
        old = self.short[ids]
        dq = q - old
        sp, fp = spot[ids], perp[ids]
        if not np.all(np.isfinite(sp + fp + mark[ids])) or np.any(sp <= 0) or np.any(fp <= 0):
            raise ValueError("Missing paired fill price")
        eff = self.perp_equity(perp)[ids]
        posted = q * np.maximum(0, mark[ids] / leverage[ids] + mark[ids] - fp)
        fee_s, fee_p = abs(dq) * sp * fee[0][ids], abs(dq) * fp * fee[1][ids]
        sale = np.where(self.equity[ids] & (dq < 0), -dq * sp - fee_s, 0)
        cost = dq * sp + fee_s + fee_p + posted - eff + sale
        # Release settled proceeds first. If auction gaps exhaust cash, reject
        # submitted quantities that exceed their proportional share of funds.
        accepted = np.ones(len(ids), dtype=bool)
        # Exits/risk reductions may use the buffer. Discretionary increases may not.
        for increasing in (False, True):
            batch = (dq > 0) == increasing
            credit = -cost[batch & (cost < 0)].sum()
            affordable = max(0.0, self.liquid(wire) + credit - (risk_floor if increasing else 0))
            positive = np.where(batch, np.maximum(cost, 0), 0)
            if positive.sum() > affordable + 1e-12:
                # Revert to cash earmarked for each submitted order. A price
                # gap on one pair must not cancel another fully funded pair.
                weights = np.where(positive > 0, claims[ids], 0)
                if weights.sum() == 0:
                    weights = (positive > 0).astype(float)
                envelope = affordable * weights / weights.sum()
                accepted[positive > envelope + 1e-12] = False
            use = np.flatnonzero(accepted & batch)
            if len(use):
                self.spend(cost[use].sum(), wire)
            for k in np.flatnonzero(batch):
                i = ids[k]
                if not accepted[k]:
                    flow["rejections"] += 1
                    kind = "rejected"
                else:
                    if sale[k] > 0:
                        self.pending[settle(i)] += sale[k]
                    self.deposit[i], self.entry[i] = posted[k], fp[k]
                    self.posted_principal[i] = posted[k]
                    self.spot[i] = self.short[i] = q[k]
                    self.next_resize[i] = t + interval[i]
                    flow["fees"] += fee_s[k] + fee_p[k]
                    kind = (
                        "terminal"
                        if terminal
                        else ("exit" if q[k] == 0 else ("enter" if old[k] == 0 else "resize"))
                    )
                self.orders.append(
                    (decision[i], fill[i], self.symbols[i], kind, abs(dq[k]), sp[k], fp[k], old[k], q[k])
                )

    def liquidate(self, risk, mmr, t, when, close_auction, intrabar, flow, exposed=True):
        failed = exposed & (self.short > 0) & (self.perp_equity(risk) <= self.short * risk * mmr)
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
                )
            )
            self.deposit[i] = self.short[i] = self.entry[i] = self.posted_principal[i] = 0.0
            self.next_entry[i] = t + 25
            self.unwind_at[i] = t + int(not self.equity[i] or (intrabar and close_auction[i]))
            flow["liquidations"] += 1
        return failed

    def unwind(self, mask, spot, slip, t, when, settle, flow):
        pending = mask & (self.spot > 0) & (self.short == 0) & (self.unwind_at <= t)
        for i in np.flatnonzero(pending):
            gross = self.spot[i] * spot[i]
            cost = gross * slip[i]
            if self.equity[i]:
                self.pending[settle(i)] += gross - cost
            else:
                self.cash += gross - cost
            self.orders.append(
                (pd.NaT, when, self.symbols[i], "unwind", self.spot[i], spot[i], np.nan, 0.0, 0.0)
            )
            flow["fees"] += cost
            self.spot[i] = 0.0

    def top_up(self, active, mark, leverage, wire, t, flow):
        gap = np.where(active, np.maximum(0.0, self.short * mark / leverage - self.perp_equity(mark)), 0)
        if gap.sum() > 0:
            transfer = gap * min(1.0, self.liquid(wire) / gap.sum())
            self.spend(transfer.sum(), wire)
            self.deposit += transfer
            self.next_resize[(gap > 0) & (gap - transfer < 1e-12)] = t + 24
            flow["margin_shortfall"] += (gap - transfer).sum()


def simulate_common_capital(panels, equity_symbols, token_hourly, wire_open, buffer=0.02, cap=0.15):
    """Start with NAV=1. Hourly output is end-of-bar, indexed by bar start (UTC).

    The 15% cap limits the target spot-plus-margin capital per name. Fixed,
    presubmitted quantities clear together by phase. No cross-margin offsets.
    """
    if not panels or not 0 <= buffer < 1 or not 0 < cap <= 1:
        raise ValueError("Invalid common treasury parameters")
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
    state = _Treasury(symbols, equity_symbols, buffer)
    eq = state.equity

    def column(name, fallback=None):
        return np.column_stack([p[name] if name in p else p[fallback] for p in (panels[s] for s in symbols)])

    spot, perp, mark = column("spot"), column("perp"), column("mark")
    sv, pv = column("spot_value"), column("perp_value", "perp")
    mo, mh = column("mark_open", "mark"), column("mark_high", "mark")
    sp_dec, pp_dec, mp_dec = (
        column("decision_spot", "spot_value"),
        column("decision_perp", "perp"),
        column("decision_mark", "mark"),
    )
    for j, s in enumerate(symbols):
        if "decision_spot" not in panels[s]:
            sp_dec[1:, j], pp_dec[1:, j], mp_dec[1:, j] = sv[:-1, j], pv[:-1, j], mark[:-1, j]
    sf, pf, lev, mmr = column("spot_fee"), column("perp_fee"), column("leverage"), column("mmr")
    if (
        not np.isfinite(sv + pv + mo + mh + mark + sp_dec + pp_dec + mp_dec + lev + sf + pf + mmr).all()
        or (lev < 1).any()
    ):
        raise ValueError("Incomplete common market valuation or leverage")
    enters, exits, tradable, resize = [
        column(k).astype(bool) for k in ("enter", "exit", "trade", "rebalance")
    ]
    funding = column("funding_cash_per_short_unit")
    events_by_hour = defaultdict(list)
    lump_funding = funding.copy()
    for j, s in enumerate(symbols):
        if "funding_events" in panels[s]:
            lump_funding[:, j] = 0
            for row, events in enumerate(panels[s].funding_events):
                for offset, rate, price in events:
                    events_by_hour[row].append((offset, j, rate, price))

    def book_events(t, after_open, now, close, flow):
        failed = np.zeros(len(symbols), dtype=bool)
        for offset, j, rate, price in sorted(events_by_hour.get(t, ())):
            if (offset > 0) != after_open or state.short[j] == 0:
                continue
            received = state.short[j] * rate * price
            state.deposit[j] += received
            flow["funding"] += received
            if (
                state.deposit[j] + state.short[j] * (state.entry[j] - price)
                <= state.short[j] * price * mmr[t, j]
            ):
                risk = mo[t].copy()
                risk[j] = price
                failed |= state.liquidate(
                    risk,
                    mmr[t],
                    t,
                    now + pd.Timedelta(milliseconds=offset),
                    close,
                    False,
                    flow,
                    exposed=np.arange(len(symbols)) == j,
                )
        return failed

    scale = np.column_stack([panels[s].get("deployment_scale", pd.Series(1.0, index=index)) for s in symbols])
    if not (np.isfinite(scale) & (scale > 0) & (scale <= 1)).all():
        raise ValueError("Invalid exposure scale")
    div = column("dividend_per_unit")
    rates, wire_flags = token_hourly.to_numpy(), wire_open.to_numpy(dtype=bool)
    rows = []
    one_hour = pd.Timedelta(hours=1)
    break_ms = pd.Timedelta(milliseconds=1)
    empty = np.full(len(symbols), np.nan)
    crypto_plan = empty.copy()
    cash_floor_crypto = 0.0
    intervals = np.where(eq, 25, 24)  # hours until next opening margin check after this fill
    crypto_claims = np.zeros(len(symbols))
    slip = np.where(eq, 0.0015, 0.002)
    rf = column("rf_h")
    if not np.allclose(rf, rf[:, [0]], rtol=0, atol=1e-10):
        raise ValueError("Mismatched risk-free paths")
    last_plan_time = index[0] - break_ms
    for t, now in enumerate(index):
        end = now + one_hour
        wire = wire_flags[t]
        state.mature(now, wire)
        flow = {
            "fees": 0.0,
            "funding": 0.0,
            "dividends": 0.0,
            "idle_yield": 0.0,
            "liquidations": 0,
            "rejections": 0,
            "margin_shortfall": 0.0,
        }

        def settle(i, close_time=end):
            return next_equity_settlement_time(close_time)

        close = eq & tradable[t]
        fees = sf[t], pf[t]

        def stamps(ts):
            return [ts] * len(symbols)

        state.unwind(~eq & tradable[t], spot[t], slip, t, now, settle, flow)
        failed = state.liquidate(mo[t], mmr[t], t, now, close, False, flow)
        received = state.short * lump_funding[t]
        state.deposit += received
        flow["funding"] += received.sum()
        failed |= state.liquidate(mo[t], mmr[t], t, now, close, False, flow)
        failed |= book_events(t, False, now, close, flow)
        crypto_plan[failed | (state.spot > state.short)] = np.nan
        state.execute(
            crypto_plan,
            (spot[t], perp[t], mo[t]),
            fees,
            lev[t],
            wire,
            t,
            stamps(last_plan_time),
            stamps(now),
            settle,
            flow,
            intervals,
            cash_floor_crypto,
            crypto_claims,
        )
        # Margin rescues have access to the cash buffer even when token transfer is shut.
        due = (t >= state.next_resize) & (state.short > 0)
        state.top_up(due & ((eq & ~close) | (~eq & ~wire & resize[t])), mo[t], lev[t], wire, t, flow)

        # Auction orders: prior official spot and opening derivatives quotes are
        # observable. Crypto valuation at this decision uses the opening quotes.
        prices = (
            np.where(eq, sp_dec[t], spot[t]),
            np.where(eq, pp_dec[t], perp[t]),
            np.where(eq, mp_dec[t], mo[t]),
        )
        blocked = (state.spot > state.short) | (t < state.next_entry)
        sells = close & ~blocked & exits[t] & (state.short > 0)
        buy = close & ~blocked & ~sells & (((state.short == 0) & enters[t]) | ((state.short > 0) & resize[t]))
        if t == len(index) - 1:
            # The preannounced final auction closes the book. Do not submit a
            # discretionary resize that would be immediately offset at that price.
            buy[:] = sells[:] = False
        equity_plan, reserved = state.plan(buy, sells, prices, fees, lev[t], wire, cap, scale[t])
        equity_floor = buffer * state.nav(prices[0], prices[1])
        # In equity archives some funding is timestamped milliseconds after the
        # opening decision. Apply before high-barrier checks and before auction.
        failed_late = book_events(t, True, now, close, flow)
        # Post-open/pre-auction bases for the elapsed hour. Equity close fills
        # start earning next hour. A later high-barrier breach has no timestamp
        # within the bar, so its margin earns nothing for that hour.
        flow["idle_accrual_base"] = state.token
        flow["idle_yield"] = state.token * rates[t]
        state.token += flow["idle_yield"]
        failed_high = state.liquidate(mh[t], mmr[t], t, end, close, True, flow)
        flow["margin_accrual_base"] = state.posted_principal.sum()
        flow["equity_margin_accrual_base"] = state.posted_principal[eq].sum()
        equity_plan[failed_late | failed_high] = np.nan

        # Crypto orders for the next open are decided on the previous crypto
        # close, before any coincident equity auction or its sale receipts.
        if t + 1 < len(index):
            k = t + 1
            prices = (
                np.where(eq, sp_dec[t], sv[t]),
                np.where(eq, pp_dec[t], pv[t]),
                np.where(eq, mo[t], mark[t]),
            )
            blocked = (state.spot > state.short) | (k < state.next_entry)
            ctrade = ~eq & tradable[k] & ~blocked
            sells = ctrade & exits[k] & (state.short > 0)
            buy = (
                ctrade
                & ~sells
                & (
                    ((state.short == 0) & enters[k])
                    | ((state.short > 0) & resize[k] & (k >= state.next_resize))
                )
            )
            crypto_plan, crypto_claims = state.plan(
                buy, sells, prices, (sf[k], pf[k]), lev[k], wire_flags[k], cap, scale[k], reserved.sum()
            )
            cash_floor_crypto = buffer * state.nav(prices[0], prices[1])
            last_plan_time = end - break_ms

        for i in np.flatnonzero(eq & (div[t] > 0) & (state.spot > 0)):
            amount = state.spot[i] * div[t, i]
            state.receivable[now + pd.Timedelta(days=15)] += amount
            flow["dividends"] += amount
        state.unwind(close, spot[t], slip, t, end, settle, flow)
        state.execute(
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
        )
        if t == len(index) - 1:
            # Terminal mark-to-exit: value at observed close, charge both legs;
            # equity proceeds remain subject to settlement. Orphan hedges pay
            # emergency execution costs at an eligible close.
            if np.any(eq & (state.spot > 0) & ~close):
                raise ValueError("Equity inventory requires a tradable terminal close")
            state.unwind(~eq | close, sv[t], slip, len(index) + 1, end, settle, flow)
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
            )
        nav = state.nav(sv[t], pv[t])
        state.sweep(nav, wire)
        marked = state.perp_equity(pv[t])
        spent = state.spot * sv[t] + marked
        short = state.short * mark[t]
        if nav <= 0 or min(state.cash, state.token, state.broker) < -1e-10:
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
                spot_value=(state.spot * sv[t]).sum(),
                crypto_short=short[~eq].sum(),
                equity_short=short[eq].sum(),
                crypto_deployed=spent[~eq].sum(),
                equity_deployed=spent[eq].sum(),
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
        ],
    )
