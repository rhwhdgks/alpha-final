"""③ P0-Fixed Two-Account Perpetual-Spot Carry Simulator & 2×2 Collateral Decomposition.

Fixes all P0/P1 audit issues identified by gpt-6.2-sol & gpt-6.2-astra:
  1. Strict causal execution: signal from bar t-1 close executes at bar t open (`fill_ts > decision_ts`).
  2. Mark-only liquidation: checked strictly against `M_high`, never `max(M_high, F_close)`; missing
     mark bars are counted rather than filled with trade close.
  3. Exact funding ordering: funding settled at bar open (`00/08/16 UTC`) BEFORE bar-open trades and
     intrabar liquidation checks, and never discarded on liquidation bars.
  4. Exact entry & piecewise rebalancing budget: `q = W / (S + F/(L*(1-h)) + cS*S + cF*F)` so
     effective initial leverage is strictly `L` (not `L * F/S`), and fees hit NAV immediately.
  5. Causal post-liquidation spot unwind: removes synthetic `S_liq = F_liq*(S_prev/F_prev)` ratio;
     spot leg unwinds causally at next bar open (`S_open[t+1]`) with taker + slippage cost.
  6. Exact elapsed-hour rebalancing + optional official Fedwire transfer delay (`fedwire_rebal_delay`).
  7. Excess-return Sharpe (`std(ret - rf, ddof=1)`), initial NAV included, explicit dollar attribution,
     and end-of-sample close-out fee adjustment.

Compact modeling assumptions (documented in configs & summary manifest):
  - Fixed MMR (`0.5%`, stress `1.0%`), isolated margin forfeiture (unpledged haircut reserve retained),
    and fixed fee-tier rates (`low/medium/high`).
  - Pre-2024 tokenized treasury yield uses counterfactual `DTB3 - fee_drag`; OES terms (`h=2%`,
    custody `25bp`) and BFUSD snapshot APR are parameterized scenarios.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from finda_perp.collateral.calendar import build_fedwire_open_dates
from finda_perp.evaluation import excess_sharpe
from finda_perp.strategies.arb_replication import FEE_TIERS, HOURS_PER_YEAR, KAPPA_ANN, compute_rho


@dataclass(frozen=True)
class CollateralSpec:
    name: str
    idle_yield_mode: str         # "zero", "tt", "aave_proxy", "bfusd", "rwusd", "fixed"
    margin_yield_mode: str       # "zero", "tt", "bfusd", "rwusd", "fixed"
    haircut: float = 0.0         # h in [0, 1); effective margin = M * (1 - h)
    fee_drag_ann: float = 0.0015 # e.g. 15bp USTB / 45bp OES BUIDL (20bp+25bp)
    fixed_idle_apr: float = 0.0
    fixed_margin_apr: float = 0.0
    margin_yield_to_spot: bool = False  # True for RWUSD (rewards credited to spot account)
    fedwire_rebal_delay: bool = False   # True for external redemption-path tokens (BUIDL/USYC non-OES)
    pool_covers_rebal: bool = False     # True if instant on-chain pool covers Fedwire-closed top-ups
    is_scenario_assumption: bool = False


def default_collateral_suite() -> Dict[str, CollateralSpec]:
    """Standard 2×2 decomposition cells + institutional benchmarks & Fedwire delay path."""
    return {
        "USDT_0_0": CollateralSpec(
            name="USDT (0% idle / 0% margin)",
            idle_yield_mode="zero",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0,
        ),
        "TT_MarginOnly_0_1": CollateralSpec(
            name="TT Margin-Only (0% idle / TT margin)",
            idle_yield_mode="zero",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0015,
            is_scenario_assumption=True,
        ),
        "TT_IdleOnly_1_0": CollateralSpec(
            name="TT Idle-Only (TT idle / 0% margin)",
            idle_yield_mode="tt",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0015,
        ),
        "TT_Full_1_1_Ideal": CollateralSpec(
            name="TT Full Ideal (TT idle / TT margin, h=2%, -15bp)",
            idle_yield_mode="tt",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0015,
            is_scenario_assumption=True,
        ),
        "OES_BUIDL_Scenario": CollateralSpec(
            name="OES BUIDL Scenario (TT idle+margin, h=2%, -45bp)",
            idle_yield_mode="tt",
            margin_yield_mode="tt",
            haircut=0.02,
            fee_drag_ann=0.0045,  # 20bp fund + 25bp custody assumption
            is_scenario_assumption=True,
        ),
        "TT_IdleOnly_FedwireDelay": CollateralSpec(
            name="TT Redemption Path (TT idle -15bp / 0% margin + Official Fedwire delay)",
            idle_yield_mode="tt",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0015,
            fedwire_rebal_delay=True,
            pool_covers_rebal=False,
        ),
        "BFUSD_Internal_Base": CollateralSpec(
            name="BFUSD Internal (2.93% snap / exchange credit exposed)",
            idle_yield_mode="bfusd",
            margin_yield_mode="bfusd",
            haircut=0.001,  # CVR 99.9%
            fee_drag_ann=0.0,
            fixed_idle_apr=0.0293,
            fixed_margin_apr=0.0293,
            is_scenario_assumption=True,
        ),
        "BFUSD_Internal_Bear0": CollateralSpec(
            name="BFUSD Bear Stress (0% yield / exchange credit exposed)",
            idle_yield_mode="zero",
            margin_yield_mode="zero",
            haircut=0.001,
            fee_drag_ann=0.0,
        ),
        "RWUSD_Internal": CollateralSpec(
            name="RWUSD Internal (T-bill - 25bp, CVR 99.9%, yield->spot)",
            idle_yield_mode="rwusd",
            margin_yield_mode="rwusd",
            haircut=0.001,
            fee_drag_ann=0.0025,
            margin_yield_to_spot=True,
            is_scenario_assumption=True,
        ),
        "Aave_Idle_USDT_Margin": CollateralSpec(
            name="Aave External Idle (empirical/proxy / 0% margin)",
            idle_yield_mode="aave_proxy",
            margin_yield_mode="zero",
            haircut=0.0,
            fee_drag_ann=0.0050,
            is_scenario_assumption=True,
        ),
    }


def _resolve_hourly_rates(
    dtb3_ann: np.ndarray,
    spec: CollateralSpec,
    aave_ann: Optional[np.ndarray] = None,
    custom_idle_ann: Optional[np.ndarray] = None,
    custom_margin_ann: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (idle_rate_ann, margin_rate_ann) arrays strictly non-negative."""
    n = len(dtb3_ann)

    def _one(mode: str, fixed_val: float, custom_arr: Optional[np.ndarray]) -> np.ndarray:
        if mode == "zero":
            return np.zeros(n, dtype=float)
        if mode in ("tt", "rwusd"):
            return np.maximum(0.0, dtb3_ann - spec.fee_drag_ann)
        if mode == "bfusd":
            return np.full(n, max(0.0, fixed_val), dtype=float)
        if mode == "empirical":
            if custom_arr is None:
                raise ValueError("custom_idle_ann / custom_margin_ann required for empirical yield mode")
            if not np.all(np.isfinite(custom_arr)):
                raise ValueError("Empirical yield series contains NaN (bfill forbidden)")
            return np.maximum(0.0, custom_arr - spec.fee_drag_ann)
        if mode == "aave_proxy":
            if aave_ann is not None:
                return np.where(
                    np.isfinite(aave_ann),
                    np.maximum(0.0, aave_ann),
                    np.maximum(0.0, dtb3_ann - spec.fee_drag_ann),
                )
            return np.maximum(0.0, dtb3_ann - spec.fee_drag_ann)
        if mode == "fixed":
            return np.full(n, max(0.0, fixed_val), dtype=float)
        raise ValueError(f"Unknown yield mode: {mode}")

    return (
        _one(spec.idle_yield_mode, spec.fixed_idle_apr, custom_idle_ann),
        _one(spec.margin_yield_mode, spec.fixed_margin_apr, custom_margin_ann),
    )


def simulate_carry_p0_fixed(
    df: pd.DataFrame,
    leverage: float = 3.0,
    spec: CollateralSpec | None = None,
    tier: str = "low",
    rebal_hours: Optional[float] = 24.0,
    mmr: float = 0.005,
    taker_spot: float = 0.001,
    liq_slip: float = 0.001,
    cooldown_hours: float = 24.0,
    initial_wealth: float = 1.0,
    aave_ann: Optional[np.ndarray] = None,
    custom_idle_ann: Optional[np.ndarray] = None,
    custom_margin_ann: Optional[np.ndarray] = None,
) -> Tuple[dict, pd.DataFrame]:
    """Run P0-fixed long-spot / short-perp hourly carry simulation.

    Required columns in `df` (sorted ascending by UTC `time`):
      `time`, `S_open`, `S_close`, `F_open`, `F_close`, `M_open`, `M_high`, `fr`, `has_funding`, `dtb3`.
      Optional: `funding_mark`, `mark_missing`.
    """
    if leverage <= 0.0:
        raise ValueError("leverage must be positive")
    if tier not in FEE_TIERS:
        raise ValueError(f"Unknown fee tier: {tier}")
    if spec is None:
        spec = default_collateral_suite()["USDT_0_0"]
    if not (0.0 <= spec.haircut < 1.0):
        raise ValueError("haircut must be in [0, 1)")
    if mmr < 0.0 or mmr >= 1.0:
        raise ValueError("mmr must be in [0, 1)")

    n = len(df)
    if n < 3:
        raise ValueError("Need at least 3 hourly bars")

    c_s, c_f = FEE_TIERS[tier]
    threshold = KAPPA_ANN * 2.0 * (c_s + c_f)
    h = spec.haircut

    times = pd.to_datetime(df["time"], utc=True)
    ts_ns = times.astype("int64").to_numpy()
    hour_ns = 3600 * 1_000_000_000

    S_open = df["S_open"].to_numpy(dtype=float)
    S_close = df["S_close"].to_numpy(dtype=float)
    F_open = df["F_open"].to_numpy(dtype=float)
    F_close = df["F_close"].to_numpy(dtype=float)
    M_open = df["M_open"].to_numpy(dtype=float) if "M_open" in df.columns else F_open.copy()
    M_high = df["M_high"].to_numpy(dtype=float)
    fr_arr = df["fr"].fillna(0.0).to_numpy(dtype=float)
    has_fund = df["has_funding"].fillna(False).to_numpy(dtype=bool)
    f_mark = (
        df["funding_mark"].to_numpy(dtype=float)
        if "funding_mark" in df.columns
        else np.full(n, np.nan)
    )
    dtb3 = df["dtb3"].to_numpy(dtype=float)
    mark_miss = (
        df["mark_missing"].to_numpy(dtype=bool)
        if "mark_missing" in df.columns
        else (~np.isfinite(M_high))
    )

    if spec.fedwire_rebal_delay and not spec.pool_covers_rebal:
        fed_open = build_fedwire_open_dates(
            (times.iloc[0] - pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
            (times.iloc[-1] + pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
        )
        fed_open_set = set(fed_open.strftime("%Y-%m-%d"))
        et_times = times.dt.tz_convert("America/New_York")
        # Official Fedwire Funds operating hours:
        #   Opens 21:00 ET on the evening preceding a Fedwire business day, closes 19:00 ET on that day.
        et_dates = et_times.dt.strftime("%Y-%m-%d")
        et_next_dates = (et_times + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
        et_hours = et_times.dt.hour.to_numpy()
        fedwire_available = np.array(
            [
                ((d in fed_open_set) and (hr < 19)) or ((nd in fed_open_set) and (hr >= 21))
                for d, nd, hr in zip(et_dates, et_next_dates, et_hours)
            ],
            dtype=bool,
        )
    else:
        fedwire_available = np.ones(n, dtype=bool)

    rho = compute_rho(
        pd.Series(S_close),
        pd.Series(F_close),
        pd.Series(dtb3),
    ).to_numpy(dtype=float)

    r_idle_ann, r_margin_ann = _resolve_hourly_rates(
        dtb3,
        spec,
        aave_ann=aave_ann,
        custom_idle_ann=custom_idle_ann,
        custom_margin_ann=custom_margin_ann,
    )

    # Portfolio state
    idle_cash = float(initial_wealth)
    spot_qty = 0.0
    perp_qty = 0.0
    margin_principal = 0.0
    perp_cash = 0.0
    f_entry = 0.0
    active = False
    pending_spot_unwind = False
    last_rebal_ns = -1
    cooldown_until_ns = -1

    # Counters & Attribution
    n_entries = 0
    n_normal_exits = 0
    n_liquidations = 0
    n_rebalances = 0
    n_rebal_delayed_episodes = 0
    n_entry_delayed_episodes = 0
    in_rebal_delay_episode = False
    in_entry_delay_episode = False
    n_mark_missing_active = 0
    n_fund_liq_open = 0
    n_open_gap_liq = 0

    tot_fees = 0.0
    tot_funding = 0.0
    tot_idle_yield = 0.0
    tot_margin_yield = 0.0
    tot_liq_loss = 0.0

    nav_arr = np.empty(n, dtype=float)
    active_arr = np.zeros(n, dtype=bool)
    liq_arr = np.zeros(n, dtype=bool)
    ret_arr = np.zeros(n, dtype=float)
    idle_bal_arr = np.zeros(n, dtype=float)
    margin_bal_arr = np.zeros(n, dtype=float)

    prev_nav = float(initial_wealth)
    last_s_price = float(S_close[0]) if np.isfinite(S_close[0]) else float(S_open[0])
    last_f_price = float(F_close[0]) if np.isfinite(F_close[0]) else float(F_open[0])

    for t in range(n):
        cur_ns = int(ts_ns[t])
        s_o, s_c = S_open[t], S_close[t]
        f_o, f_c = F_open[t], F_close[t]
        m_o, m_h = M_open[t], M_high[t]
        if np.isfinite(s_o) and s_o > 0.0:
            last_s_price = s_o
        if np.isfinite(f_o) and f_o > 0.0:
            last_f_price = f_o
        prices_open_ok = np.isfinite(s_o) and np.isfinite(f_o) and s_o > 0.0 and f_o > 0.0

        # 1. Causal post-liquidation spot unwind at bar t OPEN
        if pending_spot_unwind and spot_qty > 0.0 and np.isfinite(s_o) and s_o > 0.0:
            gross_spot = spot_qty * s_o
            cost = gross_spot * (taker_spot + liq_slip)
            idle_cash += gross_spot - cost
            tot_fees += cost
            spot_qty = 0.0
            pending_spot_unwind = False

        # 2A. Open-gap mark liquidation check on ALL active bars BEFORE funding/orders (Sol P0 fix)
        if active and np.isfinite(m_o) and m_o > 0.0:
            eff_eq_pre = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - m_o)
            if eff_eq_pre <= mmr * perp_qty * m_o:
                tot_liq_loss += max(0.0, margin_principal * (1.0 - h) + perp_cash)
                idle_cash += h * margin_principal
                margin_principal = 0.0
                perp_cash = 0.0
                perp_qty = 0.0
                active = False
                pending_spot_unwind = True  # causal spot unwind at next bar open
                in_rebal_delay_episode = False
                n_liquidations += 1
                n_open_gap_liq += 1
                liq_arr[t] = True
                cooldown_until_ns = cur_ns + int((cooldown_hours + 1.0) * hour_ns)

        # 2B. Funding settlement at bar t OPEN (00/08/16 UTC) BEFORE trades & intrabar checks
        if active and has_fund[t]:
            p_fund = (
                f_mark[t]
                if (np.isfinite(f_mark[t]) and f_mark[t] > 0.0)
                else (m_o if (np.isfinite(m_o) and m_o > 0.0) else (f_o if prices_open_ok else last_f_price))
            )
            f_cf = perp_qty * p_fund * fr_arr[t]  # short perp receives +q * P * fr
            perp_cash += f_cf
            tot_funding += f_cf

            p_chk = m_o if (np.isfinite(m_o) and m_o > 0.0) else p_fund
            eff_eq_open = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - p_chk)
            mm_open = mmr * perp_qty * p_chk
            if eff_eq_open <= mm_open:
                tot_liq_loss += max(0.0, margin_principal * (1.0 - h) + perp_cash)
                idle_cash += h * margin_principal
                margin_principal = 0.0
                perp_cash = 0.0
                perp_qty = 0.0
                active = False
                pending_spot_unwind = True  # causal spot unwind at next bar open
                in_rebal_delay_episode = False
                n_liquidations += 1
                n_fund_liq_open += 1
                liq_arr[t] = True
                cooldown_until_ns = cur_ns + int((cooldown_hours + 1.0) * hour_ns)

        # 3. Causal Signal Execution at bar t OPEN (signal formed at bar t-1 close)
        if t > 0 and prices_open_ok and not pending_spot_unwind:
            sig_rho = rho[t - 1]
            if active:
                if np.isfinite(sig_rho) and sig_rho <= 0.0:
                    fee_s = c_s * s_o * perp_qty
                    fee_f = c_f * f_o * perp_qty
                    realized_perp = perp_qty * (f_entry - f_o)
                    eff_perp = margin_principal * (1.0 - h) + perp_cash + realized_perp
                    perp_net = h * margin_principal + max(0.0, eff_perp - fee_f)
                    idle_cash += spot_qty * s_o - fee_s + perp_net
                    tot_fees += fee_s + fee_f
                    spot_qty = 0.0
                    perp_qty = 0.0
                    margin_principal = 0.0
                    perp_cash = 0.0
                    active = False
                    in_rebal_delay_episode = False
                    n_normal_exits += 1
                elif rebal_hours is not None and (cur_ns - last_rebal_ns) >= int(rebal_hours * hour_ns):
                    eff_perp = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - f_o)
                    if eff_perp > 0.0:
                        v_curr = idle_cash + spot_qty * s_o + h * margin_principal + eff_perp
                        a = s_o + f_o / (leverage * (1.0 - h))
                        b = c_s * s_o + c_f * f_o
                        q_old = perp_qty
                        if v_curr >= a * q_old:
                            q_new = (v_curr + b * q_old) / (a + b)
                        else:
                            q_new = max(0.0, (v_curr - b * q_old) / (a - b)) if (a > b) else 0.0

                        m_target = q_new * f_o / (leverage * (1.0 - h))
                        curr_perp_total = h * margin_principal + eff_perp
                        needs_margin_topup = m_target > (curr_perp_total + 1e-12)

                        if needs_margin_topup and not fedwire_available[t]:
                            if not in_rebal_delay_episode:
                                n_rebal_delayed_episodes += 1
                                in_rebal_delay_episode = True
                        elif v_curr > 0.0 and q_new > 0.0:
                            fee = b * abs(q_new - q_old)
                            tot_fees += fee
                            spot_qty = q_new
                            perp_qty = q_new
                            f_entry = f_o
                            margin_principal = m_target
                            perp_cash = 0.0
                            idle_cash = max(0.0, v_curr - fee - q_new * s_o - margin_principal)
                            last_rebal_ns = cur_ns
                            in_rebal_delay_episode = False
                            n_rebalances += 1
            else:
                if (
                    np.isfinite(sig_rho)
                    and sig_rho > threshold
                    and cur_ns >= cooldown_until_ns
                    and idle_cash > 1e-9
                ):
                    if not fedwire_available[t]:
                        # External idle tokens cannot redeem for fresh entry while Fedwire is closed
                        if not in_entry_delay_episode:
                            n_entry_delayed_episodes += 1
                            in_entry_delay_episode = True
                    else:
                        denom = s_o + f_o / (leverage * (1.0 - h)) + c_s * s_o + c_f * f_o
                        q_new = idle_cash / denom
                        fee = (c_s * s_o + c_f * f_o) * q_new
                        m_new = q_new * f_o / (leverage * (1.0 - h))
                        tot_fees += fee
                        spot_qty = q_new
                        perp_qty = q_new
                        f_entry = f_o
                        margin_principal = m_new
                        perp_cash = 0.0
                        idle_cash = max(0.0, idle_cash - fee - q_new * s_o - m_new)
                        active = True
                        last_rebal_ns = cur_ns
                        in_entry_delay_episode = False
                        in_rebal_delay_episode = False
                        n_entries += 1
                else:
                    in_entry_delay_episode = False

        # 4. Intrabar Mark-Only Liquidation Check (M_high ONLY)
        if active:
            if mark_miss[t] or not np.isfinite(m_h) or m_h <= 0.0:
                n_mark_missing_active += 1
            else:
                eff_eq_worst = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - m_h)
                mm_worst = mmr * perp_qty * m_h
                if eff_eq_worst <= mm_worst:
                    tot_liq_loss += max(0.0, margin_principal * (1.0 - h) + perp_cash)
                    idle_cash += h * margin_principal
                    margin_principal = 0.0
                    perp_cash = 0.0
                    perp_qty = 0.0
                    active = False
                    pending_spot_unwind = True  # spot unwinds causally at next bar open
                    in_rebal_delay_episode = False
                    n_liquidations += 1
                    liq_arr[t] = True
                    cooldown_until_ns = cur_ns + int((cooldown_hours + 1.0) * hour_ns)

        # Record pre-yield balances for fixed-order-path 2x2 attribution
        idle_bal_arr[t] = idle_cash
        margin_bal_arr[t] = margin_principal if active else 0.0

        # 5. Hourly Yield Accrual (post-liquidation so liquidated margin earns zero phantom yield)
        r_i_h = r_idle_ann[t] / HOURS_PER_YEAR
        r_m_h = r_margin_ann[t] / HOURS_PER_YEAR
        if idle_cash > 0.0 and r_i_h > 0.0:
            iy = idle_cash * r_i_h
            idle_cash += iy
            tot_idle_yield += iy
        if active and margin_principal > 0.0 and r_m_h > 0.0:
            my = margin_principal * r_m_h
            if spec.margin_yield_to_spot:
                idle_cash += my
            else:
                margin_principal += my
            tot_margin_yield += my

        # 6. End-of-Bar Mark-to-Market NAV (separate per-leg fallback; never mixes S and F)
        if np.isfinite(s_c) and s_c > 0.0:
            last_s_price = s_c
        if np.isfinite(f_c) and f_c > 0.0:
            last_f_price = f_c
        s_mtm = s_c if (np.isfinite(s_c) and s_c > 0.0) else last_s_price
        f_mtm = f_c if (np.isfinite(f_c) and f_c > 0.0) else last_f_price
        if active:
            eff_end = margin_principal * (1.0 - h) + perp_cash + perp_qty * (f_entry - f_mtm)
            perp_end = h * margin_principal + max(0.0, eff_end)
            nav_t = idle_cash + spot_qty * s_mtm + perp_end
        elif pending_spot_unwind and spot_qty > 0.0:
            nav_t = idle_cash + spot_qty * s_mtm
        else:
            nav_t = idle_cash
        nav_t = max(nav_t, 0.0)
        nav_arr[t] = nav_t
        active_arr[t] = active
        ret_arr[t] = (nav_t / prev_nav - 1.0) if prev_nav > 1e-12 else 0.0
        prev_nav = nav_t

    # Deduct end-of-sample close-out fee if still open
    open_at_end = bool(active or pending_spot_unwind)
    if active and np.isfinite(S_close[-1]) and np.isfinite(F_close[-1]):
        end_fee = (c_s * S_close[-1] + c_f * F_close[-1]) * perp_qty
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        prev_before_last = nav_arr[-2] if n >= 2 else initial_wealth
        ret_arr[-1] = (nav_arr[-1] / prev_before_last - 1.0) if prev_before_last > 1e-12 else 0.0
    elif pending_spot_unwind and spot_qty > 0.0 and np.isfinite(S_close[-1]):
        end_fee = spot_qty * S_close[-1] * (taker_spot + liq_slip)
        nav_arr[-1] = max(0.0, nav_arr[-1] - end_fee)
        tot_fees += end_fee
        prev_before_last = nav_arr[-2] if n >= 2 else initial_wealth
        ret_arr[-1] = (nav_arr[-1] / prev_before_last - 1.0) if prev_before_last > 1e-12 else 0.0

    elapsed_hours = max((ts_ns[-1] - ts_ns[0]) / hour_ns + 1.0, 1.0)
    years = elapsed_hours / HOURS_PER_YEAR
    final_nav = float(nav_arr[-1])
    ann_ret_pct = float(((final_nav / initial_wealth) ** (1.0 / years) - 1.0) * 100.0) if final_nav > 0.0 else -100.0

    nav_with_init = np.concatenate([[initial_wealth], nav_arr])
    peak = np.maximum.accumulate(nav_with_init)
    mdd_pct = float(((nav_with_init / peak) - 1.0).min() * 100.0)

    rf_h = dtb3 / HOURS_PER_YEAR
    sr_excess = excess_sharpe(ret_arr, rf_h, periods_per_year=HOURS_PER_YEAR)

    out_df = pd.DataFrame({
        "time": times,
        "nav": nav_arr,
        "ret": ret_arr,
        "rf_h": rf_h,
        "active": active_arr,
        "liquidated": liq_arr,
        "idle_bal": idle_bal_arr,
        "margin_bal": margin_bal_arr,
    })

    summary = {
        "collateral": spec.name,
        "leverage": float(leverage),
        "tier": tier,
        "rebal_hours": rebal_hours if rebal_hours is not None else -1,
        "mmr": float(mmr),
        "haircut": float(h),
        "AnnRet_pct": round(ann_ret_pct, 2),
        "ExcessSharpe": round(sr_excess, 2) if np.isfinite(sr_excess) else float("nan"),
        "MaxDD_pct": round(mdd_pct, 2),
        "FinalNAV": round(final_nav, 4),
        "Active_pct": round(float(active_arr.mean()) * 100.0, 2),
        "Entries": int(n_entries),
        "NormalExits": int(n_normal_exits),
        "Liquidations": int(n_liquidations),
        "OpenAtEnd": open_at_end,
        "Rebalances": int(n_rebalances),
        "RebalDelayedEpisodes": int(n_rebal_delayed_episodes),
        "EntryDelayedEpisodes": int(n_entry_delayed_episodes),
        "MarkMissingActiveBars": int(n_mark_missing_active),
        "FundOpenLiqs": int(n_fund_liq_open),
        "OpenGapLiqs": int(n_open_gap_liq),
        "PnL_IdleYield_pct": round(tot_idle_yield / initial_wealth * 100.0, 2),
        "PnL_MarginYield_pct": round(tot_margin_yield / initial_wealth * 100.0, 2),
        "PnL_Funding_pct": round(tot_funding / initial_wealth * 100.0, 2),
        "PnL_Fees_pct": round(tot_fees / initial_wealth * 100.0, 2),
        "PnL_LiqForfeit_pct": round(tot_liq_loss / initial_wealth * 100.0, 2),
    }
    return summary, out_df


def compute_fixed_path_2x2_attribution(
    df: pd.DataFrame,
    leverage: float = 4.0,
    tier: str = "low",
    rebal_hours: Optional[float] = 24.0,
    haircut: float = 0.02,
    fee_drag_ann: float = 0.0015,
    initial_wealth: float = 1.0,
) -> dict:
    """Exact zero-reinvestment 2x2 dollar attribution holding the order/quantity/balance path strictly fixed.

    Runs the zero-yield matched-haircut baseline (`h`) once to lock the exact hourly `(idle_bal_t, margin_bal_t)`
    path, then applies `r_tt_h = max(0, dtb3 - fee_drag_ann) / 8760` additively with ZERO feedback into future
    order quantities (solves the reinvestment-interaction critique from gpt-6.2-astra & gpt-6.2-sol).
    """
    base_h0 = CollateralSpec("USDT_0_0", "zero", "zero", haircut=0.0, fee_drag_ann=0.0)
    base_h = CollateralSpec("ZeroYield_MatchedH", "zero", "zero", haircut=haircut, fee_drag_ann=0.0)
    s_h0, _ = simulate_carry_p0_fixed(df, leverage=leverage, spec=base_h0, tier=tier, rebal_hours=rebal_hours, initial_wealth=initial_wealth)
    s_h, curve_h = simulate_carry_p0_fixed(df, leverage=leverage, spec=base_h, tier=tier, rebal_hours=rebal_hours, initial_wealth=initial_wealth)

    dtb3 = df["dtb3"].to_numpy(dtype=float)
    r_tt_h = np.maximum(0.0, dtb3 - fee_drag_ann) / HOURS_PER_YEAR
    idle_add = float(np.sum(curve_h["idle_bal"].to_numpy() * r_tt_h))
    margin_add = float(np.sum(curve_h["margin_bal"].to_numpy() * r_tt_h))
    years = max(len(df) / HOURS_PER_YEAR, 1e-6)
    haircut_drag_nav = float(s_h["FinalNAV"] - s_h0["FinalNAV"])

    tot_yield = idle_add + margin_add
    idle_share = (idle_add / tot_yield * 100.0) if tot_yield > 1e-12 else 0.0
    margin_share = (margin_add / tot_yield * 100.0) if tot_yield > 1e-12 else 0.0
    return {
        "leverage": float(leverage),
        "haircut": float(haircut),
        "fee_drag_bps": round(fee_drag_ann * 10000.0, 1),
        "Base_USDT_FinalNAV": s_h0["FinalNAV"],
        "Base_MatchedH_FinalNAV": s_h["FinalNAV"],
        "Haircut_NotionalDilution_pctInit": round(haircut_drag_nav / initial_wealth * 100.0, 3),
        "FixedPath_IdleYield_pctInit": round(idle_add / initial_wealth * 100.0, 3),
        "FixedPath_MarginYield_pctInit": round(margin_add / initial_wealth * 100.0, 3),
        "FixedPath_TotalYield_pctInit": round(tot_yield / initial_wealth * 100.0, 3),
        "FixedPath_Interaction_pctInit": 0.0,
        "Idle_Share_of_Yield_pct": round(idle_share, 1),
        "Margin_Share_of_Yield_pct": round(margin_share, 1),
        "Ann_IdleYield_pctp": round((idle_add / initial_wealth) / years * 100.0, 3),
        "Ann_MarginYield_pctp": round((margin_add / initial_wealth) / years * 100.0, 3),
        "Avg_Idle_Frac_pct": round(float((curve_h["idle_bal"] / np.maximum(curve_h["nav"], 1e-9)).mean()) * 100.0, 1),
        "Avg_Margin_Frac_pct": round(float((curve_h["margin_bal"] / np.maximum(curve_h["nav"], 1e-9)).mean()) * 100.0, 1),
    }
