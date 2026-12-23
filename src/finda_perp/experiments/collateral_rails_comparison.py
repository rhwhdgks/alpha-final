"""M1 Account-Size Collateral Rails Comparison & M4 Official Aave Horizon Cap Audit.

Produces six verified tables under `results/runs/collateral_rails_comparison/`:
  1. `account_size_eligibility.csv`: Ticket-threshold & contractual eligibility across
     $100K/$1M/$2M/$10M for USDC/USDT 0%, Binance BFUSD/RWUSD/LDUSDT, USYC OES, BUIDL OES.
  2. `custody_and_native_spread_sensitivity.csv`: Exact OU common-capital ledger CAGR across
     OES custody fees (0/10/25/50bp) and exchange-native signed net-spread scenarios
     (-100..+150bp applied on continuous annualized rates before 0-floor) across Stress, Main,
     and published 464d USYC windows.
  3. `breakeven_default_probability.csv`: Exact annual break-even exchange default probability p*
     and continuous hazard lambda* allowing non-zero residual OES loss-given-default L_O >= 0.
  4. `ledger_implied_breakeven.csv`: Break-even default probabilities implied by measured 464d
     USYC ledger CAGR gaps between Exchange-Native scenarios and Segregated OES.
  5. `fixed_fee_scale_breakeven.csv`: Minimum AUM A* = F_fixed / max_drag_bp across fixed annual
     institutional OES/custody fee tiers.
  6. `aave_horizon_cap_audit.csv`: Official Aave Horizon USYC launch supply-cap ($11.3M on
     2025-09-12) looping capacity audit, keeping launch-cap and 2025-12-12 LTV dates distinct.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.collateral.token_reports import hourly_returns, load_reports
from finda_perp.experiments.carry_robustness_and_empirical import load_asset_panels
from finda_perp.experiments.collateral_rails_protocol import (
    AAVE_HORIZON_CAP_SPEC,
    AAVE_HORIZON_CONCENTRATION_LIMITS,
    AAVE_HORIZON_LEVERAGES,
    ACCOUNT_SIZES_USD,
    BREAKEVEN_DELTA_R_BP,
    BREAKEVEN_LGD_NATIVE,
    BREAKEVEN_LGD_OES,
    COLLATERAL_RAILS,
    CUSTODY_FEE_GRID_BP,
    FIXED_ANNUAL_FEE_USD_GRID,
    MAX_FEE_DRAG_BP_GRID,
    NATIVE_SPREAD_GRID_BP,
    breakeven_default_probability,
    min_aum_for_fixed_fee,
)
from finda_perp.experiments.crypto_conference_validation import (
    BINANCE_MMR_BRACKETS,
    _build_realistic_panels,
    prepare_tiered_krestenko_schedules,
)
from finda_perp.experiments.crypto_dynamic_collateral import (
    ACCT_COLS,
    HOURS_PER_YEAR,
    OUT,
    prepare_crypto_context,
)
from finda_perp.experiments.crypto_token_carry import custodian_hourly
from finda_perp.experiments.optimal_buffer_protocol import (
    AUM_USD_BASE,
    BASELINE_BUFFER,
    CAP_PER_SYMBOL,
    HAIRCUT_BASE,
    IMPACT_Y_BASE,
    REBALANCE_DEADBAND,
    usyc_uniform_accrual_hourly,
)
from finda_perp.strategies.common_capital import simulate_common_capital

DIRECTORY = OUT.parent / "collateral_rails_comparison"
SIGNAL = "ou_cost_amort"

M1_WINDOWS: tuple[tuple[str, str, str, str], ...] = (
    ("Stress", "2021-04-01 00:00:00+00:00", "2024-03-31 23:00:00+00:00", "dtb3_proxy"),
    ("Main", "2024-04-01 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "dtb3_proxy"),
    ("USYC_Published", "2025-07-25 00:00:00+00:00", "2026-10-31 23:00:00+00:00", "usyc_oracle"),
)


def apply_signed_annual_spread(continuous_hourly: pd.Series, spread_bp: float) -> pd.Series:
    """Apply signed annual spread (in bp) at the annualized rate level, then convert to hourly.

    Prevents the sparse-oracle zero-clipping collapse where adding a negative hourly spread
    to 0.0 non-report hours gets clipped away. Requires a continuous hourly accrual input.
    """
    ann_base = np.expm1(np.log1p(continuous_hourly.clip(lower=-0.99)) * HOURS_PER_YEAR)
    ann_adj = (ann_base + float(spread_bp) / 1e4).clip(lower=0.0)
    return pd.Series(np.expm1(np.log1p(ann_adj) / HOURS_PER_YEAR), index=continuous_hourly.index, dtype=float)


def build_account_size_eligibility_table() -> pd.DataFrame:
    rows = []
    for aum in ACCOUNT_SIZES_USD:
        token_after_5pct = aum * (1.0 - BASELINE_BUFFER)
        for spec in COLLATERAL_RAILS:
            meets_direct_5pct = token_after_5pct >= spec.min_direct_token_usd
            meets_direct_0pct = aum >= spec.min_direct_token_usd
            meets_oes_aum = aum >= spec.typical_oes_aum_min_usd
            if spec.min_direct_token_usd == 0.0:
                ticket_status = "Passes ticket ($0 min; on-exchange)"
            elif not meets_direct_0pct:
                ticket_status = "Below issuer minimum"
            elif not meets_direct_5pct:
                ticket_status = "Borderline ($95K < $100K at 5% cash; needs 0% buf or >=$105.3K)"
            elif not meets_oes_aum:
                ticket_status = "Passes token min; below typical $1M OES AUM threshold"
            else:
                ticket_status = "Passes direct token & typical OES AUM thresholds (KYC/contractual onboarding still required)"
            rows.append(
                {
                    "account_size_usd": int(aum),
                    "token_alloc_at_5pct_buf_usd": int(round(token_after_5pct)),
                    "rail_id": spec.rail_id,
                    "label": spec.label,
                    "custody_model": spec.custody_model,
                    "min_direct_token_usd": int(spec.min_direct_token_usd),
                    "typical_oes_aum_min_usd": int(spec.typical_oes_aum_min_usd),
                    "meets_direct_min_5pct_buf": bool(meets_direct_5pct),
                    "meets_direct_min_0pct_buf": bool(meets_direct_0pct),
                    "meets_typical_oes_min": bool(meets_oes_aum),
                    "ticket_threshold_status": ticket_status,
                    "haircut_pct": spec.haircut_pct,
                    "sub_fee_bp": spec.sub_fee_bp,
                    "fast_redeem_fee_bp": spec.fast_redeem_fee_bp,
                    "std_redeem_fee_bp": spec.std_redeem_fee_bp,
                    "fee_quota_note": spec.fee_quota_note,
                    "historical_rate_status": spec.historical_rate_status,
                    "contractual_note": spec.contractual_note,
                }
            )
    return pd.DataFrame(rows)


def build_breakeven_table(r_oes_ref: float = 0.036) -> pd.DataFrame:
    rows = []
    for dr_bp in BREAKEVEN_DELTA_R_BP:
        dr = dr_bp / 1e4
        for lgd_n in BREAKEVEN_LGD_NATIVE:
            for lgd_o in BREAKEVEN_LGD_OES:
                if lgd_o >= lgd_n:
                    continue
                res = breakeven_default_probability(dr, lgd_n, lgd_o, r_oes=r_oes_ref)
                rows.append(
                    {
                        "delta_r_bp": float(dr_bp),
                        "lgd_native_pct": round(lgd_n * 100.0, 1),
                        "lgd_oes_pct": round(lgd_o * 100.0, 1),
                        "delta_lgd_pp": round((lgd_n - lgd_o) * 100.0, 1),
                        "status": str(res["status"]),
                        "p_star_lin_pct": round(float(res["p_star_lin"]) * 100.0, 3),
                        "p_star_exact_pct": round(float(res["p_star_exact"]) * 100.0, 3),
                        "lambda_star_lin_pct": round(float(res["lambda_star_lin"]) * 100.0, 3)
                        if np.isfinite(float(res["lambda_star_lin"]))
                        else np.inf,
                        "lambda_star_exact_pct": round(float(res["lambda_star_exact"]) * 100.0, 3)
                        if np.isfinite(float(res["lambda_star_exact"]))
                        else np.inf,
                    }
                )
    return pd.DataFrame(rows)


def build_fixed_fee_breakeven_table() -> pd.DataFrame:
    rows = []
    for fee_usd in FIXED_ANNUAL_FEE_USD_GRID:
        for drag_bp in MAX_FEE_DRAG_BP_GRID:
            min_aum = min_aum_for_fixed_fee(fee_usd, drag_bp)
            rows.append(
                {
                    "fixed_annual_fee_usd": int(fee_usd),
                    "max_fee_drag_bp": float(drag_bp),
                    "min_aum_for_drag_cap_usd": round(min_aum, 2),
                    "drag_at_100k_bp": round(fee_usd / 100_000.0 * 1e4, 1),
                    "drag_at_1m_bp": round(fee_usd / 1_000_000.0 * 1e4, 1),
                    "drag_at_2m_bp": round(fee_usd / 2_000_000.0 * 1e4, 1),
                    "drag_at_10m_bp": round(fee_usd / 10_000_000.0 * 1e4, 1),
                }
            )
    return pd.DataFrame(rows)


def build_aave_horizon_cap_audit_table() -> pd.DataFrame:
    spec = AAVE_HORIZON_CAP_SPEC
    cap = spec.initial_usyc_supply_cap_usd
    aum_grid = (100_000.0, 500_000.0, 1_000_000.0, 2_000_000.0, cap / 3.0, 5_000_000.0, 10_000_000.0)
    rows = []
    for aum in aum_grid:
        for lev in AAVE_HORIZON_LEVERAGES:
            req_supply = aum * lev
            implied_ltv = (lev - 1.0) / lev
            pct_cap = req_supply / cap * 100.0
            rows.append(
                {
                    "protocol": spec.protocol,
                    "launch_cap_date": spec.launch_cap_date,
                    "launch_usyc_supply_cap_usd_equiv": int(cap),
                    "ltv_update_date": spec.ltv_update_date,
                    "initial_nav_usd": round(aum, 2),
                    "loop_leverage_x": float(lev),
                    "required_usyc_supply_usd": round(req_supply, 2),
                    "implied_ltv_pct": round(implied_ltv * 100.0, 2),
                    "within_2025_12_12_ltv_88pct": bool(implied_ltv <= spec.reference_ltv_low + 1e-12),
                    "pct_of_launch_supply_cap": round(pct_cap, 2),
                    "within_launch_cap_100pct": bool(req_supply <= cap * AAVE_HORIZON_CONCENTRATION_LIMITS[0] + 1e-6),
                    "within_launch_cap_50pct": bool(req_supply <= cap * AAVE_HORIZON_CONCENTRATION_LIMITS[1] + 1e-6),
                    "within_launch_cap_25pct": bool(req_supply <= cap * AAVE_HORIZON_CONCENTRATION_LIMITS[2] + 1e-6),
                    "max_nav_at_100pct_launch_cap_usd": round(cap / lev, 2),
                    "max_nav_at_50pct_launch_cap_usd": round(0.50 * cap / lev, 2),
                    "max_nav_at_25pct_launch_cap_usd": round(0.25 * cap / lev, 2),
                }
            )
    return pd.DataFrame(rows)


def _run_ledger_cell(
    panels: dict[str, pd.DataFrame],
    token_h: pd.Series,
    wire: pd.Series,
    *,
    buffer: float,
    haircut: float,
    custody_h: float,
    oes: bool,
    release_to_token: bool,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    book, orders = simulate_common_capital(
        panels,
        set(),
        token_h if oes else token_h * 0.0,
        wire,
        buffer=buffer,
        cap=CAP_PER_SYMBOL,
        margin_haircut=haircut if oes else 0.0,
        margin_yield_on=oes,
        custody_fee_hourly=custody_h if oes else 0.0,
        rebalance_deadband=REBALANCE_DEADBAND,
        emergency_deleverage_on=True,
        mmr_brackets=BINANCE_MMR_BRACKETS,
        aum_usd=AUM_USD_BASE,
        on_ledger_impact_aum=AUM_USD_BASE,
        impact_y=IMPACT_Y_BASE,
        release_collateral_to_token_when_wire_closed=release_to_token,
    )
    np.testing.assert_allclose(book[ACCT_COLS].sum(axis=1), book.nav, rtol=0, atol=1e-9)
    return book, orders


def run(directory: Path = DIRECTORY) -> dict[str, pd.DataFrame]:
    histories = load_asset_panels()
    ctx = prepare_crypto_context(histories=histories)
    tiered = prepare_tiered_krestenko_schedules(ctx, histories=histories)
    reports, _ = load_reports()

    sens_rows: list[dict] = []
    implied_be_rows: list[dict] = []

    for window_name, start_s, end_s, token_mode in M1_WINDOWS:
        s_ts, e_ts = pd.Timestamp(start_s), pd.Timestamp(end_s)
        clock = pd.date_range(s_ts, e_ts, freq="h")
        if token_mode == "usyc_oracle":
            token_h = hourly_returns(reports["USYC"], clock)
            # Continuous hourly equivalent of USYC oracle NAV for exact signed spread sensitivity
            token_cont_h = usyc_uniform_accrual_hourly(reports["USYC"], clock)
        else:
            token_h = ctx["token_h"].loc[s_ts:e_ts]
            token_cont_h = token_h
        wire_fw = ctx["wire"].loc[s_ts:e_ts]
        wire_24x7 = pd.Series(True, index=clock, dtype=bool)
        nyrs = len(clock) / HOURS_PER_YEAR
        passive = (1.0 + token_h).cumprod()
        passive_cagr = float((passive.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)

        panels = _build_realistic_panels(
            ctx, tiered, "kr_fedwire", True, s_ts, e_ts, signal_mode=SIGNAL, use_raw_funding_events=True
        )

        # Baseline 0% USDT/USDC (on-exchange, 0% buffer, 0% haircut, 24/7 internal transfers; fixed leverage schedule)
        bk_usdt, ords_usdt = _run_ledger_cell(
            panels, token_h, wire_24x7, buffer=0.0, haircut=0.0, custody_h=0.0, oes=False, release_to_token=False
        )
        usdt_cagr = float((bk_usdt.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
        sens_rows.append(
            {
                "window": window_name,
                "rail_group": "baseline_zero_yield",
                "scenario": "USDT_USDC_0pct_OnExchange",
                "is_scenario_assumption": False,
                "is_baseline_scenario": True,
                "custody_bp": 0.0,
                "native_spread_bp": np.nan,
                "haircut_pct": 0.0,
                "buffer_pct": 0.0,
                "passive_cagr_pct": round(passive_cagr, 3),
                "cagr_pct": round(usdt_cagr, 3),
                "vs_passive_pp": round(usdt_cagr - passive_cagr, 3),
                "vs_oes_25bp_pp": np.nan,
                "mdd_pct": round(float((bk_usdt.nav / bk_usdt.nav.cummax().clip(lower=1.0) - 1.0).min() * 100.0), 3),
                "liqs": int((ords_usdt["kind"] == "liquidation").sum()) if len(ords_usdt) else 0,
            }
        )

        # Panel A: Segregated OES Custody-Fee Sensitivity (0, 10, 25, 50bp; h=2%, buffer=5%, official Fedwire)
        # Note: All external custody fee rates (including 25bp baseline) are scenario parameters.
        oes_cagr_by_bp: dict[float, float] = {}
        for c_bp in CUSTODY_FEE_GRID_BP:
            bk_o, ords_o = _run_ledger_cell(
                panels,
                token_h,
                wire_fw,
                buffer=BASELINE_BUFFER,
                haircut=HAIRCUT_BASE,
                custody_h=custodian_hourly(c_bp),
                oes=True,
                release_to_token=True,
            )
            cagr_o = float((bk_o.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
            oes_cagr_by_bp[c_bp] = cagr_o
            sens_rows.append(
                {
                    "window": window_name,
                    "rail_group": "segregated_oes",
                    "scenario": f"USYC_OES_Custody_{int(c_bp)}bp",
                    "is_scenario_assumption": True,
                    "is_baseline_scenario": c_bp == 25.0,
                    "custody_bp": float(c_bp),
                    "native_spread_bp": np.nan,
                    "haircut_pct": HAIRCUT_BASE * 100.0,
                    "buffer_pct": BASELINE_BUFFER * 100.0,
                    "passive_cagr_pct": round(passive_cagr, 3),
                    "cagr_pct": round(cagr_o, 3),
                    "vs_passive_pp": round(cagr_o - passive_cagr, 3),
                    "vs_oes_25bp_pp": np.nan,
                    "mdd_pct": round(float((bk_o.nav / bk_o.nav.cummax().clip(lower=1.0) - 1.0).min() * 100.0), 3),
                    "liqs": int((ords_o["kind"] == "liquidation").sum()) if len(ords_o) else 0,
                }
            )

        # Panel B: Exchange-Native Collateral Scenario Sensitivity (h=0.1%, buffer=0%, 24/7 internal margin)
        # Signed annual spread applied to continuous annualized base rate BEFORE 0-flooring.
        for sp_bp in NATIVE_SPREAD_GRID_BP:
            native_h = apply_signed_annual_spread(token_cont_h, sp_bp)
            bk_n, ords_n = _run_ledger_cell(
                panels,
                native_h,
                wire_24x7,
                buffer=0.0,
                haircut=0.001,
                custody_h=0.0,
                oes=True,
                release_to_token=False,
            )
            cagr_n = float((bk_n.nav.iloc[-1] ** (1.0 / nyrs) - 1.0) * 100.0)
            sens_rows.append(
                {
                    "window": window_name,
                    "rail_group": "exchange_native_scenario",
                    "scenario": f"ExchangeNative_Spread_{int(sp_bp):+d}bp",
                    "is_scenario_assumption": True,
                    "is_baseline_scenario": False,
                    "custody_bp": 0.0,
                    "native_spread_bp": float(sp_bp),
                    "haircut_pct": 0.1,
                    "buffer_pct": 0.0,
                    "passive_cagr_pct": round(passive_cagr, 3),
                    "cagr_pct": round(cagr_n, 3),
                    "vs_passive_pp": round(cagr_n - passive_cagr, 3),
                    "vs_oes_25bp_pp": round(cagr_n - oes_cagr_by_bp[25.0], 3),
                    "mdd_pct": round(float((bk_n.nav / bk_n.nav.cummax().clip(lower=1.0) - 1.0).min() * 100.0), 3),
                    "liqs": int((ords_n["kind"] == "liquidation").sum()) if len(ords_n) else 0,
                }
            )
            if window_name == "USYC_Published" and sp_bp in (-50.0, 0.0, 50.0, 100.0):
                for oes_bp in (0.0, 25.0):
                    eff_delta_r = (cagr_n - oes_cagr_by_bp[oes_bp]) / 100.0
                    for lgd_n, lgd_o in ((0.80, 0.00), (0.80, 0.10), (0.60, 0.10), (0.50, 0.10)):
                        be = breakeven_default_probability(
                            eff_delta_r, lgd_n, lgd_o, r_oes=oes_cagr_by_bp[oes_bp] / 100.0
                        )
                        implied_be_rows.append(
                            {
                                "window": window_name,
                                "native_spread_bp": float(sp_bp),
                                "oes_custody_bp": float(oes_bp),
                                "ledger_cagr_advantage_bp": round(eff_delta_r * 1e4, 1),
                                "lgd_native_pct": round(lgd_n * 100.0, 1),
                                "lgd_oes_pct": round(lgd_o * 100.0, 1),
                                "delta_lgd_pp": round((lgd_n - lgd_o) * 100.0, 1),
                                "status": str(be["status"]),
                                "p_star_lin_pct": round(float(be["p_star_lin"]) * 100.0, 3),
                                "p_star_exact_pct": round(float(be["p_star_exact"]) * 100.0, 3),
                                "lambda_star_exact_pct": round(float(be["lambda_star_exact"]) * 100.0, 3)
                                if np.isfinite(float(be["lambda_star_exact"]))
                                else np.inf,
                            }
                        )

        for row in sens_rows:
            if row["window"] == window_name and pd.isna(row["vs_oes_25bp_pp"]):
                row["vs_oes_25bp_pp"] = round(row["cagr_pct"] - oes_cagr_by_bp[25.0], 3)

    tables = {
        "account_size_eligibility": build_account_size_eligibility_table(),
        "custody_and_native_spread_sensitivity": pd.DataFrame(sens_rows),
        "breakeven_default_probability": build_breakeven_table(),
        "ledger_implied_breakeven": pd.DataFrame(implied_be_rows),
        "fixed_fee_scale_breakeven": build_fixed_fee_breakeven_table(),
        "aave_horizon_cap_audit": build_aave_horizon_cap_audit_table(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_csv(directory / f"{name}.csv", index=False)
    return tables


if __name__ == "__main__":
    out = run()
    for name, df in out.items():
        print(f"\n=== {name} ===")
        print(df.to_string(index=False))
