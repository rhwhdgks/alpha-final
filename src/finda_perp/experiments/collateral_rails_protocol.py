"""Frozen pre-registered protocol for M1 Collateral Rails Comparison & M4 Aave Horizon Cap Audit.

Defines:
1. Account-size collateral rail ticket-threshold & operational comparison ($100K, $1M, $2M, $10M)
   for zero-yield stablecoins, exchange-native yield margin (BFUSD/RWUSD/LDUSDT), and
   segregated off-exchange tokenized Treasuries (USYC OES, BUIDL OES).
2. Custody-fee & exchange-native signed net-spread sensitivity grids on the OU common-capital ledger.
3. Exact break-even annual exchange default probability p* and continuous hazard lambda*,
   explicitly allowing non-zero residual OES loss-given-default L_O >= 0.
4. Official Aave Horizon USYC launch supply-cap ($11.3M USD-equivalent, 2025-09-12 governance report)
   looping capacity audit, explicitly separated from later LTV updates (2025-12-12: 88%–90% LTV).

Note on Binance BFUSD / RWUSD / LDUSDT historical APR:
  Public unauthenticated endpoints do not expose historical `rateHistory` (authenticated
  USER_DATA required). Single-day APR snapshots are NEVER extrapolated backward as realized
  returns; instead, exchange-native rails are evaluated via official eligibility/fee specs,
  transparent continuous-rate signed spread sensitivity, and break-even default probability.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


ACCOUNT_SIZES_USD: tuple[float, ...] = (100_000.0, 1_000_000.0, 2_000_000.0, 10_000_000.0)
CUSTODY_FEE_GRID_BP: tuple[float, ...] = (0.0, 10.0, 25.0, 50.0)
NATIVE_SPREAD_GRID_BP: tuple[float, ...] = (-100.0, -50.0, 0.0, 50.0, 100.0, 150.0)

# Break-even default probability parameter grid
BREAKEVEN_DELTA_R_BP: tuple[float, ...] = (25.0, 50.0, 75.0, 100.0, 150.0, 200.0)
BREAKEVEN_LGD_NATIVE: tuple[float, ...] = (0.40, 0.60, 0.80, 1.00)
BREAKEVEN_LGD_OES: tuple[float, ...] = (0.00, 0.05, 0.10, 0.20)

# Fixed annual OES / custody onboarding fee drag-cap grid (USD / year)
FIXED_ANNUAL_FEE_USD_GRID: tuple[float, ...] = (0.0, 12_000.0, 25_000.0, 50_000.0)
MAX_FEE_DRAG_BP_GRID: tuple[float, ...] = (25.0, 50.0, 100.0)


@dataclass(frozen=True)
class CollateralRailSpec:
    rail_id: str
    label: str
    custody_model: str
    min_direct_token_usd: float
    typical_oes_aum_min_usd: float
    haircut_pct: float
    sub_fee_bp: float
    fast_redeem_fee_bp: float
    std_redeem_fee_bp: float
    fee_quota_note: str
    yield_source: str
    historical_rate_status: str
    contractual_note: str


COLLATERAL_RAILS: tuple[CollateralRailSpec, ...] = (
    CollateralRailSpec(
        rail_id="USDC_USDT_0pct",
        label="USDC / USDT (0% Margin)",
        custody_model="Exchange balance sheet (on-exchange)",
        min_direct_token_usd=0.0,
        typical_oes_aum_min_usd=0.0,
        haircut_pct=0.0,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=0.0,
        std_redeem_fee_bp=0.0,
        fee_quota_note="No conversion fee.",
        yield_source="0% (baseline)",
        historical_rate_status="exact_zero",
        contractual_note="Open to all verified exchange accounts; full exchange credit exposure.",
    ),
    CollateralRailSpec(
        rail_id="Binance_BFUSD",
        label="Binance BFUSD (Exchange-Native Margin)",
        custody_model="Exchange balance sheet (Multi-Asset / PM)",
        min_direct_token_usd=0.0,
        typical_oes_aum_min_usd=0.0,
        haircut_pct=0.1,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=10.0,
        std_redeem_fee_bp=2.5,
        fee_quota_note="Fast redeem 10bp (with VIP/daily quotas); standard redeem 2.5bp; VIP holding caps apply.",
        yield_source="Exchange delta-neutral funding/staking reserve (variable)",
        historical_rate_status="auth_gated_user_data_only",
        contractual_note="Requires Multi-Assets or Portfolio Margin; exchange credit risk; no public unauth history.",
    ),
    CollateralRailSpec(
        rail_id="Binance_RWUSD",
        label="Binance RWUSD (Exchange-Native RWA-Benchmarked)",
        custody_model="Exchange balance sheet (Spot-credited rewards)",
        min_direct_token_usd=0.0,
        typical_oes_aum_min_usd=0.0,
        haircut_pct=0.1,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=10.0,
        std_redeem_fee_bp=5.0,
        fee_quota_note="Fast redeem 10bp (quota-limited); standard T+3 5bp (e.g. $1.5M/day quota).",
        yield_source="RWA / T-bill benchmarked discretionary APR",
        historical_rate_status="auth_gated_user_data_only",
        contractual_note="Rewards credit to Spot; exchange credit risk; no public unauth history.",
    ),
    CollateralRailSpec(
        rail_id="Binance_LDUSDT",
        label="Binance LDUSDT (Simple Earn USDT Margin)",
        custody_model="Exchange balance sheet (Simple Earn -> Futures)",
        min_direct_token_usd=0.0,
        typical_oes_aum_min_usd=0.0,
        haircut_pct=0.1,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=0.0,
        std_redeem_fee_bp=0.0,
        fee_quota_note="0bp swap between Simple Earn USDT and LDUSDT margin.",
        yield_source="Binance Simple Earn flexible USDT APR (variable)",
        historical_rate_status="auth_gated_user_data_only",
        contractual_note="99.9% CVR; exchange credit risk; variable APR compresses in low-demand regimes.",
    ),
    CollateralRailSpec(
        rail_id="USYC_OES",
        label="Circle USYC via OES (Ceffu / Copper / Triparty)",
        custody_model="Segregated off-exchange custody (OES)",
        min_direct_token_usd=100_000.0,
        typical_oes_aum_min_usd=1_000_000.0,
        haircut_pct=2.0,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=0.0,
        std_redeem_fee_bp=0.0,
        fee_quota_note="0bp mint/redeem on first $1M/day aggregate; above $1M/day fees & off-hours forward pricing apply.",
        yield_source="Short-duration US Treasury reverse-repo (published on-chain NAV)",
        historical_rate_status="observed_464d_eth_oracle",
        contractual_note="Non-US Reg S institutional KYC required; $100K direct min ($95K < $100K at 5% cash); OES onboarding typically $1M+.",
    ),
    CollateralRailSpec(
        rail_id="BUIDL_OES",
        label="BlackRock BUIDL via OES (Securitize / Custody)",
        custody_model="Segregated off-exchange custody (OES)",
        min_direct_token_usd=5_000_000.0,
        typical_oes_aum_min_usd=5_000_000.0,
        haircut_pct=2.0,
        sub_fee_bp=0.0,
        fast_redeem_fee_bp=0.0,
        std_redeem_fee_bp=0.0,
        fee_quota_note="20bp fund fee (net in BNY distribution); external OES custody fee modeled separately.",
        yield_source="US Treasury bills / repo (published BNY Ethereum distribution)",
        historical_rate_status="observed_351d_bny_oracle",
        contractual_note="Qualified Purchaser $5M initial minimum (Securitize/BlackRock); ineligible below $5M.",
    ),
)


# Official Aave Horizon USYC governance snapshots (dates explicitly separated to avoid conflation)
@dataclass(frozen=True)
class AaveHorizonUSYCCapSpec:
    protocol: str = "Aave Horizon (Institutional RWA Market)"
    launch_cap_date: str = "2025-09-12"
    initial_usyc_supply_cap_usd: float = 11_300_000.0  # USD-equivalent launch cap reported 2025-09-12 (Aave caps are token-denominated)
    ltv_update_date: str = "2025-12-12"
    reference_ltv_low: float = 0.88
    reference_ltv_high: float = 0.90
    reference_lt_low: float = 0.90
    reference_lt_high: float = 0.92
    source_note: str = (
        "Launch supply cap ($11.3M USD-equivalent) from 2025-09-12 Aave Horizon governance report; "
        "88%-90% LTV / 90%-92% LT from 2025-12-12 risk parameter update (Aave supply caps are token-denominated)."
    )


AAVE_HORIZON_CAP_SPEC = AaveHorizonUSYCCapSpec()
AAVE_HORIZON_LEVERAGES: tuple[float, ...] = (1.0, 2.0, 3.0)
AAVE_HORIZON_CONCENTRATION_LIMITS: tuple[float, ...] = (1.00, 0.50, 0.25)


def breakeven_default_probability(
    delta_r: float,
    lgd_native: float,
    lgd_oes: float = 0.0,
    r_oes: float = 0.04,
) -> dict[str, float | str]:
    """Compute annual break-even exchange default probability p* and continuous hazard lambda*.

    Let R_N = r_oes + delta_r (exchange-native net annual return) and R_O = r_oes (OES net annual return),
    with loss-given-default 0 <= L_O < L_N <= 1 (L_O captures non-zero residual OES freeze/PnL/legal loss).

    1. Linearized risk-neutral indifference:
         R_N - p * L_N = R_O - p * L_O   =>   p*_lin = delta_r / (L_N - L_O)
    2. Exact 1-year discrete wealth indifference:
         (1 - p)(1 + R_N) + p(1 - L_N) = (1 - p)(1 + R_O) + p(1 - L_O)
         => p*_exact = delta_r / (delta_r + L_N - L_O)
    3. Continuous-time default intensity:
         lambda* = -ln(1 - p*)  (= inf when p* >= 1)
    """
    if not all(np.isfinite(x) for x in (delta_r, lgd_native, lgd_oes, r_oes)):
        raise ValueError("All inputs must be finite")
    if not (0.0 <= lgd_oes < lgd_native <= 1.0):
        raise ValueError("Require 0 <= lgd_oes < lgd_native <= 1")
    if delta_r <= 0.0:
        return {
            "status": "oes_dominates",
            "p_star_lin": 0.0,
            "p_star_exact": 0.0,
            "lambda_star_lin": 0.0,
            "lambda_star_exact": 0.0,
        }
    d_lgd = lgd_native - lgd_oes
    p_lin_raw = delta_r / d_lgd
    p_lin = min(1.0, p_lin_raw)
    p_exact = delta_r / (delta_r + d_lgd)
    status = "boundary_lin_p_ge_1" if p_lin_raw >= 1.0 else "interior"
    lam_lin = float("inf") if p_lin >= 1.0 else float(-np.log(1.0 - p_lin))
    lam_exact = float("inf") if p_exact >= 1.0 else float(-np.log(1.0 - p_exact))
    return {
        "status": status,
        "p_star_lin": float(p_lin),
        "p_star_exact": float(p_exact),
        "lambda_star_lin": lam_lin,
        "lambda_star_exact": lam_exact,
    }


def min_aum_for_fixed_fee(fixed_annual_fee_usd: float, max_fee_drag_bp: float) -> float:
    """Return minimum account AUM (USD) so a fixed annual fee stays <= `max_fee_drag_bp`."""
    if not (np.isfinite(fixed_annual_fee_usd) and np.isfinite(max_fee_drag_bp)):
        raise ValueError("Inputs must be finite")
    if fixed_annual_fee_usd < 0.0 or max_fee_drag_bp <= 0.0:
        raise ValueError("Require fixed_annual_fee_usd >= 0 and max_fee_drag_bp > 0")
    return float(fixed_annual_fee_usd / (max_fee_drag_bp / 1e4))
