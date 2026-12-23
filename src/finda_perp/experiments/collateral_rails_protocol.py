"""Frozen pre-registered protocol for M1 Collateral Rails Comparison & M4 Aave Horizon Cap Audit.

Defines:
1. Account-size collateral rail eligibility matrix ($100K, $1M, $2M, $10M) comparing
   zero-yield stablecoins, exchange-native yield margin (BFUSD/RWUSD/LDUSDT), and
   segregated off-exchange tokenized Treasuries (USYC OES, BUIDL OES).
2. Custody-fee & exchange-native net-spread sensitivity grids on the OU common-capital ledger.
3. Exact break-even annual exchange default probability p* and continuous hazard lambda*,
   explicitly allowing non-zero residual OES loss-given-default L_O >= 0.
4. Official Aave Horizon initial USYC supply-cap ($11.3M) looping feasibility audit.

Note on Binance BFUSD / RWUSD / LDUSDT historical APR:
  Public unauthenticated endpoints do not expose historical `rateHistory` (authenticated
  USER_DATA required). Single-day APR snapshots are NEVER extrapolated backward as realized
  returns; instead, exchange-native rails are evaluated via official eligibility/fee specs,
  transparent net-yield spread sensitivity, and break-even counterparty default probability.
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

# Fixed annual OES / custody onboarding fee break-even grid (USD / year)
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
    yield_source: str
    historical_rate_status: str
    eligibility_note: str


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
        yield_source="0% (baseline)",
        historical_rate_status="exact_zero",
        eligibility_note="Open to all account sizes; full exchange credit exposure.",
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
        yield_source="Exchange delta-neutral funding/staking reserve (variable)",
        historical_rate_status="auth_gated_user_data_only",
        eligibility_note="Retail & institutional (tiered holding caps); exchange credit risk; no public unauth history.",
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
        yield_source="RWA / T-bill benchmarked discretionary APR",
        historical_rate_status="auth_gated_user_data_only",
        eligibility_note="Fast redeem 10bp (quota-limited), standard T+3 5bp; exchange credit risk; no public unauth history.",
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
        yield_source="Binance Simple Earn flexible USDT APR (variable)",
        historical_rate_status="auth_gated_user_data_only",
        eligibility_note="99.9% CVR, 0bp swap fee; exchange credit risk; variable APR drops in bear regimes.",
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
        yield_source="Short-duration US Treasury reverse-repo (published on-chain NAV)",
        historical_rate_status="observed_464d_eth_oracle",
        eligibility_note="Non-US Reg S eligible; $100K direct token min ($100K NAV with 5% cash = $95K < $100K); OES custody typically $1M+.",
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
        yield_source="US Treasury bills / repo (published BNY Ethereum distribution)",
        historical_rate_status="observed_351d_bny_oracle",
        eligibility_note="Qualified Purchaser $5M direct minimum; ineligible at $100K/$1M/$2M; viable at $10M+.",
    ),
)


# Official Aave Horizon (Sept 2025 launch / LlamaRisk assessment) USYC institutional cap parameters
@dataclass(frozen=True)
class AaveHorizonUSYCCapSpec:
    protocol: str = "Aave Horizon (Institutional RWA Market)"
    launch_window: str = "2025-08 / 2025-09"
    initial_usyc_supply_cap_usd: float = 11_300_000.0
    reference_ltv_low: float = 0.88
    reference_ltv_high: float = 0.90
    reference_lt_low: float = 0.90
    reference_lt_high: float = 0.92
    source_note: str = "Aave Horizon launch governance / LlamaRisk initial parameterization ($11.3M USYC supply cap)."


AAVE_HORIZON_CAP_SPEC = AaveHorizonUSYCCapSpec()
AAVE_HORIZON_LEVERAGES: tuple[float, ...] = (1.0, 2.0, 3.0)
AAVE_HORIZON_CONCENTRATION_LIMITS: tuple[float, ...] = (1.00, 0.50, 0.25)


def breakeven_default_probability(
    delta_r: float,
    lgd_native: float,
    lgd_oes: float = 0.0,
    r_oes: float = 0.04,
) -> dict[str, float]:
    """Compute annual break-even exchange default probability p* and continuous hazard lambda*.

    Let R_N = r_oes + delta_r (exchange-native net annual return) and R_O = r_oes (OES net annual return),
    with loss-given-default L_N > L_O >= 0 (L_O captures non-zero residual OES freeze/PnL/legal loss).

    1. Linearized risk-neutral indifference:
         R_N - p * L_N = R_O - p * L_O   =>   p*_lin = (R_N - R_O) / (L_N - L_O)
    2. Exact 1-year discrete wealth indifference:
         (1 - p)(1 + R_N) + p(1 - L_N) = (1 - p)(1 + R_O) + p(1 - L_O)
         => p*_exact = (R_N - R_O) / ((L_N + R_N) - (L_O + R_O))
    3. Continuous-time default intensity:
         lambda* = -ln(1 - p*)
    """
    if not (0.0 <= lgd_oes < lgd_native <= 1.0):
        raise ValueError("Require 0 <= lgd_oes < lgd_native <= 1")
    r_native = r_oes + delta_r
    if delta_r <= 0.0:
        return {
            "p_star_lin": 0.0,
            "p_star_exact": 0.0,
            "lambda_star_lin": 0.0,
            "lambda_star_exact": 0.0,
        }
    d_lgd = lgd_native - lgd_oes
    p_lin = min(1.0, delta_r / d_lgd)
    denom_exact = (lgd_native + r_native) - (lgd_oes + r_oes)
    p_exact = min(1.0, delta_r / denom_exact) if denom_exact > 0.0 else 1.0
    lam_lin = float(-np.log(max(1.0 - p_lin, 1e-15)))
    lam_exact = float(-np.log(max(1.0 - p_exact, 1e-15)))
    return {
        "p_star_lin": float(p_lin),
        "p_star_exact": float(p_exact),
        "lambda_star_lin": lam_lin,
        "lambda_star_exact": lam_exact,
    }


def min_aum_for_fixed_fee(fixed_annual_fee_usd: float, max_fee_drag_bp: float) -> float:
    """Return minimum account AUM (USD) so a fixed annual fee stays <= `max_fee_drag_bp`."""
    if fixed_annual_fee_usd < 0.0 or max_fee_drag_bp <= 0.0:
        raise ValueError("Require fixed_annual_fee_usd >= 0 and max_fee_drag_bp > 0")
    return float(fixed_annual_fee_usd / (max_fee_drag_bp / 1e4))
