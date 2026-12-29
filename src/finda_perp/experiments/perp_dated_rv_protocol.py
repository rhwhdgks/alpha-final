"""Frozen pre-registration protocol for Track B1: Perpetual-Dated Futures RV & Calendar Spread.

FROZEN BEFORE INSPECTING ANY QUARTERLY FUTURES PRICES, BASIS, OR RETURNS.
Only contract availability, Binance OES/Portfolio Margin eligibility, and
historical quarterly trading volume (without OHLC prices) were checked prior
to freezing this specification.

Economic Rationale
------------------
In cash-and-carry (Long Spot + Short Perp), 50-75% of NAV is consumed by the
spot purchase and forfeits tokenized Treasury yield (`USYC`/`BUIDL`). Replacing
the spot leg with a linear USD-M quarterly delivery future (`BTCUSDT_YYMMDD` or
`ETHUSDT_YYMMDD`) eliminates the spot cash outlay: both legs are USD-M
derivatives backed by yield-bearing OES collateral under Portfolio Margin.

Two distinct strategies share the same frozen quarterly delivery dataset:

1. **B1a — Perpetual-Dated Futures Relative Value (Primary)**:
   - Universe: `BTCUSDT` (primary institutional capacity), `ETHUSDT` (secondary).
   - Sample: 22 completed quarterly maturities from `2021-06-25` through
     `2026-09-25` (Stress: `210625..240329`, 12 quarters; Main: `240628..260925`,
     10 quarters). `210326` predates the local funding/DTB3 start (`2021-04-01`)
     and `261225` matures after `2026-10-31`.
   - Entry window: 30 to 90 calendar days before `08:00 UTC` delivery. Evaluate
     daily at `15:00 UTC` using strictly causal data prior to `15:00 UTC`. At
     most one active position per asset per contract (first eligible trigger).
   - Causal funding expectation: expanding-window 365-day monthly-refit OLS
     `AR(1)` on non-overlapping 8h raw perpetual funding rates (strictly prior
     to decision timestamp). Sum expected 8h funding over the exact `H`
     settlements between fill completion and scheduled exit (`T - 24h`).
   - Basis at decision: `B_t = (F_t - P_t) / P_t` from prior-hour close (`14:00`
     bar close).
   - Entry rules (derivative-only, zero spot borrow):
     - `long_dated_short_perp`: `E_t[sum f] - B_t > edge_hurdle`
     - `short_dated_long_perp`: `B_t - E_t[sum f] > edge_hurdle`
     where `edge_hurdle = roundtrip_fee + roundtrip_impact + 0.0005` (5 bp safety
     margin; no optimization on returns).
   - Execution: 24-hour equal-slice TWAP entry (`15:00 UTC` for 24 consecutive
     1h bars) and 24-hour equal-slice TWAP exit (`T - 48h` through `T - 24h`,
     avoiding final delivery-hour settlement auction mechanics). Quarterly
     delivery bars use exact `quote_volume / volume` VWAP from Binance Vision
     1h archives; cached perpetual bars (which store `quote_volume` without base
     `volume`) use `OHLC4 = (O+H+L+C)/4` proxy. Missing bar in execution window
     invalidates that trade (never impute fills).
   - Costs:
     - Base fee: `1.8 bp` per leg per side (`7.2 bp` round-trip across 2 legs).
     - Stress fee: `5.0 bp` per leg per side (`20.0 bp` round-trip across 2 legs).
     - Market impact: `0.5 * 0.7 * vol_1h * sqrt(slice_usd / max(qvol_1h, 1))`
       applied per hourly slice on each leg using that hour's observed quote
       volume and prior-24h realized hourly volatility.
   - Collateral & OES accounting:
     - `NAV = $10,000,000`, `cash_buffer = 5%`, `external_custody = 25 bp/yr`,
       `haircut = 2%`.
     - Zero spot outlay: remaining `95%` NAV earns Treasury yield (`DTB3 - 20bp`
       across full 2021-2026; published `USYC` reports on `2025-07-25..2026-10-31`)
       net of `25 bp` custody.
     - Margin lock scenarios:
       - `isolated_2x`: `notional / (2 * (1 - h))` per leg (`1.0204 * notional`
         total posted principal; zero cross-leg margin offset).
       - `portfolio_4x`: `0.5 * notional / (2 * (1 - h))` (`0.5102 * notional`
         posted principal under Portfolio Margin hedging offset).
     - Compare 4 arms: `Passive`, `Waiting (95% token + 5% cash + 25bp)`,
       `Strategy + USDT margin`, `Strategy + OES`.
   - Capacity ladder: `$500K, $1M, $2M, $5M` notional per trade.
   - Advance hurdles (Main `240628..260925`, `$1M` ticket):
     1. Positive incremental USD over `Waiting` under BOTH base and stress fees.
     2. Remains positive after deleting the single largest winning quarter.
     3. Median 24h TWAP participation on thinner delivery leg `< 20%`.

2. **B1b — Calendar Rollover Spread (Current vs Next Quarter, Auxiliary)**:
   - Fixed window: enter `T - 7d` (`15:00 UTC`, 6h TWAP), exit `T - 1d`
     (`15:00 UTC`, 6h TWAP) on overlapping `Current Quarter (T1)` vs
     `Next Quarter (T2)` contracts (`BTCUSDT`, `ETHUSDT`).
   - Causal signal: annualized forward implied yield
     `y_fwd = ln(F2 / F1) / (T2 - T1)` minus trailing 30d rolling median of
     `y_fwd` (strictly `< t`). Enter `long_near_short_far` if deviation exceeds
     round-trip cost hurdle (or opposite if below `-hurdle`).
   - Explicit statistical caveat: at most 4 quarterly expiries/year; BTC and ETH
     share identical expiry dates. Reported strictly as exploratory unless
     independent sample size supports inference.
"""
from __future__ import annotations

import pandas as pd

ASSETS = ("BTCUSDT", "ETHUSDT")
NAV_USD = 10_000_000.0
CASH_BUFFER = 0.05
CUSTODY_BP = 25.0
HAIRCUT = 0.02

# 22 completed quarterly USD-M delivery maturities covered by local 2021-04..2026-10 data.
STRESS_MATURITIES = (
    "210625", "210924", "211231",
    "220325", "220624", "220930", "221230",
    "230331", "230630", "230929", "231229",
    "240329",
)
MAIN_MATURITIES = (
    "240628", "240927", "241227",
    "250328", "250627", "250926", "251226",
    "260327", "260626", "260925",
)
ALL_MATURITIES = STRESS_MATURITIES + MAIN_MATURITIES

# B1a Perpetual-Dated RV fixed parameters
MIN_DTE_DAYS = 30
MAX_DTE_DAYS = 90
EXIT_BEFORE_DELIVERY_HOURS = 24
RV_TWAP_HOURS = 24
AR1_MIN_DAYS = 365
SAFETY_BUFFER_BPS = 5.0

# B1b Calendar Rollover fixed parameters
CAL_ENTER_DTE_DAYS = 7
CAL_EXIT_DTE_DAYS = 1
CAL_TWAP_HOURS = 6
CAL_LOOKBACK_DAYS = 30

# Fees (per leg, per side) & capacity ladder
BASE_FEE_SIDE = 1.8 / 10_000   # 7.2 bp round-trip across 2 legs
STRESS_FEE_SIDE = 5.0 / 10_000  # 20.0 bp round-trip across 2 legs
IMPACT_Y = 0.7
TICKET_LADDER_USD = (500_000.0, 1_000_000.0, 2_000_000.0, 5_000_000.0)
PRIMARY_TICKET_USD = 1_000_000.0
MAX_MEDIAN_PARTICIPATION = 0.20


def expiry_utc(code: str) -> pd.Timestamp:
    """Binance quarterly delivery settles at 08:00 UTC on YYMMDD."""
    return pd.Timestamp(f"20{code[:2]}-{code[2:4]}-{code[4:6]} 08:00:00", tz="UTC")
