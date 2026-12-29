"""Frozen pre-registration protocol for Deribit BTC/ETH Options VRP on Tokenized Treasury Collateral.

FROZEN BEFORE INSPECTING ANY OPTION RETURNS, VRP P&L, OR REALIZED VOLATILITY SPREADS.
Only Deribit native USYC/BUIDL cross-collateral eligibility, public `history.deribit.com`
trade density on one sample Friday (strike count only), and DVOL date coverage were
checked before freezing this specification.

Economic Rationale
------------------
Perpetual funding arbitrage collapsed in 2024-2026 because funding rates fell
below the passive Treasury hurdle (`3.99-4.31%`) and spot purchases consumed
50-75% of NAV. Options Volatility Risk Premium (VRP) is an orthogonal risk
premium (insurance demand paid by hedgers/speculators), and Deribit natively
accepts `USYC` and `BUIDL` (with Copper ClearLoop off-exchange custody) as
cross-collateral margin with **zero spot purchase** — allowing the full 95%
Treasury balance to earn T-bill yield while backing weekly defined-risk option
margin.

Frozen Specification
--------------------
- **Universe**: `BTC` (primary institutional depth), `ETH` (secondary), weekly
  Friday `08:00 UTC` expiries on Deribit.
- **Sample**:
  - Full `Main` window: consecutive weekly Friday cycles entering
    `2024-04-05` through `2026-10-23` (maturing `2024-04-12` .. `2026-10-30`,
    `134` weekly cycles).
  - Post-`USYC` launch sub-window: entries `2025-07-25` .. `2026-10-23`
    (`66` weekly cycles), evaluated with actual published Circle `USYC`
    returns as well as `DTB3 - 20bp`.
- **Execution & Strike Selection (Actual Executed Trades, Zero Mid-Price Illusion)**:
  - Each Friday `08:30–10:00 UTC` (strictly after the prior `08:00 UTC` expiry
    settles), query `history.deribit.com` for actual executed option trades in
    `[08:00, 10:00)` UTC targeting next Friday (`T + 7d`) expiry.
  - Using each strike's volume-weighted executed IV and mark price observed in
    that window (and index price `S_0` at `09:00 UTC`), compute Black-76 delta
    and select:
    - Short legs: OTM Call closest to `+0.25` delta, OTM Put closest to `-0.25`
      delta (must have `0.15 <= |delta| <= 0.35`).
    - Protective wings (for Arm B): OTM Call closest to `+0.10` delta
      (`K_long_call > K_short_call`) and OTM Put closest to `-0.10` delta
      (`K_long_put < K_short_put`, `0.03 <= |delta| <= 0.17`).
  - Missing actual trades on required strikes skips that cycle cleanly (never
    fabricate option prices with a flat-vol guess).
- **Two Frozen Short-Volatility Arms** (sized conservatively at `10%` of initial
  `$10M` NAV = `$1M` underlying notional per side, i.e., `0.10x` Call + `0.10x`
  Put = `$2M` combined short notional):
  - **Arm A — Weekly 25-Delta Short Strangle + Daily Delta Hedge**:
    - Sell 25Δ Call + 25Δ Put (`qty = $1,000,000 / S_0` coins per leg).
    - Re-hedge net Black-76 portfolio delta once daily at `08:00 UTC`
      (`T+1d .. T+6d`) using the actual local `BTCUSDT`/`ETHUSDT` perp hourly
      open price and causal trailing-day DVOL (`2bp` base / `5bp` stress per
      side on hedge notional + actual raw perp funding on the hedge leg).
    - Cash-settle options at next Friday `08:00 UTC` expiry price `S_T`
      (official spot/perp `08:00 UTC` open).
  - **Arm B — Weekly Defined-Risk 25Δ/10Δ Iron Condor (No Unlimited Tail)**:
    - Identical short 25Δ Call + 25Δ Put PLUS long 10Δ Call + 10Δ Put wings,
      held to expiry (with and without daily delta hedge; primary = unhedged
      defined-risk condor, secondary = daily delta-hedged condor).
    - Strictly caps worst-case weekly loss per leg to `(K_wing - K_short) * qty`.
  - **Causal VRP Regime Filter Variant** (tested alongside Always-On):
    - Trade only when prior-day causal `DVOL_{t-1} > RV_{30d, t-1} + 5.0` vol pts
      (trailing 30-day close-to-close annualized realized vol strictly `< t`).
- **Realistic Option Fees & Slippage**:
  - Deribit actual option taker fee: `min(0.0003 * S_0, 0.125 * opt_usd)` per
    contract on entry (cash-settled expiry delivery fee `min(0.00015 * S_T,
    0.125 * payoff)` on ITM legs).
  - Half-spread execution penalty on top of mark price:
    - **Base**: `1.5` vol pts per leg (subtracted from short leg IV, added to
      long wing IV — equivalent to crossing a 3-vol-pt bid-ask spread!).
    - **Stress**: `3.0` vol pts per leg (crossing a 6-vol-pt bid-ask spread!).
- **Collateral & 4-Arm Attribution (`NAV = $10M`)**:
  - `Passive 100% Token`, `Waiting (95% token + 5% cash + 25bp custody)`,
    `Strategy + Zero-Yield USDC Margin`, `Strategy + Tokenized Treasury OES`
    (`5%` cash buffer, `25bp` Copper/Deribit custody, `5%` haircut).
  - Explicitly report `V_OES = R_OES - R_USDC`, `V_Investment = R_OES - R_Passive`,
    `Sharpe`, `MDD`, `ES_97.5%`, worst week, and `Newey-West HAC (4-week lag)`
    + `Circular Block Bootstrap (4-week block, 10,000 draws)`.
- **Advance Hurdles (Main & USYC sub-window, Stress Costs)**:
  1. Positive excess CAGR over `Passive` with `HAC p < 0.05` and `CBB 4w CI > 0`.
  2. Remains positive over `Passive` after removing the single best 4-week block.
  3. Full disclosure of gamma/jump risk (NEVER framed as risk-free arbitrage).
"""
from __future__ import annotations

import pandas as pd

ASSETS = ("BTC", "ETH")
NAV_USD = 10_000_000.0
LEG_NOTIONAL_USD = 1_000_000.0  # 10% NAV per leg (Call + Put = 20% combined short notional)
CASH_BUFFER = 0.05
CUSTODY_ANNUAL = 0.0025
HAIRCUT = 0.05  # Conservative Deribit cross-collateral haircut

MAIN_FIRST_ENTRY = pd.Timestamp("2024-04-05 08:00:00", tz="UTC")
MAIN_LAST_ENTRY = pd.Timestamp("2026-10-23 08:00:00", tz="UTC")
USYC_FIRST_ENTRY = pd.Timestamp("2025-07-25 08:00:00", tz="UTC")

TARGET_SHORT_DELTA = 0.25
SHORT_DELTA_MIN = 0.15
SHORT_DELTA_MAX = 0.35
TARGET_WING_DELTA = 0.10
WING_DELTA_MIN = 0.03
WING_DELTA_MAX = 0.17

VRP_FILTER_MIN_PTS = 5.0  # DVOL_{t-1} - RV30_{t-1} > 5 vol pts

OPT_TAKER_FEE_UNDERLYING = 0.0003
OPT_TAKER_FEE_CAP = 0.125
OPT_DELIVERY_FEE_UNDERLYING = 0.00015
BASE_HALF_SPREAD_VOL_PTS = 1.5
STRESS_HALF_SPREAD_VOL_PTS = 3.0
BASE_HEDGE_FEE_SIDE = 2.0 / 10_000
STRESS_HEDGE_FEE_SIDE = 5.0 / 10_000
