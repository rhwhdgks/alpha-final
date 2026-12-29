"""Frozen pre-registration protocol for On-Chain Institutional RWA Credit & Borrow Spreads.

FROZEN BEFORE INSPECTING ANY HISTORICAL BORROW-TARGET SPREADS OR LOOPING P&L.
Only DeFiLlama pool IDs, TVL levels, and endpoint date coverage were checked
prior to freezing this specification.

Economic Rationale
------------------
Institutional tokenized Treasuries (`BUIDL` / `USYC`) are accepted on-chain
(via permissioned wrappers / isolated vaults on Morpho Blue, Euler EVK, Aave,
and Spark) as collateral to borrow `USDC` 24/7 without selling Treasury
exposure. This tests whether borrowing variable-rate `USDC` against `$10M`
of `BUIDL`/`USYC` generates positive risk-adjusted excess return over `100%`
passive Treasury holding across two cleanly separated risk tiers:

1. **Arm 1 — Pure Treasury Looping (`USYC/BUIDL -> Borrow USDC -> Mint USYC/BUIDL`)**:
   - Zero non-Treasury credit exposure (only smart-contract + borrow-rate
     inversion risk).
   - Compare borrowing from Ethereum `Aave v3 USDC` (`$3.0B` supply) and
     `Compound v3 USDC` (`$319M` supply).
   - Strictly causal entry/exit at daily UTC close:
     - Enter at `LTV = 66.7%` (`3.0x` total Treasury exposure = `$20M` borrowed
       USDC against `$10M` equity, well below typical 80–90% RWA LLTV) ONLY
       when trailing 7-day average `(r_treasury - r_borrow) > 0.50%/yr` (50 bp
       net carry buffer to amortize Circle `4bp` mint + `3bp` redeem fees =
       `7bp` round-trip on `$20M` notional).
     - Exit cleanly when trailing 7-day average `(r_treasury - r_borrow) < 0`.
     - Charge exact `7bp` (`4bp` mint + `3bp` redeem) on entry/exit notional
       (`14bp` stress) plus `$50` Ethereum gas per rebalance.

2. **Arm 2 — Institutional RWA-Backed Stable-Yield Carry (`USYC/BUIDL -> Borrow USDC -> sUSDS / sUSDe`)**:
   - Explicitly introduces **non-Treasury protocol/credit/synthetic risk**
     (`sUSDS` = Sky/MakerDAO Savings Rate; `sUSDe` = Ethena synthetic delta-
     neutral dollar). NEVER equated to risk-free U.S. Treasuries.
   - Conservative `LTV = 50%` (`$5M` borrowed USDC against `$10M` Treasury
     collateral — `100%` of the `$10M` stays in `USYC`/`BUIDL`!).
   - Strictly causal rule (evaluated daily using strictly prior-day rates):
     - Enter when trailing 7-day average `(r_target - r_borrow) > 1.00%/yr`.
     - Exit when trailing 7-day average `(r_target - r_borrow) < 0.00%/yr`.
     - Charge `5bp` base / `15bp` stress round-trip swap/slippage on `$5M`
       deployed notional on every enter/exit transition.
     - Also evaluate an Always-On `50% LTV` benchmark for transparency.

Sample, Attribution & Advance Hurdles
-------------------------------------
- **Sample**:
  - `Main` (`2024-04-01` .. `2026-10-31`, `944` days; `sUSDS` starts
    `2025-02-22` upon pool availability; `sUSDe` covers full `Main`).
  - `USYC Post-Launch` (`2025-07-25` .. `2026-10-31`, `464` days, using actual
    published Circle `USYC` on-chain yield as collateral base).
- **Advance Hurdles (Stress Costs)**:
  1. Positive excess CAGR over `100%` passive Treasury with `Newey-West HAC`
     (`lag=14d`, `p < 0.05`) and `Circular Block Bootstrap` (`30d`, `10,000`
     draws) 95% CI strictly above 0.
  2. Remains positive after removing the single best 30-day block.
  3. Explicitly reports days in negative carry (rate inversion), max drawdown,
     turnover, and protocol credit-risk classification.
"""
from __future__ import annotations

import pandas as pd

NAV_USD = 10_000_000.0
MAIN_START = pd.Timestamp("2024-04-01", tz="UTC")
MAIN_END = pd.Timestamp("2026-10-31", tz="UTC")
USYC_START = pd.Timestamp("2025-07-25", tz="UTC")

# DeFiLlama verified Ethereum pool IDs
BORROW_POOLS = {
    "AaveV3_USDC": "aa70268e-4b52-42bf-a116-608b370f9501",
    "CompV3_USDC": "7da72d09-56ca-4ec5-a45f-59114353e487",
}
TARGET_POOLS = {
    "sUSDS": "d8c4eff5-c8a9-46fc-a888-057c4c668e72",
    "sUSDe": "66985a81-9c51-46ca-9977-42b4fe7bc6df",
}

LOOKBACK_DAYS = 7
LOOP_LTV = 2.0 / 3.0            # 3x total Treasury (borrow $20M on $10M equity -> leverage multiplier 2.0x borrowed)
LOOP_BORROW_MULT = 2.0          # borrowed / equity = LTV / (1 - LTV) = 2.0
LOOP_ENTRY_HURDLE_APR = 0.0050  # +50 bp/yr
LOOP_BASE_RT_COST = 0.0007      # Circle 4bp mint + 3bp redeem
LOOP_STRESS_RT_COST = 0.0014

CREDIT_LTV = 0.50               # Borrow $5M USDC against $10M USYC/BUIDL
CREDIT_ENTRY_HURDLE_APR = 0.0100  # +100 bp/yr
CREDIT_BASE_RT_COST = 0.0005    # 5 bp RT swap/slippage
CREDIT_STRESS_RT_COST = 0.0015  # 15 bp RT swap/slippage
GAS_USD_PER_SWITCH = 50.0
