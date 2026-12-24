"""Frozen pre-registration protocol for Track B2: OI Contraction & Basis Dislocation.

FROZEN BEFORE INSPECTING ANY OI CONTRACTION EVENTS, BASIS RESIDUALS, OR RETURNS.
Only Binance Vision `daily/metrics` (5m OI) availability and live 24h volumes
were verified before freezing this specification.

Economic Rationale
------------------
Forced liquidation cascades temporarily dislocate perpetual prices relative to
spot and dated futures. A market-neutral event overlay stays 95% invested in
tokenized Treasuries (`USYC`/`BUIDL`) during normal hours and deploys margin
briefly (8h primary, 24h robustness) only when an extreme open-interest flush
coincides with an extreme basis dislocation.

To avoid unmodeled spot-borrowing assumptions, two zero-borrow arms are frozen:

1. **Arm 1 — Derivative-Only OES (`Perp vs Current-Quarter Delivery`)**:
   - No spot leg and no spot borrow required; both legs are USD-M derivatives.
   - At hour `t` close (evaluating strictly causal data `<= t`), compute:
     - 1h log OI change: `d_oi_t = ln(OI_t / OI_{t-1})` from Binance Vision
       5-minute `metrics` (`sum_open_interest` contracts at hour end).
     - Basis residual: `res_t = b_t - median(b_{t-24..t-1})`, where
       `b_t = (P_t - F_t) / F_t` (perp minus current-quarter delivery).
   - Causal trigger against trailing 180-day (`4,320` hours, strictly `< t`)
     empirical quantiles:
     - `d_oi_t < P_1%(trailing 180d)` AND `|res_t| > P_99%(trailing 180d)`.
   - Direction (fade the dislocation):
     - If `res_t < 0` (perp flushed below dated): `Long Perp + Short Dated`.
     - If `res_t > 0` (perp squeezed above dated): `Short Perp + Long Dated`.

2. **Arm 2 — High-Depth Spot-Perp Upper-Tail Squeeze (`Long Spot + Short Perp`)**:
   - Exploits the 1,000x deeper Spot/Perp liquidity (`$15B/day` BTC, `$7.8B/day`
     ETH) strictly on **positive** dislocations (`Long Spot + Short Perp`),
     requiring zero spot borrow.
   - Causal trigger against trailing 180-day empirical quantiles:
     - `d_oi_t < P_1%(trailing 180d)` (short-squeeze OI flush) AND
       `(b_spot_t - median_{24h}) > P_99%(trailing 180d)` where
       `b_spot_t = (P_t - S_t) / S_t`.

Execution, Costs, Controls & Advance Hurdles
--------------------------------------------
- Assets: `BTCUSDT`, `ETHUSDT`.
- Primary sample: `2024-04-01` through `2026-10-31` (using prior 180d from
  `2023-10-01` strictly for causal quantile warm-up).
- Strict execution lag: signal observed at hour `t` close -> fixed quantity
  sized from prior close `t` (`decision_ts < fill_ts`) -> enter at hour `t + 1`
  -> exit at hour `t + 1 + H` (exact `quote_volume / volume` VWAP on quarterly
  delivery futures; `OHLC4 = (O+H+L+C)/4` proxy on cached perp/spot panels where
  base volume is omitted). Never fill at the triggering bar's close.
- Non-overlapping cooldown: ignore new triggers for the same asset within
  `24` hours of an active event entry.
- Holding horizons: `H = 8h` (primary), `H = 24h` (robustness).
- Funding: apply exact raw Binance signed 8h funding settlements occurring
  strictly between entry bar close and exit bar open.
- Costs:
  - Base fee: `2.0 bp` per leg per side (`8.0 bp` round-trip across 2 legs).
  - Stress fee: `5.0 bp` per leg per side (`20.0 bp` round-trip across 2 legs).
  - Market impact: `0.5 * 0.7 * vol_1h * sqrt(ticket_usd / max(qvol_1h, 1))`
    on each leg at entry and exit.
- Capacity ladder: `$100K, $500K, $1M, $2M`.
- Placebo control: exact `+7 day` same-UTC-hour non-event window (excluding
  placebos that overlap an actual event window) with identical direction and
  holding horizon.
- Advance hurdles (primary `H = 8h`, `$500K` for Arm 1 / `$1M` for Arm 2):
  1. Positive aggregate net P&L under **stress** fees + impact.
  2. Remains positive after removing the single largest winning event.
  3. Beats matched `+7d` placebo in aggregate.
  4. Median 1h volume participation on the thinner leg `< 10%`.
"""
from __future__ import annotations

import pandas as pd

ASSETS = ("BTCUSDT", "ETHUSDT")
WARMUP_START = pd.Timestamp("2023-10-01 00:00:00", tz="UTC")
SAMPLE_START = pd.Timestamp("2024-04-01 00:00:00", tz="UTC")
SAMPLE_END = pd.Timestamp("2026-10-31 23:00:00", tz="UTC")

QUANTILE_WINDOW_HOURS = 180 * 24  # 4,320 strictly causal hours
BASIS_MEDIAN_HOURS = 24
OI_LOW_QUANTILE = 0.01
BASIS_HIGH_QUANTILE = 0.99
COOLDOWN_HOURS = 24

PRIMARY_HORIZON_H = 8
ROBUSTNESS_HORIZON_H = 24
PLACEBO_SHIFT_DAYS = 7

BASE_FEE_SIDE = 2.0 / 10_000    # 8.0 bp round-trip across 2 legs
STRESS_FEE_SIDE = 5.0 / 10_000  # 20.0 bp round-trip across 2 legs
IMPACT_Y = 0.7
TICKET_LADDER_USD = (100_000.0, 500_000.0, 1_000_000.0, 2_000_000.0)
MAX_MEDIAN_PARTICIPATION = 0.10
