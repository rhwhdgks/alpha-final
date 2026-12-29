"""Local pre-specification, 2026-12-12. No portfolio or fill claims.

Following basis_protocol, reuse NVDA TSLA AAPL and 2M USDT (100k sensitivity
only), 10+5bp per side and USYC waiver, 4% simple opportunity cost. No ranking,
search, threshold changes or inference. Already explored equity data, incl.
three book dates and a CME bulletin. This is historical, not unseen OOS.

A. Buy bStock, short the corresponding perpetual. Screen regular funding alone,
no basis income. Two distinct hypotheses, no selection between them.
* Next settlement: every complete 8h UTC cycle within the two intervals below
  (including weekends). Every completed minute 1..478, decide at close boundary
  +1s. The 60s cash delay and 100ms transit must fit before settlement. Exit
  probe one minute after settlement. Freeze the linearly weighted mean of
  minute premium closes observed so far as the mean for the remaining interval,
  0% stock interest, +/-5bp damper and +/-2% cap. No further adjustment of
  published premiums. Stop at first cost crossing per cycle. No future prices
  in signal. Crossing means expected bps strictly above cost_bp(size), same
  conservative same-day waiver budget even across midnight. Recheck forecast
  after 60s. Report realized regular rate, first and planned recheck, actual
  funding cash per fixed unit relative to first decision minute mark. Compare
  last eligible forecast MAE vs zero on matched cycles. Missing prefix data
  invalidate subsequent updates. Separate post Dec 3 rule-change cycles.
* Weekly: nonoverlapping Monday 16:01 UTC decisions. Require BOTH previous
  and following 7 days wholly inside the same interval. Predict next 21 regular
  payments from sum of last 21 rates on the decision reference mark (last
  known settlement mark). Cost = cost_bp(size, 7), including one day for cash.
  Actual fixed-unit cash = sum(rate * event mark), in bp of the same reference.
  Special dividend adjustments separately, never alpha or selection inputs.
  Include failed triggers and all eligible weeks; no stacking returns.
* Unconditional benchmark: continuous fixed units per interval from 00:01
  through its end. Show signed regular funding received, special separately,
  in bp of first regular mark. Compare to single conversion and trade budget
  plus elapsed carry and one day. First funding excluded. No backfilled marks.
  Benchmarks diagnose amortization only and cannot pass either hypothesis.
* Screening floor per horizon: hits covering budget both ex ante and ex post
  at primary size on >=2 distinct UTC decision dates incl. one from Nov 23.
  Still require independent book and collateral validation before P&L.

B. Long CME single-stock nearest quarterly, short Binance same ticker.
Look for synchronized executable quotes on Sep 1, Oct 1, Dec 1 in prior UTC
window. If absent, never impute a CME price from settlements or stock prices.
Show necessary Binance-side capacity separately. Each decision second in
16:01:00-19:57:58 UTC, at most 1s old (strictly less), round target DOWN to
whole 100-share or 10-share contracts at current perp bid. Require bid depth
at decision, +60s and +60.100s for unchanged shares. No assumed CME margin
offset. Provide the 7 Dec public bulletin Dec contract counts for context
only. No spread or executable performance claim without both books.
"""
import numpy as np
import pandas as pd

PERIODS = tuple((pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC")) for a, b in (
    ("2026-08-03", "2026-10-26"), ("2026-11-02", "2026-12-11")
))
CHANGE = pd.Timestamp("2026-12-03 03:30", tz="UTC")
LOT = (100, 10)
LAST_MINUTE = 478


def forecast_bp(premium):
    """One row per 8h cycle, 480 closed one-minute premiums in decimal units."""
    x = np.asarray(premium, dtype=float)
    if x.ndim != 2 or x.shape[1] != 480:
        raise ValueError("Expected 480 minutes per cycle")
    weights = np.arange(1., 481.)
    average = np.cumsum(x * weights, axis=1) / weights.cumsum()
    return np.clip(average + np.clip(-average, -.0005, .0005), -.02, .02) * 10000
