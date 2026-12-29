"""Frozen before examining paired prices (2026-12-12, research/funding-forecast).

Feasibility only. Research universe, not a point-in-time cross section. Previously
inspected equity histories and Oct 26-Nov 1 transaction frequencies motivated the
question. Drop that entire week. Nov 23 onwards is a separate historical check,
not a virgin holdout. No fitting, rankings, inference or annualization.

Primary: equity tokens vs linear perpetuals. Separate comparator: BTC/ETH spot
vs nearest linear quarterly. Same regular US trading days and time for both.
Use the 16:01-19:59 UTC block, inside full US sessions, away from scheduled
funding. Free Tardis 25-level days only (Sep 1, Oct 1, Dec 1). Each integer second
use the latest received books, both exchange and local ages in [0, 1s). Test
future bid / spot ask - 1 strictly above flat costs in spot-notional bp. Count
all valid seconds, exceedances, longest consecutive run, distinct dates and
stock-days. Separately report positive gaps before costs. No missing-day fills.

Keep the FIRST top-price trigger per instrument-day even on insufficient depth.
At trigger size both legs using target / spot ask (continuous units). Check
25-level displayed VWAP then, at +60s (assumed conversion), and +100ms after
that recheck (order transit). Require sufficient size and excess at all three.
No second attempt. Also report all size-qualified trigger seconds as diagnostics.
For equities only, inspect exit at first subsequent whole second with
future ask <= spot bid or the time stop, whichever comes first. Reprice at
+100ms on opposite sides. Count unresolved exits, retain timed-out losses.
Incomplete books never establish zero P&L. No fill, borrowing, margin survival
or reinvestment inference. No dated exit proxy at par. Need actual settlement,
spot disposal, margin paths and cash arrival before reporting portfolio returns.

Supplemental equity census across ALL eligible days: only paired UTC seconds
with buyer-initiated spot and seller-initiated perp aggTrades. Worst prices
within second (max spot, min perp), observed after second ends. Report the
first crossing and a fresh paired observation 60s later, never treat prints
as executable. Missing observations break runs. No pooling books and prints.

Screen assumes complete basis convergence, no funding or dividends, 1 USDT/USD,
no exit spread in trigger, 4% simple annual foregone yield on redeemed principal
for one day (quarterlies: time to expiry plus one day). Fees are fixed scenarios,
not measured VIP rates. Reserve stays untouched. Each standalone probe starts
with its own daily waiver, never sum as trades. $100k is diagnostic only.
Advance to a separate portfolio test only if the $2M book path passes on
at least two dates including the later period (equity requires an observed
exit and positive spread net of the budget on each). Never promote the smaller
size or choose the best ticker. This replication floor is not evidence of alpha.
"""
from __future__ import annotations

import pandas as pd

EQUITIES = ("NVDA", "TSLA", "AAPL")
DATED = ("BTC", "ETH")
SIZES = (2_000_000, 100_000)
TRADE_BP = 2 * (10 + 5)  # spot and futures per side, incl. settlement proxy
ANNUAL_BP = 400
LAG = 60
TRANSIT_US = 100_000
SECOND = 1_000_000
LATER = pd.Timestamp("2026-11-23", tz="UTC")


def sessions():
    # First full month with all three token pairs through last complete day
    # allowing one publication day. Omit Labor Day, Thanksgiving and early close.
    days = pd.bdate_range("2026-08-03", "2026-12-10", tz="UTC")
    omit = pd.to_datetime(["2026-09-07", "2026-11-26", "2026-11-27"], utc=True)
    prior = pd.date_range("2026-10-26", "2026-11-01", tz="UTC")
    return days.difference(omit.union(prior))


def block(day):
    # Stop at 19:59:00. Last trigger 19:57:58 leaves time to check both legs.
    start = day + pd.Timedelta("16:01:00")
    stop = day + pd.Timedelta("19:59:00")
    return start.value // 1000, stop.value // 1000


def expiry(day):
    return next(pd.Timestamp(d, tz="UTC") for d in (
        "2026-09-25 08:00", "2026-12-25 08:00"
    ) if pd.Timestamp(d, tz="UTC") > day + pd.Timedelta("20h"))


def markets(symbol, day):
    if symbol in EQUITIES:
        return symbol + "BUSDT", symbol + "USDT"
    if symbol in DATED:
        return symbol + "USDT", symbol + "USDT_" + expiry(day).strftime("%y%m%d")
    raise ValueError(symbol)


def cost_bp(size, tenor_days=0.0):
    """USYC first $1m combined waiver. Dated probes redeem and re-subscribe on separate days."""
    exempt = 1_000_000
    redemption = 3 * max(size - exempt, 0)
    remaining = exempt if tenor_days > 0 else max(exempt - size, 0)
    subscription = 4 * max(size - remaining, 0)
    return TRADE_BP + (redemption + subscription) / size + ANNUAL_BP * (1 + tenor_days) / 365
