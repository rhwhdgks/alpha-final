"""Exploratory weekly study, locked on 2026-12-12 before new funding / OI outcomes.

Question: can the existing premium + OI crowding statistic prioritize funding
opportunities better than past funding alone? No stock return prediction.

Frame: match historical Tardis Binance spot bStocks and equity perpetual
symbols against Binance metadata and Nasdaq US directories. Exclude ETFs,
HK listings and non-equities. Record aliases, first seen dates and exclusions.
Metadata viewed before design. Present-day classifications may miss old listings.
No claims about a delisting-complete universe. Exclude NVDA/TSLA/AAPL for the
primary analysis. Also show the identical rule with those names restored.
No further stock, period or fee selection.

Take the previous two test spans, excluding Oct 26-Nov 1. Monday 16:01 UTC
decisions with 7 previous and next days inside a span. Omit Nov 9 because the
14-day OI window intersects the omitted week. Allow July warm-up only.
Require both legs listed before the 7-day feature window, at least 30 days
of perp funding and 14 full UTC days of five-minute dollar OI averaging
>= $25M (Kairos framework). Report pre-OI-filter diagnostics as a sensitivity.
At most 1% missing OI per day, no filling; require endpoints. 7 complete
UTC days through Sunday: average of hourly closing premium indices and
log change in OI contract quantities (Sunday 23:55 to Sunday 23:55).
Regular hours are full hours inside US cash sessions. After-hours minus
regular premium, contract OI change, raw premium and FINRA days to cover
(lag settlement by 21 calendar days; no revised rows; not borrow fees)
are explanatory diagnostics only. No correlation-based selection.

Use equity_funding_protocol's 2M USDT flat budget cost_bp(2M,7) for a
standalone week. Rank eligible names with prior 21 regular rates above the
budget. Compare two ways of choosing ONE: highest prior rate sum, or highest
0.5*(cross-sectional z of premium + z of log OI change). Standardize on all
eligible names before screening, break ties alphabetically, no fitted weights.
If no candidate both wait (zero incremental cash). With one candidate both
choose it. Require complete 21-event histories. Never replace missing future
outcomes or skip losses. Each probe resets, even on a repeated ticker.
Primary: mean paired weekly difference in next 21 regular cash bp less budget,
NOT a filled return. Report number of different choices and winning weeks.
Also report all regular and special cash in actual week separately and the
fraction of all candidates clearing cost. Fixed reference mark at last regular
settlement before decision; base quantity fixed. Separate diagnostics of
missed opportunities, concurrent picks, and one-minute public trade flow.
No use of prices or volumes after decision as filters.

Secondary: weekly Spearman IC vs next 21 regular cash on all eligible names
before cost screen (minimum five names, nonconstant scores), average across
dates; report count and sign, not significance. No p-values on this short,
reused, correlated panel. Proceed only with positive paired difference, at
least two distinct positive excess weeks including one from Nov 23, and a
positive difference after removing any one week. Feasibility only.
"""
from datetime import timedelta

import pandas as pd

from finda_perp.experiments.basis_protocol import EQUITIES, SIZES, cost_bp
from finda_perp.experiments.equity_funding_protocol import PERIODS

OMIT = EQUITIES
ALIASES = {"STX": "STXX", "BB": "BBX", "QNT": "QNTX"}
WEEK = timedelta(days=7)
SIZE = SIZES[0]
BUDGET = cost_bp(SIZE, 7)
MIN_OI = 25_000_000


def anchors():
    for left, right in PERIODS:
        for day in pd.date_range(left, right, freq="W-MON"):
            decision = day + timedelta(hours=16, minutes=1)
            if (decision - WEEK >= left and decision + WEEK <= right
                    and day != pd.Timestamp("2026-11-09", tz="UTC")):
                yield decision
