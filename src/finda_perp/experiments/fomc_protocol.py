"""Single historical feasibility test, fixed before looking at event returns.

Transfer Lucca & Moench's equity pre-announcement hypothesis to BTC. This
introduces outright market risk. No claim of a known crypto premium.
Source: https://www.newyorkfed.org/research/staff_reports/sr512.html
Dates: https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm

Use all scheduled statement dates covered by the existing BTC minute files
(March 2024 through October 2026). Primary period is the existing USYC
window. Earlier dates are a market diagnostic only. No choice of direction,
asset, holding window or event subset after observing results.

At 13:45 New York on the previous calendar day, commit to five equal BTC
buys at 13:50..13:54 and matching sells the next day at the same times.
Both legs finish before the 14:00 statement. Size from the 13:43 minute
close, allowing one full minute for publication. Approximate each minute
using same-direction market trade VWAP, never a bar close as a fill.
Report participation without screening on future volume. Charge both
notionals, apply raw signed funding at settlement marks and stress another
5 bp per side. One missing observation invalidates the run.

Fixed $1m initial reference exposure (10% of $10m, not a capacity estimate).
Measure incremental USD without reinvesting profits, assuming posted USYC
remains remunerated. Compare with the full-window passive minus waiting
benchmark (5% cash, 25 bp external custody, 2% haircut scenario). No
redemption, liquidation or execution simulation. Use the prior week at
identical local times as a market placebo. Exclude comparisons crossing the
USYC start from the primary paired statistic, never drop an event from P&L.

Advance only if stressed cash covers the whole benchmark gap, remains above
it after deleting the largest gain, and exceeds placebo cash on matched
dates in aggregate. These are diagnostic hurdles, not significance tests.
"""
import pandas as pd

NY = "America/New_York"
START = pd.Timestamp("2025-07-25", tz="UTC")
STOP = pd.Timestamp("2026-11-01", tz="UTC")
NAV = 10_000_000
TARGET = NAV / 10
FEE = 5 / 10_000
STRESS = 5 / 10_000
SLICES = 5
DATES = (
    "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31",
    "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17",
    "2026-07-29", "2026-09-16", "2026-10-28",
)


def schedule(date, placebo=False):
    day = pd.Timestamp(date, tz=NY) - pd.DateOffset(days=7 if placebo else 0)
    entry = (day - pd.DateOffset(days=1)).replace(hour=13, minute=50)
    return entry.tz_convert("UTC"), day.replace(hour=13, minute=50).tz_convert("UTC")
