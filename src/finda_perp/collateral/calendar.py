"""Official Federal Reserve Fedwire holiday calendar & redemption settlement timing."""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ET = ZoneInfo("America/New_York")


def build_fedwire_open_dates(start_date: str, end_date: str) -> pd.DatetimeIndex:
    """Official Federal Reserve Financial Services (Fedwire) business days.

    Matches Federal Reserve Bank holiday rules:
      - Fixed holidays: Jan 1, Jun 19 (from 2022), Jul 4, Nov 11 (Veterans), Dec 25.
        If Sunday -> observed Monday. If Saturday -> Fedwire is NOT closed Friday.
      - Floating holidays: MLK Day, Presidents' Day, Memorial Day, Labor Day,
        Columbus Day, Thanksgiving Day.
      - Good Friday is OPEN on Fedwire (unlike NYSE/NASDAQ).
    """

    def nth_weekday(yr: int, mo: int, wd: int, n: int) -> dt.date:
        d = dt.date(yr, mo, 1)
        offset = (wd - d.weekday()) % 7
        return d + dt.timedelta(days=offset + 7 * (n - 1))

    def last_weekday(yr: int, mo: int, wd: int) -> dt.date:
        d = dt.date(yr, 12, 31) if mo == 12 else dt.date(yr, mo + 1, 1) - dt.timedelta(days=1)
        offset = (d.weekday() - wd) % 7
        return d - dt.timedelta(days=offset)

    def fixed_fed_holiday(yr: int, mo: int, day: int) -> dt.date | None:
        d = dt.date(yr, mo, day)
        if d.weekday() == 6:  # Sunday -> observed Monday
            return d + dt.timedelta(days=1)
        if d.weekday() == 5:  # Saturday -> Fedwire NOT closed Friday
            return None
        return d

    y0 = pd.Timestamp(start_date).year
    y1 = pd.Timestamp(end_date).year
    holidays: set[dt.date] = set()
    for yr in range(y0, y1 + 1):
        fixed_list = [(1, 1), (7, 4), (11, 11), (12, 25)]
        if yr >= 2022:
            fixed_list.append((6, 19))
        for mo, dy in fixed_list:
            hd = fixed_fed_holiday(yr, mo, dy)
            if hd is not None:
                holidays.add(hd)
        holidays.add(nth_weekday(yr, 1, 0, 3))    # MLK Jr. Day
        holidays.add(nth_weekday(yr, 2, 0, 3))    # Washington's Birthday
        holidays.add(last_weekday(yr, 5, 0))      # Memorial Day
        holidays.add(nth_weekday(yr, 9, 0, 1))    # Labor Day
        holidays.add(nth_weekday(yr, 10, 0, 2))   # Columbus Day
        holidays.add(nth_weekday(yr, 11, 3, 4))   # Thanksgiving Day

    all_bd = pd.bdate_range(start=start_date, end=end_date, freq="B")
    return all_bd[~all_bd.isin(pd.to_datetime(sorted(holidays)))]


def next_redemption_settlement_et(
    request_dt: dt.datetime,
    fedwire_open_dates: pd.DatetimeIndex,
    cutoff_hour_et: int = 14,
    settle_bdays: int = 1,
    settle_hour_et: int = 16,
) -> dt.datetime:
    """Compute exact ET settlement timestamp respecting fund cutoff and Fedwire business days.

    Fixes the cutoff edge case audited in PS-13:
      - Request on a Fedwire-open day STRICTLY BEFORE `cutoff_hour_et` counts as today's
        submission -> settles `settle_bdays` Fedwire business days later.
      - Request at/after `cutoff_hour_et` on a Fedwire-open day rolls to NEXT Fedwire open
        day's submission -> settles `1 + settle_bdays` Fedwire business days after today.
      - Request on a Fedwire-closed day (weekend/holiday) rolls to next Fedwire open day's
        submission -> settles `settle_bdays` Fedwire business days after that submission day.
    """
    if request_dt.tzinfo is None:
        raise ValueError("request_dt must be timezone-aware")
    if settle_bdays < 0:
        raise ValueError("settle_bdays must be non-negative")
    req_et = request_dt.astimezone(ET)
    req_date_str = req_et.strftime("%Y-%m-%d")

    fed_strs = [d.strftime("%Y-%m-%d") for d in fedwire_open_dates]
    pos = int(np.searchsorted(fed_strs, req_date_str, side="left"))
    if pos >= len(fed_strs):
        raise ValueError("request_dt exceeds provided fedwire_open_dates range")

    if fed_strs[pos] == req_date_str:
        # Open Fedwire day: check cutoff
        submission_idx = pos if req_et.hour < cutoff_hour_et else pos + 1
    else:
        # Closed day: submission occurs on next open Fedwire day (pos)
        submission_idx = pos

    settle_idx = submission_idx + settle_bdays
    if settle_idx >= len(fed_strs):
        raise ValueError("Settlement date exceeds provided fedwire_open_dates range")

    sd = dt.date.fromisoformat(fed_strs[settle_idx])
    settle_dt = dt.datetime(sd.year, sd.month, sd.day, settle_hour_et, 0, tzinfo=ET)
    # T+0 guard: if cutoff_hour_et > settle_hour_et and request occurred after today's settle_hour_et,
    # roll cleanly to the next open Fedwire settlement slot instead of returning a past timestamp.
    if settle_dt < req_et:
        settle_idx += 1
        if settle_idx >= len(fed_strs):
            raise ValueError("Settlement date exceeds provided fedwire_open_dates range")
        sd = dt.date.fromisoformat(fed_strs[settle_idx])
        settle_dt = dt.datetime(sd.year, sd.month, sd.day, settle_hour_et, 0, tzinfo=ET)
    return settle_dt
