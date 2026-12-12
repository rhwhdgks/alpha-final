"""Preregistered weekly equity carry diagnostics. No candle prices used as fills."""
from __future__ import annotations

from datetime import timedelta
import json

import numpy as np
import pandas as pd

from finda_perp.data_sources.binance_crypto import _parse_kline_zip
from finda_perp.experiments.basis_protocol import LATER
from finda_perp.experiments.crypto_intraday import archive
from finda_perp.experiments.intraday_liquidity import flow_windows
from finda_perp.experiments.stock_panel_protocol import BUDGET, MIN_OI, OMIT, SIZE, WEEK, anchors
from finda_perp.experiments.stock_panel_sources import (
    CACHE, OUT, fetch, fetch_events, locked_assets, names, panel,
)
from finda_perp.strategies.crowding import _cs_zscore

DAY = timedelta(days=1)
SHORT_LAG = 21 * DAY


def oi_day(path):
    data = pd.read_csv(path, usecols=[0, 1, 2, 3])
    name, stamp = path.stem.split("-metrics-")
    if not data.symbol.eq(name).all() or data.create_time.duplicated().any():
        raise ValueError(path.name)
    slots = pd.date_range(stamp, periods=288, freq="5min", tz="UTC")
    ix = pd.DatetimeIndex(pd.to_datetime(data.create_time, utc=True))
    if not ix.isin(slots).all():
        raise ValueError(path.name)
    counts = data.sum_open_interest.to_numpy(float)
    dollars = data.sum_open_interest_value.to_numpy(float)
    if (counts < 0).any() or (dollars < 0).any():
        raise ValueError("Negative OI")
    valid = np.isfinite(counts) & np.isfinite(dollars)
    end = (ix == slots[-1]) & valid
    return dict(contract=name, day=slots[0], observations=int(valid.sum()),
                dollars=dollars[valid].mean() if valid.any() else np.nan,
                contracts=counts[end][0] if end.any() else np.nan)


def session_mask(times):
    local = times.tz_convert("America/New_York")
    dates = local.strftime("%Y-%m-%d")
    final = np.where(dates == "2026-11-27", 13, 16)
    full = (local.weekday < 5) & ~dates.isin(["2026-09-07", "2026-11-26"])
    return full & (local.hour >= 10) & (local.hour < final)


def premium_month(path):
    bars = _parse_kline_zip(path.read_bytes())
    ix = pd.DatetimeIndex(pd.to_datetime(bars.open_time_ms, unit="ms", utc=True))
    if (ix.has_duplicates or not ix.floor("h").equals(ix)
            or not (bars.close_time_ms-bars.open_time_ms).eq(3599999).all()):
        raise ValueError(path.name)
    return pd.Series(bars.close.to_numpy(), index=ix)


def market_features(at, oi, prem):
    midnight = at.normalize()
    window = oi.reindex(pd.date_range(midnight-2*WEEK, periods=14))
    hours = prem.reindex(pd.date_range(midnight-WEEK, periods=168, freq='h'))
    regular = session_mask(hours.index)
    end, start = window.contracts.iloc[[-1, -8]]
    sufficient = window.observations.ge(286).all()
    return dict(oi_14d=window.dollars.mean() if sufficient else np.nan,
                min_slots=window.observations.fillna(0).min(),
                doi=np.log(end/start) if min(end, start) > 0 else np.nan,
                premium=hours.mean(skipna=False)*10000,
                off_minus_regular=(hours[~regular].mean(skipna=False)
                                   - hours[regular].mean(skipna=False))*10000)


def finra(symbol):
    df = pd.DataFrame(json.loads((CACHE/'finra'/f'{symbol}.json').read_bytes()))
    if df.empty:
        return pd.DataFrame(columns=["available", "settlementDate", "daysToCoverQuantity"])
    df["available"] = pd.to_datetime(df.settlementDate, utc=True) + SHORT_LAG
    return df.loc[df.revisionFlag.isna()].sort_values("available")


def funding_history(contract):
    data = pd.DataFrame(json.loads((CACHE/'funding'/f'{contract}.json').read_bytes()))
    data["stamp"] = pd.to_datetime(data.fundingTime, unit="ms", utc=True)
    data["bp"] = data.fundingRate.astype(float)*10000
    data["mark"] = data.markPrice.astype(float)
    if (not data.symbol.eq(contract).all() or data.duplicated(["rateType", "stamp"]).any()
            or not data.stamp.is_monotonic_increasing
            or not data.rateType.isin(["Regular", "Special"]).all()
            or not np.isfinite(data[["bp", "mark"]]).all().all() or (data.mark <= 0).any()):
        raise ValueError(contract)
    return data


def audit_clock(at, history):
    """Abort, never remove a name on the basis of its subsequent settlement history."""
    regular = history.loc[history.rateType.eq('Regular'), 'stamp']
    due = pd.date_range(at-WEEK+timedelta(hours=7, minutes=59), periods=42, freq="8h")
    if not due.isin(regular.dt.floor("min")).all():
        raise ValueError("Incomplete settlement clock")
    for boundary in (at, at+WEEK):
        if history.stamp.between(boundary, boundary+timedelta(seconds=60.1)).any():
            raise ValueError("Settlement in decision/transit interval")


def prior_features(at, history, short):
    known = history[(history.stamp+timedelta(seconds=1) <= at) & history.rateType.eq("Regular")]
    recent = known[known.stamp > at-WEEK].tail(21)
    covered = short[short.available <= at]
    cover = pd.to_numeric(covered.daysToCoverQuantity.iloc[-1], errors='coerce') if len(covered) else np.nan
    return dict(history_ok=len(known) > 0 and known.stamp.iloc[0] <= at-30*DAY,
                prior_count=len(recent), prior_end=recent.stamp.iloc[-1] if len(recent) else pd.NaT,
                mark=recent.mark.iloc[-1] if len(recent) else np.nan,
                past=recent.bp.sum() if len(recent)==21 else np.nan,
                cover=cover if 0 <= cover < 999 else np.nan,
                settlement=covered.settlementDate.iloc[-1] if len(covered) else None)


def outcome(at, history, mark):
    start = at + timedelta(seconds=60, milliseconds=100)
    later = history[(history.stamp > start) & (history.stamp <= at+WEEK)]
    regular = later[later.rateType == 'Regular']
    special = later[later.rateType == 'Special']
    def cash(events):
        return (events.bp * events.mark).sum() / mark
    return dict(realized=cash(regular.head(21)) if len(regular) >= 21 else np.nan,
                seven_days=cash(regular), special=cash(special),
                events=len(regular), special_events=len(special))


def construct():
    grid = panel(locked_assets())
    files = [CACHE/f for f in names(grid)]
    days = pd.DataFrame([oi_day(path) for path in files if 'metrics' in path.parts])
    days.to_csv(OUT/'daily_oi.csv', index=False)
    rows = []
    for (symbol, contract), group in grid.groupby(['symbol','contract']):
        oi = days[days.contract.eq(contract)].set_index("day")
        prem = pd.concat([premium_month(path) for path in files
                          if path.parent.name == "1h" and path.parent.parent.name == contract])
        history = funding_history(contract)
        short = finra(symbol)
        for at in group.decision:
            audit_clock(at, history)
            known = prior_features(at, history, short)
            rows.append(dict(symbol=symbol, decision=at, contract=contract, **known,
                             **market_features(at, oi, prem), **outcome(at, history, known['mark'])))
    frame = pd.DataFrame(rows)
    frame['complete'] = (frame.history_ok & frame.prior_count.eq(21) &
                         np.isfinite(frame[['past','doi','premium','oi_14d']]).all(axis=1))
    frame['liquid'] = frame.complete & frame.oi_14d.ge(MIN_OI)
    return frame


def score(group):
    group = group.copy()
    group['crowding'] = .5*(_cs_zscore(group.premium) + _cs_zscore(group.doi))
    return group


def choose(group, key):
    """No future values or transaction-level liquidity in the ranking inputs."""
    available = group.loc[group.past.gt(BUDGET), ['symbol', key]]
    if available.empty:
        return None
    if len(available) == 1:
        return available.symbol.iloc[0]
    if available[key].isna().any():
        raise ValueError("Undefined rank among candidates")
    return available.sort_values([key, 'symbol'], ascending=[False, True]).symbol.iloc[0]


def pick(group, key):
    chosen = choose(group, key)
    if chosen is None:
        return dict(symbol="WAIT", realized=np.nan, net=0., seven_net=0., special=0.)
    r = group[group.symbol == chosen].iloc[0]
    if not np.isfinite(r.realized):
        raise ValueError("Unresolved selected outcome")
    return dict(symbol=chosen, realized=r.realized, net=r.realized-BUDGET,
                seven_net=r.seven_days-BUDGET, special=r.special)


def evaluate(frame):
    rows, correlations = [], []
    for universe in ('new_only', 'all'):
        candidates = frame[~frame.symbol.isin(OMIT)] if universe == 'new_only' else frame
        for gate in ('liquid', 'complete'):
            for at in anchors():
                group = score(candidates[(candidates.decision == at) & candidates[gate]])
                if group.realized.isna().any():
                    raise ValueError("Unobserved future outcome retained; cannot grade")
                row = dict(universe=universe, gate=gate, decision=at, eligible=len(group),
                           above=(group.past > BUDGET).sum(), actual=(group.realized > BUDGET).sum(),
                           both=(group.past.gt(BUDGET) & group.realized.gt(BUDGET)).sum())
                for key in ('past','crowding'):
                    row.update({key+'_'+k:v for k,v in pick(group,key).items()})
                row['diff'] = row['crowding_net']-row['past_net']
                rows.append(row)
                for key in ('past', 'crowding', 'premium', 'doi', 'off_minus_regular', 'cover'):
                    sample = group[[key, 'realized']].dropna()
                    value = np.nan
                    if len(sample) >= 5 and (sample.nunique() >= 2).all():
                        value = sample[key].rank().corr(sample.realized.rank())
                    correlations.append(dict(universe=universe,gate=gate,decision=at,
                                             signal=key,n=len(sample),rho=value))
    return pd.DataFrame(rows), pd.DataFrame(correlations)


def summarize(weeks):
    rows = []
    for (universe, gate), sub in weeks.groupby(['universe','gate']):
        positive = sub.crowding_net > 0
        wins = positive.sum()
        later = (positive & (sub.decision >= LATER)).sum()
        worst = (sub['diff'].sum()-sub['diff'].max())/(len(sub)-1)
        different = sub.past_symbol != sub.crowding_symbol
        rows.append(dict(universe=universe, gate=gate, weeks=len(sub), eligible=sub.eligible.sum(),
                         above=sub.above.sum(), actual=sub.actual.sum(), both=sub.both.sum(),
                         active=(sub.above>0).sum(), different=different.sum(),
                         past_wins=(sub.past_net>0).sum(), crowding_wins=wins, later_wins=later,
                         beat=(sub['diff']>0).sum(), past_mean=sub.past_net.mean(),
                         crowding_mean=sub.crowding_net.mean(), mean_diff=sub['diff'].mean(),
                         worst_leave_one_out=worst, advance=bool(universe=='new_only' and gate=='liquid'
                            and sub['diff'].mean()>0 and wins >= 2 and later and worst>0)))
    return pd.DataFrame(rows)


def report(df):
    weeks, ic = evaluate(df)
    weeks.to_csv(OUT/'weeks.csv',index=False)
    ic.to_csv(OUT/'ranks.csv',index=False)
    ic.groupby(['universe','gate','signal']).rho.agg(['count','mean',
        ('positive',lambda g: g.gt(0).sum())]).to_csv(OUT/'rank_summary.csv')
    summarize(weeks).to_csv(OUT/'summary.csv',index=False)
    coverage = []
    for group, data in [('new_only', df.loc[~df.symbol.isin(OMIT)]), ('all', df)]:
        for name, part in [('history', data), ('incomplete', data[~data.complete]),
                           ('complete', data[data.complete]), ('liquid', data[data.liquid])]:
            covered = part.realized.gt(BUDGET)
            estimated = part.past.gt(BUDGET)
            coverage.append(dict(universe=group, sample=name, symbols=part.symbol.nunique(),
                                 rows=len(part), above=estimated.sum(), actual=covered.sum(),
                                 both=(estimated & covered).sum(), peak_bp=part.realized.max()))
    pd.DataFrame(coverage).to_csv(OUT/'coverage.csv',index=False)


def transaction_flow(df):
    """Same-direction prints for every past-rate crossing, including excluded cases.

    Eligibility and rankings never use these observations. A met quantity here
    would not guarantee a fill, and sparse prints do not prove insufficient depth.
    """
    sources, result = [], []
    lag = timedelta(seconds=60, milliseconds=100)
    for r in df[df.past > BUDGET].itertuples():
        for leg, time in [('entry', r.decision+lag), ('exit', r.decision+WEEK+lag)]:
            row = dict(symbol=r.symbol, decision=r.decision, probe=time, leg=leg,
                       units=SIZE/r.mark, complete=r.complete, liquid=r.liquid)
            for key, directory, ticker in [('spot', 'spot', r.symbol+'BUSDT'),
                                           ('perp', 'futures/um', r.contract)]:
                path = f"{directory}/daily/aggTrades/{ticker}/{ticker}-aggTrades-{time:%Y-%m-%d}.zip"
                data = archive(path, sources)
                _, qty = flow_windows(data, time, buying=(leg == 'entry') == (key == 'spot'))
                row[key+'_fraction'] = qty / row['units']
            row['joint_fraction'] = min(row['spot_fraction'], row['perp_fraction'])
            result.append(row)
    pd.DataFrame(result).to_csv(OUT/'flow.csv', index=False)
    pd.DataFrame(sources).drop_duplicates().to_csv(OUT/'flow_sources.csv', index=False)


def main():
    fetch()
    fetch_events()
    data = construct()
    data.to_csv(OUT/'panel.csv',index=False)
    report(data)
    transaction_flow(data)


if __name__ == '__main__':
    main()
