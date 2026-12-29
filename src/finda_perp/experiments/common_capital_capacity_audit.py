"""Empirical orderbook depth, realized-volume market impact, and AUM capacity audit.

Measures additional execution costs (beyond already-deducted explicit fees) per
traded dollar on the exact same two-leg denominator as `execution_audit.csv`
(`3.8513bp/dollar` break-even for VolOnly, `3.8486bp/dollar` for Fixed4).

Run after `python -m finda_perp.experiments.common_capital_execution_audit`.
Requires cached historical hourly volumes in `data/raw/` and captured Binance
L2 snapshot / 5m close-share files in `data/raw/capacity_audit/`.
"""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from finda_perp.experiments.common_capital_carry import HOUR, OUT
from finda_perp.experiments.equity_carry_overlay import invested_equity_symbols

CAP_RAW = Path("data/raw/capacity_audit")
EQ_HOURLY_DIR = Path("data/raw/equity_crowding/hourly")
CRYPTO_ARB_DIR = Path("data/raw/crypto_arb")
CRYPTO_NOV_DIR = Path("data/raw/crypto_carry_overlay/price_funding_extension")


def walk_orderbook_slippage_bp(levels: list[list[float]], mid: float, notional_usd: float, side: str) -> tuple[float, bool]:
    """Compute instantaneous VWAP slippage in bp vs `mid` when sweeping `notional_usd`.

    Parameters
    ----------
    levels : list of [price, qty]
        Sorted orderbook levels (descending for bids when selling/shorting;
        ascending for asks when buying/covering).
    mid : float
        Top-of-book mid price `(best_bid + best_ask) / 2`.
    notional_usd : float
        Dollar notional to execute (measured at `mid`, i.e. target quantity = `notional_usd / mid`).
    side : {'sell', 'buy'}
        'sell' hits bids (short perp entry/increase); 'buy' lifts asks (short perp exit/decrease).

    Returns
    -------
    (slippage_bp, exhausted)
        `exhausted` is True if `notional_usd` exceeds total available depth in `levels`.
    """
    if notional_usd <= 0.0:
        return 0.0, False
    if mid <= 0.0 or not levels:
        raise ValueError("Invalid mid price or empty orderbook")
    target_qty = notional_usd / mid
    rem = target_qty
    cost_usd = 0.0
    filled_qty = 0.0
    for price, qty in levels:
        take = min(rem, qty)
        cost_usd += take * price
        filled_qty += take
        rem -= take
        if rem <= 1e-12:
            break
    exhausted = rem > 1e-9
    if exhausted:
        # Value unfilled remainder at worst captured level (explicitly flagged via `exhausted=True`)
        worst_p = levels[-1][0]
        cost_usd += rem * worst_p
        filled_qty += rem
    vwap = cost_usd / filled_qty
    if side == "sell":
        slip_bp = (mid - vwap) / mid * 10_000.0
    elif side == "buy":
        slip_bp = (vwap - mid) / mid * 10_000.0
    else:
        raise ValueError(f"Unknown side: {side}")
    if slip_bp < -1e-12:
        raise ValueError(f"Negative orderbook slippage ({slip_bp:.4f}bp) indicates crossed or unsorted book")
    return max(0.0, float(slip_bp)), exhausted


def sqrt_impact_bp(
    notional_usd: float,
    bar_volume_usd: float,
    bar_vol: float,
    half_spread_bp: float,
    y_coeff: float,
) -> float:
    """Half-spread plus Kyle-Obizhaeva / Almgren-Chriss square-root market impact (bp)."""
    if notional_usd <= 0.0:
        return 0.0
    if bar_volume_usd <= 0.0 or not np.isfinite(bar_volume_usd):
        raise ValueError("Positive finite execution-window volume required")
    pov = notional_usd / bar_volume_usd
    return float(half_spread_bp + y_coeff * bar_vol * np.sqrt(pov) * 10_000.0)


def _window_orders(
    orders: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    equity_symbols: set[str] | None = None,
) -> pd.DataFrame:
    """Select accepted trades belonging to evaluation window `(start, end]` with exact `bar_open_ts`.

    Uses ledger-emitted `bar_open_ts` / `is_equity` when present (handling open-gap liquidations,
    intrabar `bar_end - 1ms` liquidations, `offset > 0` funding liquidations, emergency deleveraging,
    and terminal crypto unwinds seamlessly), and falls back safely for legacy 9-column order CSVs.
    """
    accepted = orders.loc[orders.kind.ne("rejected")].copy()
    if accepted.empty:
        out = accepted.copy()
        for col in ("is_equity", "perp_sym", "bar_open_ts", "spot_notional_nav", "perp_notional_nav", "perp_side"):
            if col not in out.columns:
                out[col] = pd.Series(dtype=object)
        return out

    eq_set = set(equity_symbols) if equity_symbols is not None else set(invested_equity_symbols())
    if "is_equity" in accepted.columns:
        is_eq = accepted["is_equity"].astype(bool)
    else:
        is_eq = accepted["symbol"].isin(eq_set)

    if "bar_open_ts" in accepted.columns and accepted["bar_open_ts"].notna().all():
        bar_open = pd.to_datetime(accepted["bar_open_ts"], utc=True, format="ISO8601")
        include = (bar_open >= start) & (bar_open < end)
    else:
        fill_utc = pd.to_datetime(accepted["fill_ts"], utc=True, format="ISO8601")
        # Legacy 9-column fallback:
        # - Liquidations always belong to `fill_ts.floor("h")` (covers bar_open, bar_open+offset, and bar_end-1ms).
        # - Equity close auction fills (`enter`, `resize`, `exit`, `unwind`, `terminal`) and crypto `terminal` fills
        #   belong to `fill_ts - HOUR`.
        # - Crypto open fills (including ordinary open-bar `unwind`) belong to `fill_ts`.
        is_liq = accepted["kind"].eq("liquidation")
        is_close_bar = (~is_liq) & (is_eq | accepted["kind"].eq("terminal"))
        bar_open = pd.Series(
            np.where(
                is_liq,
                fill_utc.dt.floor("h"),
                np.where(is_close_bar, fill_utc - HOUR, fill_utc),
            ),
            index=accepted.index,
        )
        bar_open = pd.to_datetime(bar_open, utc=True, format="ISO8601")
        include = (bar_open >= start) & (bar_open < end)

    traded = accepted.loc[include].copy()
    traded["is_equity"] = is_eq.loc[include].to_numpy(dtype=bool)
    traded["perp_sym"] = np.where(traded["is_equity"], traded["symbol"] + "USDT", traded["symbol"])
    traded["bar_open_ts"] = pd.to_datetime(bar_open.loc[include], utc=True, format="ISO8601")
    traded["spot_notional_nav"] = np.where(traded.kind.ne("liquidation"), traded.qty * traded.spot_price, 0.0)
    traded["perp_notional_nav"] = np.where(traded.kind.ne("unwind"), traded.qty * traded.perp_price, 0.0)
    traded["perp_side"] = np.where(traded.short_target > traded.short_before, "sell", "buy")
    return traded


def _load_perp_bar_stats(perp_syms: list[str], equity_perp_syms: set[str]) -> dict[str, pd.DataFrame]:
    """Load exact realized hourly perp `quote_volume` and Parkinson 1h vol for all 15 symbols."""
    stats: dict[str, pd.DataFrame] = {}
    for psym in perp_syms:
        if psym in equity_perp_syms:
            df = pd.read_csv(
                EQ_HOURLY_DIR / f"{psym}_hourly.csv.gz",
                usecols=["open_time_ms", "high", "low", "quote_volume"],
            )
            df["time"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True).dt.floor("h")
            df["qvol"] = df["quote_volume"].astype(float)
            ratio = np.maximum(df["high"].astype(float) / df["low"].astype(float), 1.0)
            hl_vol = np.log(ratio) / np.sqrt(4.0 * np.log(2.0))
            med_vol = float(hl_vol[hl_vol > 0].median())
            df["vol_1h"] = np.where(hl_vol > 0, hl_vol, med_vol)
            stats[psym] = df[["time", "qvol", "vol_1h"]].drop_duplicates("time", keep="last").set_index("time")
        else:
            p = next(CRYPTO_ARB_DIR.glob(f"{psym}_hourly_panel_*.csv"))
            df = pd.read_csv(p, usecols=["time", "F_high", "F_low", "F_qvol", "S_qvol"])
            df["time"] = pd.to_datetime(df["time"], utc=True).dt.floor("h")
            df["qvol"] = df["F_qvol"].astype(float)
            ratio = np.maximum(df["F_high"].astype(float) / df["F_low"].astype(float), 1.0)
            hl_vol = np.log(ratio) / np.sqrt(4.0 * np.log(2.0))
            med_vol = float(hl_vol[hl_vol > 0].median())
            df["vol_1h"] = np.where(hl_vol > 0, hl_vol, med_vol)
            frames = [df[["time", "qvol", "vol_1h"]]]
            # Append Nov 2026 Binance Vision 1h klines if cached
            kl_dir = CRYPTO_NOV_DIR / "futures" / "um" / "daily" / "klines" / psym / "1h"
            if kl_dir.exists():
                nov_rows = []
                for zp in sorted(kl_dir.glob("*.zip")):
                    with zipfile.ZipFile(zp) as zf:
                        with zf.open(zf.namelist()[0]) as fh:
                            raw = pd.read_csv(fh)
                            if "open_time" in raw.columns:
                                kdf = raw[["open_time", "high", "low", "quote_volume"]].copy()
                            else:
                                fh.seek(0)
                                raw = pd.read_csv(fh, header=None)
                                kdf = raw.iloc[:, [0, 2, 3, 7]].copy()
                                kdf.columns = ["open_time", "high", "low", "quote_volume"]
                            nov_rows.append(kdf)
                if nov_rows:
                    ndf = pd.concat(nov_rows, ignore_index=True)
                    ndf["time"] = pd.to_datetime(ndf["open_time"].astype(np.int64), unit="ms", utc=True).dt.floor("h")
                    ndf["qvol"] = ndf["quote_volume"].astype(float)
                    nratio = np.maximum(ndf["high"].astype(float) / ndf["low"].astype(float), 1.0)
                    nhl = np.log(nratio) / np.sqrt(4.0 * np.log(2.0))
                    ndf["vol_1h"] = np.where(nhl > 0, nhl, med_vol)
                    frames.append(ndf[["time", "qvol", "vol_1h"]])
            full = pd.concat(frames, ignore_index=True).drop_duplicates("time", keep="last").set_index("time")
            stats[psym] = full
    return stats


def _validate_l2_levels(levels: list[list[float]], descending: bool, label: str) -> None:
    if not levels:
        raise ValueError(f"Empty {label} book")
    prev_p = None
    for price, qty in levels:
        if not np.isfinite(price) or not np.isfinite(qty) or price <= 0.0 or qty <= 0.0:
            raise ValueError(f"Invalid price/qty in {label} book")
        if prev_p is not None:
            if descending and price > prev_p:
                raise ValueError(f"Bid book not sorted descending in {label}")
            if not descending and price < prev_p:
                raise ValueError(f"Ask book not sorted ascending in {label}")
        prev_p = price


def _load_l2_snapshot(path: Path) -> tuple[str, dict[str, dict]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    books: dict[str, dict] = {}
    for sym, entry in raw["symbols"].items():
        bids = entry["bids"]
        asks = entry["asks"]
        _validate_l2_levels(bids, descending=True, label=f"{sym} bids")
        _validate_l2_levels(asks, descending=False, label=f"{sym} asks")
        if bids[0][0] >= asks[0][0]:
            raise ValueError(f"Crossed top-of-book for {sym}: bid={bids[0][0]} >= ask={asks[0][0]}")
        mid = 0.5 * (bids[0][0] + asks[0][0])
        spread_bp = (asks[0][0] - bids[0][0]) / mid * 10_000.0
        books[sym] = {
            "mid": mid,
            "spread_bp": spread_bp,
            "half_spread_bp": 0.5 * spread_bp,
            "bids": bids,
            "asks": asks,
            "bid_5bp_usd": sum(p * q for p, q in bids if p >= mid * (1.0 - 0.0005)),
            "bid_10bp_usd": sum(p * q for p, q in bids if p >= mid * (1.0 - 0.0010)),
            "ask_5bp_usd": sum(p * q for p, q in asks if p <= mid * (1.0 + 0.0005)),
            "ask_10bp_usd": sum(p * q for p, q in asks if p <= mid * (1.0 + 0.0010)),
        }
    return raw["captured_utc"], books


def _evaluate_aum(
    traded: pd.DataFrame,
    base_nav: float,
    aum_usd: float,
    model_kind: str,
    books: dict[str, dict],
    share5_map: dict[str, float],
    recent_scale_map: dict[str, float],
    spot_extra_bp: float,
    y_coeff: float,
) -> dict:
    """Evaluate total extra execution cost (bp of start NAV) at a given portfolio AUM."""
    perp_scale = aum_usd / base_nav
    sym_costs: dict[str, float] = {}
    tot_extra_usd = 0.0
    max_1h_pov = 0.0
    max_5m_pov = 0.0
    above_10pct_1h = 0
    exhausted_cnt = 0

    for row in traded.itertuples(index=False):
        q_perp = row.perp_notional_nav * perp_scale
        q_spot = row.spot_notional_nav * perp_scale
        book = books[row.perp_sym]
        if model_kind == "l2_sweep":
            lvls = book["bids"] if row.perp_side == "sell" else book["asks"]
            perp_bp, exh = walk_orderbook_slippage_bp(lvls, book["mid"], q_perp, row.perp_side)
            if exh:
                exhausted_cnt += 1
            exec_vol = row.qvol
        elif model_kind == "hist_1h":
            exec_vol = row.qvol
            perp_bp = sqrt_impact_bp(q_perp, exec_vol, row.vol_1h, book["half_spread_bp"], y_coeff)
        elif model_kind == "recent_1h":
            # Re-scale historical fill-bar volume by observed Nov–Dec 2026 / May–Nov 2026 median 1h ratio
            exec_vol = row.qvol * recent_scale_map.get(row.perp_sym, 1.0)
            perp_bp = sqrt_impact_bp(q_perp, exec_vol, row.vol_1h, book["half_spread_bp"], y_coeff)
        else:
            raise ValueError(f"Unknown model_kind: {model_kind}")

        pov_1h = q_perp / exec_vol if exec_vol > 0 else np.nan
        sh5 = share5_map.get(row.perp_sym, 1.0 / 12.0)
        if not np.isfinite(sh5) or sh5 <= 0.0:
            raise ValueError(f"Invalid 5m close share ({sh5}) for {row.perp_sym}")
        pov_5m = q_perp / (exec_vol * sh5) if exec_vol > 0 else np.nan
        if np.isfinite(pov_1h):
            if pov_1h > max_1h_pov:
                max_1h_pov = pov_1h
            if pov_1h > 0.10:
                above_10pct_1h += 1
        if np.isfinite(pov_5m) and pov_5m > max_5m_pov:
            max_5m_pov = pov_5m

        # Spot leg extra cost (equity MOC + crypto spot; crypto spot also pays half-spread)
        s_bp = spot_extra_bp if row.is_equity else (book["half_spread_bp"] + spot_extra_bp)
        order_extra_usd = (q_perp * perp_bp + q_spot * s_bp) / 10_000.0
        tot_extra_usd += order_extra_usd
        sym_costs[row.symbol] = sym_costs.get(row.symbol, 0.0) + order_extra_usd

    drag_bp = tot_extra_usd / aum_usd * 10_000.0
    top_sym = max(sym_costs, key=sym_costs.get) if sym_costs else ""
    top_share = (sym_costs[top_sym] / tot_extra_usd * 100.0) if tot_extra_usd > 0 else 0.0
    return {
        "extra_cost_bp_start_nav": drag_bp,
        "max_1h_pov_pct": max_1h_pov * 100.0,
        "max_5m_pov_pct": max_5m_pov * 100.0,
        "orders_above_10pct_1h_pov": above_10pct_1h,
        "book_exhausted_orders": exhausted_cnt,
        "top_cost_symbol": top_sym,
        "top_cost_share_pct": top_share,
    }


def _solve_target_aum(
    traded: pd.DataFrame,
    base_nav: float,
    target_drag_bp: float,
    model_kind: str,
    books: dict[str, dict],
    share5_map: dict[str, float],
    recent_scale_map: dict[str, float],
    spot_extra_bp: float,
    y_coeff: float,
) -> float:
    """Monotonic bisection for the portfolio AUM (USD) where extra cost equals `target_drag_bp`.

    Returns `np.nan` if the crossing lies outside `[1e4, 5e9]` USD rather than returning a boundary.
    """
    if not np.isfinite(target_drag_bp):
        return float("nan")
    lo, hi = 1e4, 5e9
    v_lo = _evaluate_aum(traded, base_nav, lo, model_kind, books, share5_map, recent_scale_map, spot_extra_bp, y_coeff)["extra_cost_bp_start_nav"]
    v_hi = _evaluate_aum(traded, base_nav, hi, model_kind, books, share5_map, recent_scale_map, spot_extra_bp, y_coeff)["extra_cost_bp_start_nav"]
    if not (np.isfinite(v_lo) and np.isfinite(v_hi)):
        raise ValueError("Non-finite execution cost encountered during breakeven AUM solve")
    if v_lo == target_drag_bp:
        return lo
    if v_hi == target_drag_bp:
        return hi
    if v_lo > target_drag_bp or v_hi < target_drag_bp:
        return float("nan")
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        val = _evaluate_aum(traded, base_nav, mid, model_kind, books, share5_map, recent_scale_map, spot_extra_bp, y_coeff)["extra_cost_bp_start_nav"]
        if not np.isfinite(val):
            raise ValueError("Non-finite execution cost encountered during bisection")
        if val < target_drag_bp:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def _attach_bars(df: pd.DataFrame, bar_stats: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Require exact realized bar match for every window fill; never silently substitute stale bars."""
    qvols, vols = [], []
    for row in df.itertuples(index=False):
        st = bar_stats[row.perp_sym]
        if row.bar_open_ts not in st.index:
            raise KeyError(f"Missing exact realized bar volume for {row.perp_sym} at {row.bar_open_ts}")
        qv = float(st.at[row.bar_open_ts, "qvol"])
        v1 = float(st.at[row.bar_open_ts, "vol_1h"])
        if not (np.isfinite(qv) and qv > 0.0 and np.isfinite(v1) and v1 > 0.0):
            raise ValueError(f"Invalid bar volume/vol for {row.perp_sym} at {row.bar_open_ts}")
        qvols.append(qv)
        vols.append(v1)
    out_df = df.copy()
    out_df["qvol"] = qvols
    out_df["vol_1h"] = vols
    return out_df


def run(directory: Path = OUT, cap_raw: Path = CAP_RAW) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    exec_audit = pd.read_csv(directory / "execution_audit.csv", parse_dates=["start_close", "end_close"]).set_index("strategy")
    session_nav = pd.read_csv(directory / "session_nav.csv", parse_dates=["close_ts"])
    captured_utc, books = _load_l2_snapshot(cap_raw / "l2_depth_snapshot.json")
    share_df = pd.read_csv(cap_raw / "close_hour_5m_share.csv").set_index("symbol")
    share5_map = share_df["med_5m_share"].to_dict()
    share15_map = share_df["med_15m_share"].to_dict()

    eq_syms = set(invested_equity_symbols())
    eq_perp_syms = {f"{s}USDT" for s in eq_syms}
    all_perp_syms = sorted(books.keys())
    bar_stats = _load_perp_bar_stats(all_perp_syms, eq_perp_syms)

    # Build VolOnly per-symbol liquidity profile
    vol_orders = pd.read_csv(directory / "volonly_usdt_orders.csv", parse_dates=["decision_ts", "fill_ts"])
    start_ts = exec_audit.loc["volonly", "start_close"]
    end_ts = exec_audit.loc["volonly", "end_close"]
    vol_base = float(
        session_nav.loc[
            session_nav.strategy.eq("volonly") & session_nav.collateral.eq("USDT") & session_nav.close_ts.eq(start_ts),
            "nav",
        ].iloc[0]
    )
    vol_traded = _window_orders(vol_orders, start_ts, end_ts)
    # Exact parity assertion with execution_audit.csv
    recon_turnover = float((vol_traded["spot_notional_nav"].sum() + vol_traded["perp_notional_nav"].sum()) / vol_base)
    np.testing.assert_allclose(
        recon_turnover,
        float(exec_audit.loc["volonly", "traded_notional_both_legs_per_start_nav"]),
        rtol=0.0,
        atol=1e-11,
    )

    vol_traded = _attach_bars(vol_traded, bar_stats)

    sym_rows = []
    for sym, sub in vol_traded.groupby("symbol"):
        psym = sub["perp_sym"].iloc[0]
        bk = books[psym]
        pov10 = (1e7 / vol_base) * sub["perp_notional_nav"] / sub["qvol"]
        w50, exh50 = walk_orderbook_slippage_bp(bk["bids"], bk["mid"], 5e4, "sell")
        w100, exh100 = walk_orderbook_slippage_bp(bk["bids"], bk["mid"], 1e5, "sell")
        w250, exh250 = walk_orderbook_slippage_bp(bk["bids"], bk["mid"], 2.5e5, "sell")
        sym_rows.append(
            {
                "symbol": sym,
                "perp_symbol": psym,
                "asset_class": "equity" if sym in eq_syms else "crypto",
                "window_fills": int(len(sub)),
                "window_both_legs_turnover_nav": float((sub["spot_notional_nav"].sum() + sub["perp_notional_nav"].sum()) / vol_base),
                "perp_order_med_pct_nav": float(sub["perp_notional_nav"].median() / vol_base * 100.0),
                "perp_order_p90_pct_nav": float(sub["perp_notional_nav"].quantile(0.90) / vol_base * 100.0),
                "perp_order_max_pct_nav": float(sub["perp_notional_nav"].max() / vol_base * 100.0),
                "hist_1h_qvol_med_musd": float(sub["qvol"].median() / 1e6),
                "hist_1h_qvol_p10_musd": float(sub["qvol"].quantile(0.10) / 1e6),
                "hist_1h_qvol_min_musd": float(sub["qvol"].min() / 1e6),
                "hist_1h_vol_med_pct": float(sub["vol_1h"].median() * 100.0),
                "pov_10m_1h_med_pct": float(pov10.median() * 100.0),
                "pov_10m_1h_p90_pct": float(pov10.quantile(0.90) * 100.0),
                "pov_10m_1h_max_pct": float(pov10.max() * 100.0),
                "recent_20d_1h_med_musd": float(share_df.at[psym, "med_1h_qvol_musd"]) if psym in share_df.index else np.nan,
                "recent_20d_5m_share": float(share5_map[psym]) if psym in share5_map else np.nan,
                "recent_20d_15m_share": float(share15_map[psym]) if psym in share15_map else np.nan,
                "l2_captured_utc": captured_utc,
                "l2_spread_bp": bk["spread_bp"],
                "l2_bid_5bp_kusd": bk["bid_5bp_usd"] / 1e3,
                "l2_bid_10bp_kusd": bk["bid_10bp_usd"] / 1e3,
                "l2_ask_5bp_kusd": bk["ask_5bp_usd"] / 1e3,
                "l2_ask_10bp_kusd": bk["ask_10bp_usd"] / 1e3,
                "l2_sell_50k_bp": w50,
                "l2_sell_100k_bp": w100,
                "l2_sell_250k_bp": w250,
                "l2_sell_any_exhausted": bool(exh50 or exh100 or exh250),
            }
        )
    sym_df = pd.DataFrame(sym_rows).sort_values("window_both_legs_turnover_nav", ascending=False)
    sym_df.to_csv(directory / "capacity_symbol_liquidity.csv", index=False)

    # Recent Nov–Dec 2026 vs May–Nov 2026 median 1h close volume scale ratio per equity perp
    recent_scale_map: dict[str, float] = {}
    for r in sym_df.itertuples(index=False):
        if np.isfinite(r.recent_20d_1h_med_musd) and r.hist_1h_qvol_med_musd > 0:
            recent_scale_map[r.perp_symbol] = float(r.recent_20d_1h_med_musd / r.hist_1h_qvol_med_musd)
        else:
            recent_scale_map[r.perp_symbol] = 1.0

    # Dimensionally consistent execution models (1h sqrt impact, recent-depth 1h sqrt impact, direct L2 sweep)
    model_specs = [
        ("Hist_1h_Sqrt_Y05_Spot0", "hist_1h", 0.5, 0.0),
        ("Hist_1h_Sqrt_Y07_Spot0", "hist_1h", 0.7, 0.0),
        ("Hist_1h_Sqrt_Y10_Spot0", "hist_1h", 1.0, 0.0),
        ("Hist_1h_Sqrt_Y07_Spot1bp", "hist_1h", 0.7, 1.0),
        ("Recent_NovDec_1h_Sqrt_Y07_Spot0", "recent_1h", 0.7, 0.0),
        ("Recent_NovDec_1h_Sqrt_Y05_Spot0", "recent_1h", 0.5, 0.0),
        ("Live_L2_OffHours_Sweep_Spot0", "l2_sweep", 0.0, 0.0),
        ("Live_L2_OffHours_Sweep_Spot1bp", "l2_sweep", 0.0, 1.0),
    ]
    aum_grid_musd = [0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0]

    curve_rows = []
    be_rows = []
    for strat in ("volonly", "fixed4"):
        ords = pd.read_csv(directory / f"{strat}_usdt_orders.csv", parse_dates=["decision_ts", "fill_ts"])
        st_ts = exec_audit.loc[strat, "start_close"]
        en_ts = exec_audit.loc[strat, "end_close"]
        base_n = float(
            session_nav.loc[
                session_nav.strategy.eq(strat) & session_nav.collateral.eq("USDT") & session_nav.close_ts.eq(st_ts),
                "nav",
            ].iloc[0]
        )
        tr_df = _attach_bars(_window_orders(ords, st_ts, en_ts), bar_stats)
        turn = float(exec_audit.loc[strat, "traded_notional_both_legs_per_start_nav"])
        prem_bp = float(exec_audit.loc[strat, "premium_over_passive_bp"])
        both_ret = float(exec_audit.loc[strat, "both_yield_return_pct"])
        recon_t = float((tr_df["spot_notional_nav"].sum() + tr_df["perp_notional_nav"].sum()) / base_n)
        np.testing.assert_allclose(recon_t, turn, rtol=0.0, atol=1e-11)

        for label, mkind, y_c, sp_bp in model_specs:
            if strat == "fixed4" and label not in (
                "Hist_1h_Sqrt_Y07_Spot0",
                "Recent_NovDec_1h_Sqrt_Y07_Spot0",
                "Live_L2_OffHours_Sweep_Spot0",
            ):
                continue
            for aum_m in aum_grid_musd:
                ev = _evaluate_aum(tr_df, base_n, aum_m * 1e6, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
                drag = ev["extra_cost_bp_start_nav"]
                curve_rows.append(
                    {
                        "strategy": strat,
                        "model": label,
                        "aum_musd": aum_m,
                        "extra_cost_bp_start_nav": drag,
                        "extra_cost_bp_per_traded_dollar": drag / turn,
                        "breakeven_bp_per_traded_dollar": prem_bp / turn,
                        "net_return_pct": both_ret - drag / 100.0,
                        "net_premium_vs_passive_bp": prem_bp - drag,
                        "max_1h_pov_pct": ev["max_1h_pov_pct"],
                        "max_5m_pov_pct": ev["max_5m_pov_pct"],
                        "orders_above_10pct_1h_pov": ev["orders_above_10pct_1h_pov"],
                        "book_exhausted_orders": ev["book_exhausted_orders"],
                        "top_cost_symbol": ev["top_cost_symbol"],
                        "top_cost_share_pct": ev["top_cost_share_pct"],
                    }
                )
            be_aum = _solve_target_aum(tr_df, base_n, prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
            half_aum = _solve_target_aum(tr_df, base_n, 0.5 * prem_bp, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
            ev1 = _evaluate_aum(tr_df, base_n, 1e6, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
            ev5 = _evaluate_aum(tr_df, base_n, 5e6, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
            ev10 = _evaluate_aum(tr_df, base_n, 10e6, mkind, books, share5_map, recent_scale_map, sp_bp, y_c)
            be_rows.append(
                {
                    "strategy": strat,
                    "model": label,
                    "spot_extra_bp": sp_bp,
                    "y_coeff": y_c,
                    "premium_over_passive_bp": prem_bp,
                    "breakeven_bp_per_dollar": prem_bp / turn,
                    "bp_per_dollar_at_1m": ev1["extra_cost_bp_start_nav"] / turn,
                    "bp_per_dollar_at_5m": ev5["extra_cost_bp_start_nav"] / turn,
                    "bp_per_dollar_at_10m": ev10["extra_cost_bp_start_nav"] / turn,
                    "net_premium_at_1m_bp": prem_bp - ev1["extra_cost_bp_start_nav"],
                    "net_premium_at_5m_bp": prem_bp - ev5["extra_cost_bp_start_nav"],
                    "net_premium_at_10m_bp": prem_bp - ev10["extra_cost_bp_start_nav"],
                    "half_alpha_aum_musd": half_aum / 1e6,
                    "breakeven_aum_musd": be_aum / 1e6,
                    "book_exhausted_at_10m": ev10["book_exhausted_orders"],
                    "top_cost_symbol_at_10m": ev10["top_cost_symbol"],
                    "top_cost_share_at_10m_pct": ev10["top_cost_share_pct"],
                }
            )

    curve_df = pd.DataFrame(curve_rows)
    be_df = pd.DataFrame(be_rows)
    curve_df.to_csv(directory / "capacity_aum_curve.csv", index=False)
    be_df.to_csv(directory / "capacity_breakeven_summary.csv", index=False)
    return sym_df, curve_df, be_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=OUT)
    parser.add_argument("--cap-raw", type=Path, default=CAP_RAW)
    args = parser.parse_args()
    sym_df, _, be_df = run(args.directory, args.cap_raw)
    print("=== SYMBOL LIQUIDITY SUMMARY (TOP 15) ===")
    print(
        sym_df[
            [
                "symbol",
                "window_both_legs_turnover_nav",
                "hist_1h_qvol_med_musd",
                "recent_20d_1h_med_musd",
                "pov_10m_1h_p90_pct",
                "l2_spread_bp",
                "l2_bid_10bp_kusd",
                "l2_sell_100k_bp",
            ]
        ].to_string(index=False)
    )
    print("\n=== AUM CAPACITY & BREAKEVEN SUMMARY ===")
    print(
        be_df[
            [
                "strategy",
                "model",
                "bp_per_dollar_at_1m",
                "bp_per_dollar_at_5m",
                "bp_per_dollar_at_10m",
                "half_alpha_aum_musd",
                "breakeven_aum_musd",
                "top_cost_symbol_at_10m",
                "top_cost_share_at_10m_pct",
            ]
        ].to_string(index=False)
    )
