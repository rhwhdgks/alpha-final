"""Targeted unit, causality, accounting, and feasibility tests for M3, M1, M4, and M2."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from finda_perp.experiments.collateral_rails_comparison import (
    apply_signed_annual_spread,
    build_aave_horizon_cap_audit_table,
    build_account_size_eligibility_table,
)
from finda_perp.experiments.collateral_rails_protocol import (
    breakeven_default_probability,
    min_aum_for_fixed_fee,
)
from finda_perp.experiments.optimal_buffer_protocol import (
    DYNAMIC_BUFFER_SPEC,
    build_extended_fedwire_series,
    compute_causal_dynamic_buffer,
    compute_fedwire_forward_closure_hours,
    count_shortfall_episodes,
    expected_shortfall_daily,
    usyc_uniform_accrual_hourly,
)
from finda_perp.experiments.regime_switching_protocol import (
    FROZEN_REGIME_SPEC,
    MetaState,
    PROSPECTIVE_ONLY,
    evaluate_daily_regime_states,
)
from finda_perp.strategies.common_capital import simulate_common_capital


def _make_synthetic_panel(index: pd.DatetimeIndex, price: float = 100.0) -> pd.DataFrame:
    n = len(index)
    t = np.arange(n, dtype=float)
    p = price * (1.0 + 0.002 * np.sin(t / 12.0))
    return pd.DataFrame(
        {
            "spot": p,
            "perp": p * 1.0005,
            "mark": p * 1.0002,
            "spot_value": p,
            "perp_value": p * 1.0005,
            "mark_open": p * 1.0001,
            "mark_high": p * 1.002,
            "spot_fee": np.full(n, 0.0002),
            "perp_fee": np.full(n, 0.0002),
            "leverage": np.full(n, 3.0),
            "mmr": np.full(n, 0.005),
            "enter": np.array([i == 5 for i in range(n)], dtype=bool),
            "exit": np.array([i == n - 10 for i in range(n)], dtype=bool),
            "trade": np.ones(n, dtype=bool),
            "rebalance": np.array([i % 24 == 0 for i in range(n)], dtype=bool),
            "funding_cash_per_short_unit": np.where(np.arange(n) % 8 == 0, 0.0002 * p, 0.0),
            "dividend_per_unit": np.zeros(n),
            "rf_h": np.full(n, 0.04 / 8760.0),
        },
        index=index,
    )


def test_dynamic_buffer_strict_causality_and_bounds():
    idx = pd.date_range("2025-07-01 00:00:00+00:00", periods=24 * 14, freq="h")
    rng = np.random.default_rng(7)
    base_rets = rng.normal(0.0, 0.006, size=(len(idx), 2))
    mc = pd.DataFrame(100.0 * np.exp(np.cumsum(base_rets, axis=0)), index=idx, columns=["BTC", "ETH"])
    wire_ext = build_extended_fedwire_series(idx, pad_days=7)

    buf_orig = compute_causal_dynamic_buffer(mc, wire_ext, idx, DYNAMIC_BUFFER_SPEC)
    assert (buf_orig >= DYNAMIC_BUFFER_SPEC.b_min - 1e-12).all()
    assert (buf_orig <= DYNAMIC_BUFFER_SPEC.b_max + 1e-12).all()

    # Mutate bar `cut` itself (1.8x jump at cut!) and all later bars; `buf[:cut+1]` must be bit-identical
    cut = 24 * 8 + 10
    mc_mut = mc.copy()
    mc_mut.iloc[cut:] = mc_mut.iloc[cut:] * np.linspace(1.8, 4.5, len(idx) - cut)[:, None]
    buf_mut = compute_causal_dynamic_buffer(mc_mut, wire_ext, idx, DYNAMIC_BUFFER_SPEC)

    np.testing.assert_array_equal(buf_orig.iloc[: cut + 1].to_numpy(), buf_mut.iloc[: cut + 1].to_numpy())
    # Bar `cut + 1` (first bar after the jump) sees the volatility spike
    assert not np.allclose(buf_orig.iloc[cut + 1 :].to_numpy(), buf_mut.iloc[cut + 1 :].to_numpy())


def test_fedwire_forward_closure_steps_up_before_weekend_and_handles_boundary():
    # End on Saturday 2026-10-31 23:00 UTC to verify padded Fedwire calendar captures full weekend closure
    idx = pd.date_range("2026-10-29 00:00:00+00:00", "2026-10-31 23:00:00+00:00", freq="h")
    wire_ext = build_extended_fedwire_series(idx, pad_days=7)
    tau = compute_fedwire_forward_closure_hours(idx, wire_ext, min_horizon_hours=2.0)

    # Friday 2026-10-30 18:00 EDT = 22:00 UTC (last open hour before DST fall-back 51h weekend closure!)
    fri_last_open = pd.Timestamp("2026-10-30 22:00:00+00:00")
    assert bool(wire_ext.loc[fri_last_open]) is True
    assert bool(wire_ext.loc[fri_last_open + pd.Timedelta(hours=1)]) is False
    assert tau.loc[fri_last_open] == 51.0  # full DST weekend, not truncated 25h

    thu_open = pd.Timestamp("2026-10-29 15:00:00+00:00")
    assert tau.loc[thu_open] == 2.0


def test_usyc_uniform_accrual_preserves_total_return_and_signed_spread_is_exact():
    clock = pd.date_range("2025-07-25 00:00:00+00:00", "2025-07-29 23:00:00+00:00", freq="h")
    rep = pd.DataFrame(
        {
            "published": pd.to_datetime(
                [
                    "2025-07-24 12:00:00+00:00",
                    "2025-07-25 12:00:00+00:00",
                    "2025-07-28 12:00:00+00:00",  # 72h weekend interval with 3bp jump
                    "2025-07-29 12:00:00+00:00",
                ],
                utc=True,
            ),
            "return_rate": [0.0, 0.0001, 0.0003, 0.0001],
        }
    )
    uni = usyc_uniform_accrual_hourly(rep, clock)
    # Compounded weekend segment (Fri 13:00 .. Mon 12:00 inclusive = 72h) must equal exact 3bp
    wknd_cum = float((1.0 + uni.loc["2025-07-25 13:00:00+00:00":"2025-07-28 12:00:00+00:00"]).prod() - 1.0)
    assert wknd_cum == pytest.approx(0.0003, abs=1e-12)
    # Saturday hours must accrue positive proportional yield (no zero-weekend artifact)
    assert float(uni.loc["2025-07-26 12:00:00+00:00"]) > 0.0

    # Signed negative spread (-100bp) on continuous hourly rate must reduce annualized yield by ~100bp
    const_4pct_h = pd.Series(np.expm1(np.log1p(0.04) / 8760.0), index=clock)
    adj_m100 = apply_signed_annual_spread(const_4pct_h, -100.0)
    ann_eff = float(np.expm1(np.log1p(adj_m100.iloc[0]) * 8760.0))
    assert ann_eff == pytest.approx(0.03, abs=1e-9)
    # Large negative spread (-600bp on 4%) floors cleanly at 0%
    adj_floor = apply_signed_annual_spread(const_4pct_h, -600.0)
    assert float(adj_floor.iloc[0]) == 0.0


def test_common_capital_constant_buffer_series_bit_identical_and_dynamic_changes_cash():
    idx = pd.date_range("2025-07-10 00:00:00+00:00", periods=120, freq="h")
    panels = {"BTCUSDT": _make_synthetic_panel(idx, 100.0)}
    token_h = pd.Series(0.04 / 8760.0, index=idx)
    wire = build_extended_fedwire_series(idx, pad_days=2).reindex(idx)

    bk_scalar, ord_scalar = simulate_common_capital(
        panels, set(), token_h, wire, buffer=0.05, cap=0.25, margin_haircut=0.02, margin_yield_on=True
    )
    buf_const = pd.Series(0.05, index=idx, dtype=float)
    bk_series, ord_series = simulate_common_capital(
        panels,
        set(),
        token_h,
        wire,
        buffer=0.02,  # ignored when buffer_series is provided
        buffer_series=buf_const,
        cap=0.25,
        margin_haircut=0.02,
        margin_yield_on=True,
    )
    pd.testing.assert_frame_equal(bk_scalar, bk_series)
    pd.testing.assert_frame_equal(ord_scalar, ord_series)
    assert "cash_accrual_base" in bk_series.columns

    # Varying buffer series must actually move cash allocation on open Fedwire hours
    buf_var = pd.Series(np.where(np.arange(len(idx)) < 48, 0.02, 0.10), index=idx, dtype=float)
    bk_var, _ = simulate_common_capital(
        panels, set(), token_h, wire, buffer_series=buf_var, cap=0.25, margin_haircut=0.02, margin_yield_on=True
    )
    assert float((bk_var["cash"] / bk_var["nav"]).iloc[10]) == pytest.approx(0.02, abs=1e-4)
    assert float((bk_var["cash"] / bk_var["nav"]).iloc[-1]) == pytest.approx(0.10, abs=1e-4)


def test_common_capital_invalid_buffer_series_raises():
    idx = pd.date_range("2025-07-10 00:00:00+00:00", periods=24, freq="h")
    panels = {"BTCUSDT": _make_synthetic_panel(idx, 100.0)}
    token_h = pd.Series(0.0, index=idx)
    wire = pd.Series(True, index=idx)

    with pytest.raises(ValueError, match="Misaligned"):
        simulate_common_capital(panels, set(), token_h, wire, buffer_series=pd.Series(0.05, index=idx[:-1]))
    with pytest.raises(ValueError, match="Invalid buffer_series"):
        simulate_common_capital(panels, set(), token_h, wire, buffer_series=pd.Series(1.0, index=idx))
    with pytest.raises(ValueError, match="Invalid buffer_series"):
        simulate_common_capital(panels, set(), token_h, wire, buffer_series=pd.Series(-0.01, index=idx))


def test_shortfall_episodes_and_fixed_tail_mass_expected_shortfall():
    idx = pd.date_range("2025-07-10 00:00:00+00:00", periods=48, freq="h")
    sf = pd.Series(0.0, index=idx)
    sf.iloc[2:5] = 0.01
    sf.iloc[26:28] = 0.02
    n_ep, n_days = count_shortfall_episodes(sf)
    assert n_ep == 2
    assert n_days == 2

    # 40 days including day-1 return from initial NAV=1.0 (-10% on day 1, rest 0%)
    days = pd.date_range("2025-01-01 23:00:00+00:00", periods=40, freq="D")
    daily_rets = np.zeros(40)
    daily_rets[0] = -0.10
    nav = pd.Series(np.cumprod(1.0 + daily_rets), index=days)
    # 2.5% of 40 days = 1.0 exact day -> -10%
    assert expected_shortfall_daily(nav, alpha=0.975) == pytest.approx(-10.0, abs=1e-9)

    # Tie-handling check: 40 identical days of 0% except 1 day of -8% -> ES(97.5%) = -8% even with 39 ties at 0%
    daily_rets2 = np.zeros(40)
    daily_rets2[5] = -0.08
    nav2 = pd.Series(np.cumprod(1.0 + daily_rets2), index=days)
    assert expected_shortfall_daily(nav2, alpha=0.975) == pytest.approx(-8.0, abs=1e-9)


def test_breakeven_default_probability_and_eligibility():
    res = breakeven_default_probability(delta_r=0.01, lgd_native=0.60, lgd_oes=0.10, r_oes=0.04)
    assert res["status"] == "interior"
    assert res["p_star_lin"] == pytest.approx(0.02, abs=1e-12)
    p = float(res["p_star_exact"])
    lhs = (1.0 - p) * (1.0 + 0.05) + p * (1.0 - 0.60)
    rhs = (1.0 - p) * (1.0 + 0.04) + p * (1.0 - 0.10)
    assert lhs == pytest.approx(rhs, abs=1e-12)
    assert float(res["lambda_star_exact"]) == pytest.approx(-np.log(1.0 - p), abs=1e-12)

    # Higher residual OES loss L_O increases p*
    res_lo0 = breakeven_default_probability(delta_r=0.01, lgd_native=0.60, lgd_oes=0.00, r_oes=0.04)
    assert float(res["p_star_exact"]) > float(res_lo0["p_star_exact"])

    # Non-positive spread -> oes_dominates; boundary p_lin >= 1 -> inf linear hazard
    res_neg = breakeven_default_probability(-0.005, 0.80, 0.10)
    assert res_neg["status"] == "oes_dominates"
    assert float(res_neg["p_star_exact"]) == 0.0
    res_bnd = breakeven_default_probability(0.90, 0.60, 0.10)
    assert res_bnd["status"] == "boundary_lin_p_ge_1"
    assert np.isinf(float(res_bnd["lambda_star_lin"]))

    with pytest.raises(ValueError):
        breakeven_default_probability(float("nan"), 0.80, 0.10)
    with pytest.raises(ValueError):
        breakeven_default_probability(0.01, 0.20, 0.20)
    with pytest.raises(ValueError):
        min_aum_for_fixed_fee(float("inf"), 25.0)

    assert min_aum_for_fixed_fee(25_000.0, 25.0) == pytest.approx(10_000_000.0)

    elig = build_account_size_eligibility_table()
    row_100k_usyc = elig[(elig["account_size_usd"] == 100_000) & (elig["rail_id"] == "USYC_OES")].iloc[0]
    assert bool(row_100k_usyc["meets_direct_min_0pct_buf"]) is True
    assert bool(row_100k_usyc["meets_direct_min_5pct_buf"]) is False
    assert bool(row_100k_usyc["meets_typical_oes_min"]) is False

    row_2m_buidl = elig[(elig["account_size_usd"] == 2_000_000) & (elig["rail_id"] == "BUIDL_OES")].iloc[0]
    row_10m_buidl = elig[(elig["account_size_usd"] == 10_000_000) & (elig["rail_id"] == "BUIDL_OES")].iloc[0]
    assert bool(row_2m_buidl["meets_direct_min_0pct_buf"]) is False
    assert bool(row_10m_buidl["meets_direct_min_5pct_buf"]) is True


def test_aave_horizon_cap_audit():
    df = build_aave_horizon_cap_audit_table()
    r10m_3x = df[(df["initial_nav_usd"] == 10_000_000.0) & (df["loop_leverage_x"] == 3.0)].iloc[0]
    assert r10m_3x["launch_cap_date"] == "2025-09-12"
    assert r10m_3x["ltv_update_date"] == "2025-12-12"
    assert r10m_3x["required_usyc_supply_usd"] == pytest.approx(30_000_000.0)
    assert bool(r10m_3x["within_2025_12_12_ltv_88pct"]) is True
    assert bool(r10m_3x["within_launch_cap_100pct"]) is False
    assert r10m_3x["max_nav_at_100pct_launch_cap_usd"] == pytest.approx(11_300_000.0 / 3.0, abs=0.05)

    r1m_3x = df[(df["initial_nav_usd"] == 1_000_000.0) & (df["loop_leverage_x"] == 3.0)].iloc[0]
    assert bool(r1m_3x["within_launch_cap_50pct"]) is True
    assert bool(r1m_3x["within_launch_cap_25pct"]) is False


def test_m2_regime_switching_protocol_causality_and_no_disarm_while_open():
    assert PROSPECTIVE_ONLY is True
    idx = pd.date_range("2026-12-24", periods=90, freq="D", tz="UTC")
    f = pd.Series(np.where(np.arange(90) < 50, 0.12, 0.00), index=idx)
    y = pd.Series(0.04, index=idx)
    fw = pd.Series(idx.weekday < 5, index=idx)
    open_pos = pd.Series(False, index=idx)

    res = evaluate_daily_regime_states(f, y, fw, open_pos, FROZEN_REGIME_SPEC)
    assert res.iloc[0]["state"] == MetaState.PASSIVE_USYC.value
    assert bool(res.iloc[0]["oes_custody_active"]) is False
    assert float(res.iloc[0]["oes_custody_fee_bp_day"]) == 0.0
    assert (res["state"] == MetaState.WAITING_OES.value).any()
    assert res.iloc[-1]["state"] == MetaState.PASSIVE_USYC.value

    # Causality check: mutating day 45+ funding AND open_pos cannot change outputs on days 0..45
    f_mut = f.copy()
    f_mut.iloc[45:] = -0.50
    open_mut = open_pos.copy()
    open_mut.iloc[45:] = True
    res_mut = evaluate_daily_regime_states(f_mut, y, fw, open_mut, FROZEN_REGIME_SPEC)
    pd.testing.assert_frame_equal(res.iloc[:46], res_mut.iloc[:46])

    # Non-contiguous calendar must raise
    with pytest.raises(ValueError, match="contiguous"):
        evaluate_daily_regime_states(f.drop(idx[10]), y.drop(idx[10]), fw.drop(idx[10]))

    # Never disarm OES while prior-day snapshot shows an active carry position
    open_hold = pd.Series(np.arange(90) >= 40, index=idx)
    res_hold = evaluate_daily_regime_states(f, y, fw, open_hold, FROZEN_REGIME_SPEC)
    assert res_hold.iloc[-1]["state"] == MetaState.ACTIVE_OU_CARRY.value
    assert bool(res_hold.iloc[-1]["oes_custody_active"]) is True
    assert float(res_hold.iloc[-1]["oes_custody_fee_bp_day"]) > 0.0
