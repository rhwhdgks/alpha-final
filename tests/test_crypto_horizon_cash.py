"""The optional crypto cash reserve is funded alongside the two carry legs."""
import numpy as np
import pandas as pd

from finda_perp.strategies.arb_replication import FEE_TIERS
from finda_perp.strategies.carry_sim import CollateralSpec, simulate_carry_p0_fixed


def _book(start, hours):
    grid = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame(dict(
        time=grid, S_open=100., S_close=100., F_open=101., F_close=101.,
        M_open=101., M_high=101., dtb3=0., fr=0., has_funding=False,
    ))


def test_costed_entry_and_rebalance_fund_short_notional_reserve():
    book = _book("2026-05-18 13:00", 6)
    _, curve = simulate_carry_p0_fixed(
        book, leverage=4, tier="low", rebal_hours=2,
        reserve_per_notional=np.array([0.5, np.nan, .1, .8, .2, 0]),
    )
    assert curve.loc[1, "short_qty"] == 0
    assert curve.loc[1, "ex_cash_bal"] == 0
    spot_fee, perp_fee = FEE_TIERS["low"]
    unit_fee = 100 * spot_fee + 101 * perp_fee
    q = 1 / (100 + 101 / 4 + 101 * .1 + unit_fee)
    np.testing.assert_allclose(curve.loc[[2, 3], "short_qty"], q)
    np.testing.assert_allclose(curve.loc[[2, 3], "ex_cash_bal"], q * 101 * .1)
    wealth = curve.loc[3, "nav"]
    q2 = (wealth - unit_fee * q) / (100 + 101 / 4 + .2 * 101 - unit_fee)
    np.testing.assert_allclose(curve.loc[4, "short_qty"], q2)
    np.testing.assert_allclose(curve.loc[4, "ex_cash_bal"], q2 * 101 * .2)
    np.testing.assert_allclose(curve.loc[4, "nav"], wealth - unit_fee * (q - q2))


def test_closed_fedwire_only_uses_funded_exchange_reserve():
    book = _book("2026-05-22 21:00", 6)  # Friday; Fedwire closes 23:00 UTC.
    # Put the paired position on before closure at 22:00 UTC, then shock the
    # existing short when replenishment is blocked. Excess external cash
    # from scaling the trade cannot pay the shortfall.
    book.loc[2:, ["F_open", "F_close", "M_open", "M_high"]] = 109.
    spec = CollateralSpec("Fedwire", "zero", "zero", fedwire_rebal_delay=True)
    _, curve = simulate_carry_p0_fixed(
        book, leverage=4, tier="zero", spec=spec, rebal_hours=1,
        reserve_per_notional=np.array([np.nan, .01, .9, .9, .9, .9]),
        deployment_scale=np.full(len(book), .5),
    )
    assert curve.loc[1, "ex_cash_bal"] > 0
    assert curve.loc[2, "ex_cash_bal"] == 0
    assert curve.loc[2, "shortfall_amount"] > 0
    np.testing.assert_allclose(curve.loc[2, "short_qty"], curve.loc[1, "short_qty"])
    np.testing.assert_allclose(curve.loc[2, "idle_bal"], curve.loc[1, "idle_bal"])


def test_missing_forecast_allows_reductions_and_retains_cash_and_margin_per_unit():
    book = _book("2026-05-18 13:00", 5)
    _, curve = simulate_carry_p0_fixed(
        book, leverage=4, tier="zero", rebal_hours=1,
        reserve_per_notional=np.array([0., .1, np.nan, np.nan, np.nan]),
        deployment_scale=np.array([1., .5, 1., 1., 1.]),
    )
    assert 0 < curve.loc[2, "short_qty"] < curve.loc[1, "short_qty"]
    assert curve.loc[3, "short_qty"] == curve.loc[2, "short_qty"]
    np.testing.assert_allclose(curve.loc[1:3, "ex_cash_bal"], curve.loc[1, "ex_cash_bal"])
    np.testing.assert_allclose(curve.loc[1:3, "margin_bal"] / curve.loc[1:3, "short_qty"], 101. / 4)


def test_archive_repair_only_replaces_missing_fields_and_never_mutates_cached_panel(monkeypatch, tmp_path):
    from zipfile import ZipFile
    from finda_perp.experiments import crypto_carry_overlay as study

    grid = pd.date_range("2026-06-29", periods=2, freq="h", tz="UTC")
    raw = pd.DataFrame(dict(time=grid, M_open=[98., 99.], M_high=[104., np.nan],
                            M_low=[90., 92.], M_close=[99., 100.], mark_missing=[False, True]))
    stamp = grid[1].value // 1_000_000
    relative = "daily/markPriceKlines/BTCUSDT/1h/BTCUSDT-1h-2026-06-29.zip"
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    with ZipFile(path, "w") as archive:
        archive.writestr("mark.csv", f"{stamp},100,102,95,101,0,{stamp + 3599999},0\n")
    monkeypatch.setattr(study, "CACHE", tmp_path)
    fixed, receipts = study._repair_missing_study_marks(raw, "BTCUSDT", grid[0], grid[-1])
    assert pd.isna(raw.loc[1, "M_high"])
    assert fixed.loc[1, ["M_open","M_high","M_low","M_close"]].tolist() == [99., 102., 92., 100.]
    assert not fixed.loc[1, "mark_missing"]
    assert receipts[0]["restored_bars_utc"] == [str(grid[1])]
