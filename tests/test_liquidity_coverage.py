import numpy as np
import pandas as pd

from finda_perp.experiments.carry_liquidity_coverage import evaluate_symbol


def test_cash_coverage_uses_prior_inventory_and_excludes_arrival_bar():
    t = pd.Timestamp("2026-07-07 19:00Z")
    idx = pd.date_range(end=t + pd.Timedelta(hours=24), periods=510, freq="h")
    marks = pd.DataFrame({"M_close": 100.0, "M_high": 100.0}, index=idx)
    marks.loc[t + pd.Timedelta(hours=24), "M_high"] = 500.0
    qty = pd.Series(0.0, index=idx)
    qty.loc[t - pd.Timedelta(hours=1)] = 1.0

    def run():
        return evaluate_symbol(qty, marks, [t], [24], "TEST", "equity")[0]

    assert run()["exceeded"] == 0
    marks.loc[t, ["M_close", "M_high"]] = [200.0, 201.0]
    event = run()
    assert event["budget_rate"] == 0 and event["exceeded"] == 1
    assert np.isclose(event["adverse_rate"], 1.01)
    marks.loc[t, "M_high"] = np.nan
    assert run()["status"] == "missing_high"
