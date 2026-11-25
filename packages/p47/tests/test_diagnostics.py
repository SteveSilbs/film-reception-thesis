import pandas as pd

from dmc_thesis.diagnostics import missingness_by_group, missingness_drift_summary


def test_missingness_by_group_and_drift_summary():
    df = pd.DataFrame({
        "era": [1970, 1970, 2020, 2020],
        "x": [1, None, None, None],
        "y": [1, 2, 3, None],
    })
    long = missingness_by_group(df, group_col="era", fields=["x", "y"])
    x = long.loc[long["field"] == "x"].sort_values("era")
    assert x["missing_pct"].tolist() == [50.0, 100.0]

    drift = missingness_drift_summary(long, group_col="era").set_index("field")
    assert drift.loc["x", "missingness_range_pp"] == 50.0
    assert drift.loc["x", "latest_minus_earliest_pp"] == 50.0
