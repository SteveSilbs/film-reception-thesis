from __future__ import annotations

import pandas as pd


def missingness_by_group(
    df: pd.DataFrame,
    *,
    group_col: str,
    fields: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Return long-form missingness counts/percentages for fields within groups."""
    records: list[dict] = []
    for group_value, group in df.groupby(group_col, dropna=False, observed=False):
        n = len(group)
        for field in fields:
            missing_n = int(group[field].isna().sum())
            records.append({
                group_col: group_value,
                "field": field,
                "group_n": n,
                "missing_n": missing_n,
                "available_n": n - missing_n,
                "missing_pct": 100 * missing_n / n if n else float("nan"),
            })
    return pd.DataFrame.from_records(records)


def missingness_drift_summary(
    missingness_long: pd.DataFrame,
    *,
    group_col: str,
) -> pd.DataFrame:
    """Summarize the cross-group range in missingness for each field."""
    required = {group_col, "field", "missing_pct"}
    missing = required - set(missingness_long.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    rows = []
    for field, group in missingness_long.groupby("field", observed=False):
        ordered = group.sort_values(group_col)
        min_row = group.loc[group["missing_pct"].idxmin()]
        max_row = group.loc[group["missing_pct"].idxmax()]
        rows.append({
            "field": field,
            "min_missing_pct": float(min_row["missing_pct"]),
            "min_missing_group": min_row[group_col],
            "max_missing_pct": float(max_row["missing_pct"]),
            "max_missing_group": max_row[group_col],
            "missingness_range_pp": float(max_row["missing_pct"] - min_row["missing_pct"]),
            "earliest_group": ordered.iloc[0][group_col],
            "earliest_missing_pct": float(ordered.iloc[0]["missing_pct"]),
            "latest_group": ordered.iloc[-1][group_col],
            "latest_missing_pct": float(ordered.iloc[-1]["missing_pct"]),
            "latest_minus_earliest_pp": float(ordered.iloc[-1]["missing_pct"] - ordered.iloc[0]["missing_pct"]),
        })
    return pd.DataFrame(rows).sort_values("missingness_range_pp", ascending=False).reset_index(drop=True)
