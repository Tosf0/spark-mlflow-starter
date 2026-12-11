"""Milestone 1 tests: leak-free rolling features and the Feast feature view definition."""

from __future__ import annotations

import importlib
from datetime import timedelta

import pandas as pd
import pytest

from feature_repo.features import (
    FEATURE_VIEW_NAME,
    OFFLINE_FEATURES_URI,
    emp_id,
    employee_churn_features,
    employee_churn_source,
)
from src.common.rolling_features import (
    CREATED_TIMESTAMP,
    FEATURE_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    add_rolling_features,
    select_feature_table,
)

N_DAYS = 40


@pytest.fixture(scope="module")
def spark():
    from src.common.spark_session import get_spark_session

    session = get_spark_session("test-rolling-features", master="local[1]", shuffle_partitions=1)
    yield session
    session.stop()


def _raw_frame(daily_hours: list[float], emp: str = "EMP_0001") -> pd.DataFrame:
    """One employee, one row per consecutive day, with every column of the raw T0 schema."""
    days = pd.date_range("2026-01-01", periods=len(daily_hours), freq="D", tz="UTC")
    return pd.DataFrame(
        {
            "emp_id": emp,
            "event_timestamp": days,
            "department": "Data",
            "seniority_level": "Mid",
            "work_mode": "Hybrid",
            "hourly_rate_eur": 50.0,
            "compa_ratio": 1.0,
            "tenure_years": 2.0,
            "months_since_promotion": 12.0,
            "distance_km": 10.0,
            "daily_hours": daily_hours,
            "is_weekend_work": [1 if d.dayofweek >= 5 else 0 for d in days],
            "billable_ratio": [0.5] * len(daily_hours),
            "enps_score": 6.0,
            "work_life_balance": 3.0,
            "compensation_fairness": 3.0,
            "manager_support": 3.0,
            "career_growth": 3.0,
            "churned_within_30d": 0,
        }
    )


def _features(spark, frame: pd.DataFrame) -> pd.DataFrame:
    sdf = spark.createDataFrame(frame)
    out = add_rolling_features(sdf).toPandas()
    return out.sort_values("event_timestamp").reset_index(drop=True)


def test_rolling_windows_match_manual_pandas_computation(spark) -> None:
    hours = [float((i * 7) % 13) for i in range(N_DAYS)]  # 0..12, includes days > 9.0
    raw = _raw_frame(hours)
    got = _features(spark, raw)

    s = pd.Series(hours)
    overtime = (s > 9.0).astype(int)
    expected = pd.DataFrame(
        {
            "avg_daily_hours_7d": s.rolling(7, min_periods=1).mean(),
            "avg_daily_hours_30d": s.rolling(30, min_periods=1).mean(),
            "overtime_days_7d": overtime.rolling(7, min_periods=1).sum(),
            "weekend_work_days_30d": raw["is_weekend_work"].rolling(30, min_periods=1).sum(),
            "avg_billable_ratio_30d": raw["billable_ratio"].rolling(30, min_periods=1).mean(),
        }
    )
    for col in ROLLING_FEATURE_COLUMNS:
        assert got[col].astype(float).tolist() == pytest.approx(expected[col].tolist()), col


def test_first_rows_use_a_shorter_window_instead_of_borrowing_future_days(spark) -> None:
    got = _features(spark, _raw_frame([10.0, 2.0, 4.0, 6.0] + [0.0] * 10))
    assert got.loc[0, "avg_daily_hours_7d"] == pytest.approx(10.0)  # only "today" exists
    assert got.loc[1, "avg_daily_hours_7d"] == pytest.approx(6.0)  # mean(10, 2)
    assert got.loc[0, "overtime_days_7d"] == 1


def test_features_never_depend_on_future_rows(spark) -> None:
    """Changing the last 10 days must not change any feature computed for the first 30."""
    base = [8.0] * N_DAYS
    changed = base[:30] + [12.5] * 10
    a = _features(spark, _raw_frame(base)).iloc[:30]
    b = _features(spark, _raw_frame(changed)).iloc[:30]
    pd.testing.assert_frame_equal(a[ROLLING_FEATURE_COLUMNS], b[ROLLING_FEATURE_COLUMNS])


def test_windows_are_computed_per_employee(spark) -> None:
    frame = pd.concat([_raw_frame([2.0] * 10, "EMP_A"), _raw_frame([12.0] * 10, "EMP_B")])
    out = _features(spark, frame)
    by_emp = out.groupby("emp_id")["avg_daily_hours_7d"].last()
    assert by_emp["EMP_A"] == pytest.approx(2.0)
    assert by_emp["EMP_B"] == pytest.approx(12.0)


def test_feature_table_has_feast_columns_and_no_label(spark) -> None:
    sdf = add_rolling_features(spark.createDataFrame(_raw_frame([8.0] * 12)))
    table = select_feature_table(sdf)
    assert table.columns == ["emp_id", "event_timestamp", CREATED_TIMESTAMP, *FEATURE_COLUMNS]
    assert "churned_within_30d" not in table.columns
    assert table.filter(table[CREATED_TIMESTAMP].isNull()).count() == 0


def test_feast_definitions_match_the_feature_table() -> None:
    assert emp_id.name == "emp_id"
    assert emp_id.join_key == "emp_id"

    assert employee_churn_features.name == FEATURE_VIEW_NAME == "employee_churn_features"
    assert employee_churn_features.online is True
    assert employee_churn_features.ttl >= timedelta(days=180)  # must span the whole T0 window
    assert {f.name for f in employee_churn_features.features} == set(FEATURE_COLUMNS)

    assert employee_churn_source.path == OFFLINE_FEATURES_URI
    assert employee_churn_source.timestamp_field == "event_timestamp"
    assert employee_churn_source.created_timestamp_column == CREATED_TIMESTAMP
    assert employee_churn_source.file_options.s3_endpoint_override


def test_build_features_module_exposes_cli() -> None:
    module = importlib.import_module("src.01_build_features")
    assert callable(module.run)
    assert module._to_s3a("s3://feast-offline/x.parquet") == "s3a://feast-offline/x.parquet"
    assert module._to_s3("s3a://feast-offline/x.parquet") == "s3://feast-offline/x.parquet"
