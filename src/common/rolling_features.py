"""Leak-free rolling behavioral features shared by training (M1) and batch inference (M3).

The raw splits contain exactly one row per ``(emp_id, event_timestamp)`` day, so a row-based
window is a calendar-day window. Every window ends at the *current* row (``0``) and never looks
forward, which is what keeps the features free of future leakage:

* 7-day window  -> ``rowsBetween(-6, 0)``  (the 6 previous days + today)
* 30-day window -> ``rowsBetween(-29, 0)`` (the 29 previous days + today)

For the first days of an employee's history the window is simply shorter (``avg`` over the rows
that exist), so no value is ever borrowed from the future.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ENTITY_KEY = "emp_id"
EVENT_TIMESTAMP = "event_timestamp"
CREATED_TIMESTAMP = "created_timestamp"

OVERTIME_THRESHOLD_HOURS = 9.0
WINDOW_7D_ROWS = 7
WINDOW_30D_ROWS = 30

# Rolling behavioral features computed by `add_rolling_features`.
ROLLING_FEATURE_COLUMNS: list[str] = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

# Profile & survey attributes passed through unchanged from the raw split.
PASSTHROUGH_FEATURE_COLUMNS: list[str] = [
    "department",
    "seniority_level",
    "work_mode",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

FEATURE_COLUMNS: list[str] = PASSTHROUGH_FEATURE_COLUMNS + ROLLING_FEATURE_COLUMNS


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append the 7d / 30d rolling behavioral features, computed per employee in time order."""
    ordered = Window.partitionBy(ENTITY_KEY).orderBy(EVENT_TIMESTAMP)
    w7 = ordered.rowsBetween(-(WINDOW_7D_ROWS - 1), 0)
    w30 = ordered.rowsBetween(-(WINDOW_30D_ROWS - 1), 0)

    is_overtime = F.when(F.col("daily_hours") > OVERTIME_THRESHOLD_HOURS, 1).otherwise(0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(w7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(w30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(w7).cast("long"))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(w30).cast("long"))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(w30))
    )


def select_feature_table(df: DataFrame) -> DataFrame:
    """Keep only the Feast key columns + features (drops the label and raw helper columns)."""
    with_created = df.withColumn(CREATED_TIMESTAMP, F.current_timestamp())
    return with_created.select(
        ENTITY_KEY, EVENT_TIMESTAMP, CREATED_TIMESTAMP, *FEATURE_COLUMNS
    ).orderBy(ENTITY_KEY, EVENT_TIMESTAMP)
