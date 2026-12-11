"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

* ``emp_id`` is the entity (join key) of the feature view.
* ``event_timestamp`` is the point-in-time key: ``get_historical_features`` only returns the
  latest feature row with ``event_timestamp <= entity_df.event_timestamp`` (and within the TTL),
  so a training row never sees values computed after its own timestamp.
* ``created_timestamp`` breaks ties when the same ``(emp_id, event_timestamp)`` is written more
  than once (e.g. after re-running ``01_build_features.py``): the newest build wins.

Apply with ``feast -c feature_repo apply`` (or let ``src/01_build_features.py`` do it).
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

FEATURE_VIEW_NAME = "employee_churn_features"

emp_id = Entity(
    name="emp_id",
    join_keys=["emp_id"],
    value_type=ValueType.STRING,
    description="CorpTech employee identifier (e.g. EMP_0001).",
)

employee_churn_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field="event_timestamp",
    created_timestamp_column="created_timestamp",
    s3_endpoint_override=S3_ENDPOINT_URL,
)

employee_churn_features = FeatureView(
    name=FEATURE_VIEW_NAME,
    entities=[emp_id],
    ttl=DEFAULT_FEATURE_TTL,
    online=True,
    source=employee_churn_source,
    schema=[
        # Rolling behavioral features (PySpark Window, leak-free).
        Field(name="avg_daily_hours_7d", dtype=Float64),
        Field(name="avg_daily_hours_30d", dtype=Float64),
        Field(name="overtime_days_7d", dtype=Int64),
        Field(name="weekend_work_days_30d", dtype=Int64),
        Field(name="avg_billable_ratio_30d", dtype=Float64),
        # Profile attributes.
        Field(name="department", dtype=String),
        Field(name="seniority_level", dtype=String),
        Field(name="work_mode", dtype=String),
        Field(name="compa_ratio", dtype=Float64),
        Field(name="tenure_years", dtype=Float64),
        Field(name="months_since_promotion", dtype=Float64),
        Field(name="distance_km", dtype=Float64),
        Field(name="daily_hours", dtype=Float64),
        # Survey attributes.
        Field(name="enps_score", dtype=Float64),
        Field(name="work_life_balance", dtype=Float64),
        Field(name="compensation_fairness", dtype=Float64),
        Field(name="manager_support", dtype=Float64),
        Field(name="career_growth", dtype=Float64),
    ],
    tags={"project": "corptech_churn", "milestone": "1"},
)
