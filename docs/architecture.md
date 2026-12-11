# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

**Rolling windows (`src/common/rolling_features.py`).** Features are computed per `emp_id`, ordered by `event_timestamp`. `T0` has exactly one row per employee and calendar day (verified: no gaps, no duplicate `(emp_id, event_timestamp)`), so a row-based window is a calendar-day window:

- 7-day window: `Window.partitionBy("emp_id").orderBy("event_timestamp").rowsBetween(-6, 0)` — the 6 previous days plus today.
- 30-day window: `rowsBetween(-29, 0)` — the 29 previous days plus today.

Both windows end at the current row (`0`), so a row never sees data stamped after itself; this is what makes the features leak-free. During an employee's first 6 / 29 days the window is simply shorter (the average is taken over the rows that exist) instead of borrowing future days. Unit tests (`tests/test_build_features.py`) check the values against a pandas `rolling` reference and assert that changing future rows leaves earlier features unchanged. `rangeBetween` was not needed because the timeline is gap-free; with gaps it would be the safer choice.

**Feast configuration (`feature_repo/features.py`).**

- Entity `emp_id` (`join_keys=["emp_id"]`, string).
- `FileSource` on the MinIO offline table with `timestamp_field="event_timestamp"` (point-in-time key), `created_timestamp_column="created_timestamp"` (tie-break when the same `(emp_id, event_timestamp)` is written again — newest build wins) and `s3_endpoint_override=S3_ENDPOINT_URL`.
- `FeatureView employee_churn_features`: `online=True`, `ttl=365d`, 5 rolling + 13 profile/survey features. The label `churned_within_30d` is deliberately **not** part of the table; it stays in the entity spine used for training.
- Spark writes timestamps as `TIMESTAMP_MICROS` (UTC); the default `INT96` would be read as tz-naive.

**Point-in-time join.** For every row of the entity spine (`emp_id`, `event_timestamp`) `get_historical_features()` returns the latest feature row with `feature.event_timestamp <= spine.event_timestamp` and within the TTL (ties broken by `created_timestamp`). Training on `T0` therefore receives, for each labeled day, only what was known on that day. `01_build_features.py` verifies this on 2,000 random `T0` rows: row count is preserved, rolling features are non-null and identical to the offline row with the same timestamp, and a probe one day *before* an employee's first record returns `NULL` (nothing is leaked backwards in time).

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet` (single Parquet part, ~1.9 MB, 211,051 rows)
- **Registry:** `s3://feast-offline/registry/registry.db`
- **Online Store:** Redis (`redis:6379`), materialized `2026-01-01 → 2026-07-01`; holds the latest row per employee (`EMP_0001` → `avg_daily_hours_7d=5.5`, `overtime_days_7d=2`, `weekend_work_days_30d=0`).
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d` (`daily_hours > 9.0`), `weekend_work_days_30d`, `avg_billable_ratio_30d`, plus `created_timestamp`.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
