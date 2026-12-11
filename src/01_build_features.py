"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read `data/raw_T0_train.parquet` with PySpark.
2. Compute leak-free 7d / 30d rolling behavioral features per `emp_id` with `Window` functions
   (`src.common.rolling_features`; every window ends at the current row, never in the future).
3. Write the feature table as Parquet (UTC microsecond timestamps) to MinIO
   (`s3://feast-offline/features/employee_churn_features.parquet`).
4. Unless `--skip-materialize` is set: `feast apply`, materialize into the Redis online store
   and verify point-in-time-correct historical retrieval and low-latency online retrieval.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession

from feature_repo.features import (
    FEATURE_VIEW_NAME,
    OFFLINE_FEATURES_URI,
    emp_id,
    employee_churn_features,
)
from src.common.config import Settings
from src.common.rolling_features import (
    CREATED_TIMESTAMP,
    ENTITY_KEY,
    EVENT_TIMESTAMP,
    FEATURE_COLUMNS,
    ROLLING_FEATURE_COLUMNS,
    add_rolling_features,
    select_feature_table,
)
from src.common.spark_session import get_spark_session

VERIFY_SAMPLE_ROWS = 2_000
VERIFY_SEED = 42
ONLINE_PROBE_EMP_ID = "EMP_0001"


def _to_s3a(uri: str) -> str:
    """Spark talks to MinIO through the `s3a://` scheme; Feast/pyarrow use `s3://`."""
    return "s3a://" + uri[len("s3://") :] if uri.startswith("s3://") else uri


def _to_s3(uri: str) -> str:
    return "s3://" + uri[len("s3a://") :] if uri.startswith("s3a://") else uri


def build_feature_table(spark: SparkSession, input_path: Path) -> DataFrame:
    """Read the raw split and return the Feast-ready feature table."""
    raw = spark.read.parquet(str(input_path.resolve()))
    return select_feature_table(add_rolling_features(raw))


def write_offline_features(features: DataFrame, output_uri: str) -> None:
    """Write the feature table to MinIO as a single Parquet part (overwrites previous builds)."""
    features.coalesce(1).write.mode("overwrite").option("compression", "snappy").parquet(
        _to_s3a(output_uri)
    )


def _storage_options(settings: Settings) -> dict:
    return {
        "key": settings.aws_access_key_id,
        "secret": settings.aws_secret_access_key,
        "client_kwargs": {"endpoint_url": settings.s3_endpoint_url},
    }


def _utc_ns(frame: pd.DataFrame, column: str = EVENT_TIMESTAMP) -> pd.DataFrame:
    frame = frame.copy()
    frame[column] = pd.to_datetime(frame[column], utc=True).astype("datetime64[ns, UTC]")
    return frame


def verify_historical_retrieval(
    store, input_path: Path, output_uri: str, settings: Settings
) -> None:
    """Check `get_historical_features` is point-in-time correct on a sample of T0 rows."""
    spine = (
        pd.read_parquet(input_path, columns=[ENTITY_KEY, EVENT_TIMESTAMP])
        .sample(VERIFY_SAMPLE_ROWS, random_state=VERIFY_SEED)
        .reset_index(drop=True)
    )
    refs = [f"{FEATURE_VIEW_NAME}:{col}" for col in FEATURE_COLUMNS]

    historical = store.get_historical_features(entity_df=spine, features=refs).to_df()
    assert len(historical) == len(spine), (
        f"Row count changed by the point-in-time join: {len(spine)} -> {len(historical)}"
    )
    null_counts = historical[ROLLING_FEATURE_COLUMNS].isna().sum()
    assert null_counts.sum() == 0, f"Unexpected NULL rolling features:\n{null_counts}"

    # Every retrieved row must equal the offline row stamped with the *same* timestamp:
    # if the join leaked the future (or the past), these values would differ.
    offline = pd.read_parquet(output_uri, storage_options=_storage_options(settings))
    expected = _utc_ns(offline).set_index([ENTITY_KEY, EVENT_TIMESTAMP])[ROLLING_FEATURE_COLUMNS]
    got = _utc_ns(historical).set_index([ENTITY_KEY, EVENT_TIMESTAMP])[ROLLING_FEATURE_COLUMNS]
    mismatch = (got.sort_index() - expected.loc[got.index].sort_index()).abs().max().max()
    assert mismatch < 1e-9, (
        f"Historical features differ from the offline table (max diff {mismatch})"
    )

    # A probe one day BEFORE an employee's first feature row has no past -> must be NULL.
    first_seen = offline.groupby(ENTITY_KEY)[EVENT_TIMESTAMP].min().head(5)
    probe = pd.DataFrame(
        {
            ENTITY_KEY: first_seen.index,
            EVENT_TIMESTAMP: pd.to_datetime(first_seen.values, utc=True) - timedelta(days=1),
        }
    )
    probe_df = store.get_historical_features(entity_df=probe, features=refs).to_df()
    assert probe_df[ROLLING_FEATURE_COLUMNS].isna().all().all(), "Features leaked from the future!"

    print(
        f"[OK] get_historical_features: {len(historical):,} rows preserved, rolling features "
        f"non-null and equal to the offline table; probes before first record are NULL."
    )


def verify_online_retrieval(store, output_uri: str, settings: Settings) -> None:
    """Check low-latency online retrieval from Redis returns the latest materialized values."""
    refs = [f"{FEATURE_VIEW_NAME}:{col}" for col in FEATURE_COLUMNS]
    online = store.get_online_features(
        features=refs, entity_rows=[{ENTITY_KEY: ONLINE_PROBE_EMP_ID}]
    ).to_dict()
    nulls = [name for name, values in online.items() if values[0] is None]
    assert not nulls, f"Online store returned NULL for {ONLINE_PROBE_EMP_ID}: {nulls}"

    offline = pd.read_parquet(
        output_uri,
        storage_options=_storage_options(settings),
        filters=[(ENTITY_KEY, "==", ONLINE_PROBE_EMP_ID)],
    )
    latest = offline.sort_values(EVENT_TIMESTAMP).iloc[-1]
    for col in ROLLING_FEATURE_COLUMNS:
        assert abs(online[col][0] - latest[col]) < 1e-9, f"Online {col} != latest offline row"

    print(f"[OK] get_online_features({ONLINE_PROBE_EMP_ID}) from Redis:")
    for col in ROLLING_FEATURE_COLUMNS:
        print(f"       {col:<24} = {online[col][0]}")


def sync_feast(
    feast_repo: Path,
    input_path: Path,
    output_uri: str,
    start: datetime,
    end: datetime,
) -> None:
    """`feast apply` + materialize into Redis, then verify historical and online retrieval."""
    from feast import FeatureStore

    settings = Settings.from_env()
    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([emp_id, employee_churn_features])
    print(f"[OK] feast apply: entity '{emp_id.name}', feature view '{FEATURE_VIEW_NAME}'")

    store.materialize(start_date=start, end_date=end)
    print(f"[OK] materialize: {start:%Y-%m-%d} -> {end:%Y-%m-%d} into the Redis online store")

    verify_historical_retrieval(store, input_path, output_uri, settings)
    verify_online_retrieval(store, output_uri, settings)


def sync_feast_from_input(feast_repo: Path, input_path: Path, output_uri: str) -> None:
    """Run the Feast stage for the date range covered by `input_path`."""
    # Take the materialization window from the tz-aware UTC column (not from Spark `collect()`,
    # which would convert through the local time zone of the Python process).
    timestamps = pd.to_datetime(
        pd.read_parquet(input_path, columns=[EVENT_TIMESTAMP])[EVENT_TIMESTAMP], utc=True
    )
    start = timestamps.min().to_pydatetime()
    end = timestamps.max().to_pydatetime() + timedelta(days=1)
    sync_feast(feast_repo, input_path, output_uri, start, end)


def build_offline_features(input_path: Path, output_uri: str) -> None:
    """Spark stage: compute rolling features and write them to MinIO."""
    spark = get_spark_session(
        "corptech-build-features",
        # The feature table is tiny; two cores keep the JVM footprint small next to the stack.
        master=os.getenv("SPARK_MASTER", "local[2]"),
        # Feast reads tz-aware UTC timestamps only if Parquet stores them as micros (not INT96).
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        features = build_feature_table(spark, input_path).cache()
        n_rows = features.count()
        write_offline_features(features, output_uri)
        print(f"[OK] wrote {n_rows:,} feature rows to {output_uri}")
        features.select(
            ENTITY_KEY, EVENT_TIMESTAMP, CREATED_TIMESTAMP, *ROLLING_FEATURE_COLUMNS
        ).show(5, truncate=False)
    finally:
        spark.stop()


def _run_spark_stage_in_child_process(input_path: Path, output_uri: str) -> None:
    """Run the Spark stage in a child interpreter so its JVM is gone before Feast starts.

    On a small Docker VM (a few GB shared with MLflow, MinIO, ...), a Spark JVM that is still
    alive while Feast does multi-threaded S3 / Redis I/O starves the VM: Docker DNS then fails
    with "Temporary failure in name resolution". Keeping the two stages in separate processes
    makes peak memory the maximum of the stages instead of their sum.
    """
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--spark-only",
            "--input",
            str(input_path),
            "--output-uri",
            output_uri,
        ],
        check=True,
    )


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
    spark_only: bool = False,
    feast_only: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    output_uri = _to_s3(output_uri)

    if feast_only:
        sync_feast_from_input(feast_repo, input_path, output_uri)
        return
    if spark_only or skip_materialize:
        build_offline_features(input_path, output_uri)
        if skip_materialize:
            print("--skip-materialize set: skipping Feast apply / materialize / verification.")
        return

    _run_spark_stage_in_child_process(input_path, output_uri)
    sync_feast_from_input(feast_repo, input_path, output_uri)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    parser.add_argument(
        "--spark-only",
        action="store_true",
        help="Only build and write the offline features (no Feast apply/materialize).",
    )
    parser.add_argument(
        "--feast-only",
        action="store_true",
        help="Skip the Spark build; only apply/materialize/verify from the existing offline table.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
        spark_only=args.spark_only,
        feast_only=args.feast_only,
    )
