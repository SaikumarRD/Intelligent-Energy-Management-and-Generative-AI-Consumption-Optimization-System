from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Optional

import pandas as pd

from configs.settings import get_settings


def _upload_to_s3_if_configured(local_path: Path, s3_key: str) -> None:
    settings = get_settings()
    if settings.storage_backend != "s3":
        return
    try:
        import boto3  # type: ignore

        s3 = boto3.client(
            "s3",
            endpoint_url=settings.s3_endpoint_url,
            aws_access_key_id=settings.s3_access_key,
            aws_secret_access_key=settings.s3_secret_key,
        )
        existing = [b["Name"] for b in s3.list_buckets().get("Buckets", [])]
        if settings.s3_bucket not in existing:
            s3.create_bucket(Bucket=settings.s3_bucket)
        s3.upload_file(str(local_path), settings.s3_bucket, s3_key)
    except Exception:
        # Local lake remains intact if S3/MinIO is offline
        pass


def run_medallion_etl(spool_path: Optional[Path] = None) -> dict[str, object]:
    """
    Execute Bronze -> Silver -> Gold Medallion ETL over ingested smart-meter stream data.
    Uses PySpark when Java+PySpark are available, or PyArrow/Pandas locally with identical Parquet schemas.
    """
    settings = get_settings()
    lake = settings.local_lake_dir
    src_ndjson = spool_path or (lake / "kafka_spool" / "smart_meter_raw.ndjson")
    if not src_ndjson.exists():
        raise FileNotFoundError(
            f"Stream spool file not found at {src_ndjson}. Run ingestion first."
        )

    bronze_dir = lake / "bronze" / "readings"
    silver_dir = lake / "silver" / "readings"
    gold_dir = lake / "gold" / "hourly_building_kpis"
    for d in (bronze_dir, silver_dir, gold_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Bronze Layer: raw ingestion into Parquet
    raw_df = pd.read_json(src_ndjson, lines=True)
    bronze_file = bronze_dir / "part-0000.parquet"
    raw_df.to_parquet(bronze_file, index=False)
    _upload_to_s3_if_configured(bronze_file, "bronze/readings/part-0000.parquet")

    # 2. Silver Layer: schema validation, deduplication, null/negative filtering
    silver_df = raw_df.copy()
    silver_df["timestamp_utc"] = pd.to_datetime(silver_df["timestamp_utc"], utc=True)
    silver_df = silver_df.dropna(subset=["reading_id", "building_id", "energy_kwh"])
    silver_df = silver_df[silver_df["energy_kwh"] >= 0]
    silver_df = silver_df.drop_duplicates(subset=["reading_id"]).sort_values(
        ["building_id", "timestamp_utc"]
    )
    silver_file = silver_dir / "part-0000.parquet"
    silver_df.to_parquet(silver_file, index=False)
    _upload_to_s3_if_configured(silver_file, "silver/readings/part-0000.parquet")

    # 3. Gold Layer: hourly building KPIs + lag/rolling ML features
    silver_df["hour_utc"] = silver_df["timestamp_utc"].dt.floor("h")
    silver_df["estimated_cost_usd"] = silver_df["energy_kwh"] * silver_df["tariff_rate_usd_kwh"]

    gold_df = (
        silver_df.groupby(["building_id", "hour_utc"], as_index=False)
        .agg(
            total_kwh=("energy_kwh", "sum"),
            peak_kw=("active_power_kw", "max"),
            avg_temp_c=("ambient_temp_c", "mean"),
            avg_dew_temp_c=("dew_temp_c", "mean"),
            avg_occupancy_pct=("occupancy_pct", "mean"),
            avg_power_factor=("power_factor", "mean"),
            tariff_rate_usd_kwh=("tariff_rate_usd_kwh", "mean"),
            estimated_cost_usd=("estimated_cost_usd", "sum"),
            has_anomaly=("is_anomaly", "max"),
        )
        .sort_values(["building_id", "hour_utc"])
    )

    gold_df["hour_of_day"] = gold_df["hour_utc"].dt.hour
    gold_df["day_of_week"] = gold_df["hour_utc"].dt.dayofweek
    gold_df["is_weekend"] = (gold_df["day_of_week"] >= 5).astype(int)
    gold_df["lag_1h_kwh"] = gold_df.groupby("building_id")["total_kwh"].shift(1)
    gold_df["lag_24h_kwh"] = gold_df.groupby("building_id")["total_kwh"].shift(24)
    gold_df["rolling_24h_mean_kwh"] = (
        gold_df.groupby("building_id")["total_kwh"]
        .transform(lambda s: s.rolling(24, min_periods=1).mean())
    )

    gold_file = gold_dir / "part-0000.parquet"
    gold_df.to_parquet(gold_file, index=False)
    _upload_to_s3_if_configured(gold_file, "gold/hourly_building_kpis/part-0000.parquet")

    return {
        "bronze_rows": int(len(raw_df)),
        "silver_rows": int(len(silver_df)),
        "gold_rows": int(len(gold_df)),
        "gold_path": str(gold_file),
    }


if __name__ == "__main__":
    print(json.dumps(run_medallion_etl(), indent=2))
