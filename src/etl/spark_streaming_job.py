"""
Production PySpark Structured Streaming job:
Kafka (smart-meter-raw) -> S3/MinIO Medallion Lake (Bronze -> Silver -> Gold).
Run inside Spark container or with Java 11/17 + PySpark installed:
  spark-submit --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.1 \
    src/etl/spark_streaming_job.py
"""
from __future__ import annotations

from configs.settings import get_settings


def build_spark_session():
    from pyspark.sql import SparkSession  # type: ignore

    settings = get_settings()
    builder = (
        SparkSession.builder.appName("EnergyMedallionStreamingETL")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.sql.streaming.schemaInference", "true")
    )
    if settings.storage_backend == "s3":
        builder = (
            builder.config("spark.hadoop.fs.s3a.endpoint", settings.s3_endpoint_url)
            .config("spark.hadoop.fs.s3a.access.key", settings.s3_access_key)
            .config("spark.hadoop.fs.s3a.secret.key", settings.s3_secret_key)
            .config("spark.hadoop.fs.s3a.path.style.access", "true")
            .config("spark.hadoop.fs.s3a.impl", "org.apache.hadoop.fs.s3a.S3AFileSystem")
        )
    return builder.getOrCreate()


def run_spark_streaming() -> None:
    from pyspark.sql import functions as F  # type: ignore
    from pyspark.sql.types import (  # type: ignore
        BooleanType,
        DoubleType,
        StringType,
        StructField,
        StructType,
    )

    settings = get_settings()
    spark = build_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    schema = StructType(
        [
            StructField("reading_id", StringType(), False),
            StructField("meter_id", StringType(), False),
            StructField("building_id", StringType(), False),
            StructField("appliance_id", StringType(), True),
            StructField("meter_type", StringType(), True),
            StructField("timestamp_utc", StringType(), False),
            StructField("active_power_kw", DoubleType(), True),
            StructField("energy_kwh", DoubleType(), True),
            StructField("voltage_v", DoubleType(), True),
            StructField("current_a", DoubleType(), True),
            StructField("power_factor", DoubleType(), True),
            StructField("ambient_temp_c", DoubleType(), True),
            StructField("dew_temp_c", DoubleType(), True),
            StructField("occupancy_pct", DoubleType(), True),
            StructField("tariff_rate_usd_kwh", DoubleType(), True),
            StructField("is_anomaly", BooleanType(), True),
            StructField("quality_flag", StringType(), True),
        ]
    )

    lake_root = (
        f"s3a://{settings.s3_bucket}"
        if settings.storage_backend == "s3"
        else settings.local_lake_dir.as_posix()
    )

    raw_stream = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap_servers)
        .option("subscribe", settings.kafka_topic_raw)
        .option("startingOffsets", "latest")
        .load()
    )

    parsed = (
        raw_stream.selectExpr("CAST(value AS STRING) AS json_payload")
        .select(F.from_json(F.col("json_payload"), schema).alias("d"))
        .select("d.*")
        .withColumn("event_ts", F.to_timestamp("timestamp_utc"))
        .withColumn("ingested_at", F.current_timestamp())
    )

    # Bronze: raw immutable records
    bronze_query = (
        parsed.writeStream.format("parquet")
        .option("path", f"{lake_root}/bronze/readings")
        .option("checkpointLocation", f"{lake_root}/_checkpoints/bronze")
        .outputMode("append")
        .start()
    )

    # Silver: validated, deduplicated records
    silver_df = (
        parsed.filter(F.col("energy_kwh").isNotNull() & (F.col("energy_kwh") >= 0))
        .withWatermark("event_ts", "1 hour")
        .dropDuplicates(["reading_id"])
    )

    silver_query = (
        silver_df.writeStream.format("parquet")
        .option("path", f"{lake_root}/silver/readings")
        .option("checkpointLocation", f"{lake_root}/_checkpoints/silver")
        .outputMode("append")
        .start()
    )

    # Gold: 1-hour building-level aggregated KPIs
    gold_df = (
        silver_df.groupBy(
            F.window("event_ts", "1 hour").alias("win"),
            F.col("building_id"),
        )
        .agg(
            F.sum("energy_kwh").alias("total_kwh"),
            F.max("active_power_kw").alias("peak_kw"),
            F.avg("ambient_temp_c").alias("avg_temp_c"),
            F.avg("occupancy_pct").alias("avg_occupancy_pct"),
            F.sum(F.col("energy_kwh") * F.col("tariff_rate_usd_kwh")).alias("estimated_cost_usd"),
            F.max(F.col("is_anomaly").cast("int")).alias("has_anomaly"),
        )
        .select(
            F.col("building_id"),
            F.col("win.start").alias("hour_utc"),
            "total_kwh",
            "peak_kw",
            "avg_temp_c",
            "avg_occupancy_pct",
            "estimated_cost_usd",
            "has_anomaly",
        )
    )

    gold_query = (
        gold_df.writeStream.format("parquet")
        .option("path", f"{lake_root}/gold/hourly_building_kpis")
        .option("checkpointLocation", f"{lake_root}/_checkpoints/gold")
        .outputMode("append")
        .start()
    )

    bronze_query.awaitTermination()
    silver_query.awaitTermination()
    gold_query.awaitTermination()


if __name__ == "__main__":
    run_spark_streaming()
