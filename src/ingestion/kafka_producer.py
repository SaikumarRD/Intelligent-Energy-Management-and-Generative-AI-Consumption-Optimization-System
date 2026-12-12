from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from configs.settings import get_settings
from src.ingestion.bdg2_loader import generate_bdg2_hybrid_dataset, load_real_bdg2_subset
from src.models.db import init_db, insert_readings, upsert_appliances, upsert_buildings
from src.models.domain import EnergyReading


def publish_readings_to_kafka(readings: list[EnergyReading]) -> tuple[int, str]:
    """
    Publish smart-meter readings to Apache Kafka when available;
    otherwise spool NDJSON events to local bronze staging for zero-Docker runs.
    """
    settings = get_settings()
    try:
        from kafka import KafkaProducer  # type: ignore

        producer = KafkaProducer(
            bootstrap_servers=settings.kafka_bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            request_timeout_ms=2000,
        )
        for r in readings:
            producer.send(settings.kafka_topic_raw, value=r.model_dump(mode="json"))
        producer.flush()
        producer.close()
        return len(readings), "kafka"
    except Exception:
        spool_path: Path = settings.local_lake_dir / "kafka_spool" / "smart_meter_raw.ndjson"
        spool_path.parent.mkdir(parents=True, exist_ok=True)
        with spool_path.open("w", encoding="utf-8") as fh:
            for r in readings:
                fh.write(json.dumps(r.model_dump(mode="json")) + "\n")
        return len(readings), f"local_spool:{spool_path}"


def run_ingestion(days: int = 14, prefer_real_bdg2: bool = True) -> dict[str, object]:
    """Initialize DB, load BDG2 real or hybrid data, persist metadata, and emit stream events."""
    init_db()
    loaded = load_real_bdg2_subset() if prefer_real_bdg2 else None
    source = "bdg2_real_csv"
    if loaded is None:
        buildings, appliances, readings = generate_bdg2_hybrid_dataset(days=days)
        source = "bdg2_hybrid_disaggregated"
    else:
        buildings, appliances, readings = loaded

    upsert_buildings(buildings)
    upsert_appliances(appliances)
    insert_readings(readings)
    count, transport = publish_readings_to_kafka(readings)

    return {
        "source": source,
        "buildings": len(buildings),
        "appliances": len(appliances),
        "readings_ingested": count,
        "stream_transport": transport,
    }


if __name__ == "__main__":
    summary = run_ingestion()
    print(json.dumps(summary, indent=2))
