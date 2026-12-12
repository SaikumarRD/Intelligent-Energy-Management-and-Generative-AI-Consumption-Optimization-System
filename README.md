# Intelligent Energy Management & Generative AI Consumption Optimization System

An end-to-end IoT, Big Data, Machine Learning, and Responsible Generative AI platform for building and industrial energy optimization.

## Architecture Highlights
- **Data Model & Ingestion**: BDG2-compatible (`buds-lab/building-data-genome-project-2`) multi-building electricity/weather loader + physics-informed subsystem disaggregation (`HVAC`, `Chiller`, `Lighting`, `EV_Charger`, `PlugLoad`) publishing to **Apache Kafka** (with local NDJSON spool fallback).
- **Medallion ETL**: **PySpark Structured Streaming** (`src/etl/spark_streaming_job.py`) and local Parquet Medallion pipeline (`Bronze` -> `Silver` -> `Gold`) with MinIO/AWS S3 storage support.
- **ML Forecasting**: Short-term 24h load forecasting (`XGBoost` / `HistGradientBoosting`) with 90% confidence intervals and **MLflow** experiment logging.
- **Policy RAG & Optimization Agent**: Versioned YAML prompts, TF-IDF/Qdrant RAG over ASHRAE policies & equipment manuals, and structured diagnostic + optimization recommendations.
- **Responsible AI & HITL**: Strict thermal comfort bounds (`19.0°C - 26.5°C`), mandatory RAG citation verification, uncertainty disclosures, and a **Human-in-the-Loop (HITL) Approval Queue** with operator audit logging.
- **Dashboard**: Pure **HTML5 + CSS3 + Vanilla JS + Chart.js** web UI served directly by **FastAPI**.

## Quick Start (Local Python Mode)

1. **Copy environment template** (optional if using defaults):
   ```powershell
   Copy-Item .env.example .env
   ```
2. *(Optional)* **Use Real BDG2 CSVs**:
   Download `metadata.csv`, `weather.csv`, and `electricity_cleaned.csv` from `buds-lab/building-data-genome-project-2` into `data/raw/bdg2/`. If absent, the platform generates a BDG2-schema hybrid disaggregated dataset automatically.
3. **Run Ingestion -> Medallion ETL -> ML Training -> 24h Forecast -> RAG Evaluation**:
   ```powershell
   python -m src.ingestion.kafka_producer
   python -m src.etl.medallion_pipeline
   python -m src.forecasting.train
   python -m src.forecasting.predict
   python -m src.evaluation.eval_rag_agent
   ```
4. **Launch the FastAPI Server & HTML/CSS/JS Dashboard**:
   ```powershell
   uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   Open `http://127.0.0.1:8000` in your browser.

## Full Containerized Stack (Docker Compose)
When Docker Desktop is available:
```powershell
docker compose up -d
```
Services started: Kafka (KRaft), PostgreSQL, MinIO (S3), Qdrant, MLflow, Spark Master/Worker, and FastAPI.

## Testing
```powershell
python -m unittest discover -s tests -v
```
