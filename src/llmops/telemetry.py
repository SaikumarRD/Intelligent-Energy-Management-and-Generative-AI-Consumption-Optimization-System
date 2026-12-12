from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from configs.settings import get_settings


@dataclass
class LLMOpsTrace:
    trace_id: str
    building_id: str
    provider: str
    model: str
    prompt_version: str
    latency_ms: float
    retrieved_chunks: list[str]
    recommendations_count: int
    guardrail_pass_count: int
    created_at_utc: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class LLMOpsMonitor:
    """Tracks agent latency, prompt versions, citation coverage, and guardrail pass rates."""

    def __init__(self, log_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.log_path = log_path or (settings.artifacts_dir / "llmops_traces.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def record_trace(self, trace: LLMOpsTrace) -> None:
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(trace.__dict__) + "\n")

        settings = get_settings()
        if settings.langfuse_public_key and settings.langfuse_secret_key:
            try:
                from langfuse import Langfuse  # type: ignore

                lf = Langfuse(
                    public_key=settings.langfuse_public_key,
                    secret_key=settings.langfuse_secret_key,
                    host=settings.langfuse_host,
                )
                lf.trace(
                    id=trace.trace_id,
                    name="energy_optimization_agent",
                    metadata={
                        "building_id": trace.building_id,
                        "prompt_version": trace.prompt_version,
                        "latency_ms": trace.latency_ms,
                        "retrieved_chunks": trace.retrieved_chunks,
                    },
                )
            except Exception:
                pass

    def summary(self) -> dict[str, object]:
        if not self.log_path.exists():
            return {
                "total_runs": 0,
                "avg_latency_ms": 0.0,
                "guardrail_pass_rate": 1.0,
                "recent_traces": [],
            }
        traces = [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not traces:
            return {
                "total_runs": 0,
                "avg_latency_ms": 0.0,
                "guardrail_pass_rate": 1.0,
                "recent_traces": [],
            }
        total_recs = sum(t.get("recommendations_count", 0) for t in traces)
        passed_recs = sum(t.get("guardrail_pass_count", 0) for t in traces)
        avg_lat = sum(t.get("latency_ms", 0.0) for t in traces) / len(traces)
        return {
            "total_runs": len(traces),
            "avg_latency_ms": round(avg_lat, 2),
            "guardrail_pass_rate": round(passed_recs / max(total_recs, 1), 3),
            "recent_traces": traces[-10:][::-1],
        }


class Timer:
    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_ms(self) -> float:
        return round((time.perf_counter() - self._start) * 1000.0, 2)
