from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from configs.settings import get_settings


SEED_EXAMPLES = [
    {
        "instruction": "Extract structured energy analytics intent and constraints from the operator query.",
        "input": "Why did Panther Office spike at 2 AM last night and can we raise cooling setpoint to 26C?",
        "output": {
            "intent": "anomaly_diagnosis_and_setpoint_check",
            "building_hint": "Panther",
            "time_window": "off_hours_02_00",
            "target_system": "HVAC",
            "requested_setpoint_c": 26.0,
            "requires_hitl_approval": True,
        },
    },
    {
        "instruction": "Extract structured energy analytics intent and constraints from the operator query.",
        "input": "Shift Fox campus EV charging out of the 14:00 to 19:00 peak tariff window.",
        "output": {
            "intent": "peak_tariff_load_shift",
            "building_hint": "Fox",
            "time_window": "on_peak_14_19",
            "target_system": "EV_Charger",
            "requested_setpoint_c": None,
            "requires_hitl_approval": True,
        },
    },
    {
        "instruction": "Extract structured energy analytics intent and constraints from the operator query.",
        "input": "Forecast Bear industrial plant electricity demand for the next 24 hours.",
        "output": {
            "intent": "load_forecast_24h",
            "building_hint": "Bear",
            "time_window": "next_24h",
            "target_system": "WholeBuilding",
            "requested_setpoint_c": None,
            "requires_hitl_approval": False,
        },
    },
]


def build_sft_jsonl(out_path: Optional[Path] = None) -> Path:
    settings = get_settings()
    target = out_path or (settings.artifacts_dir / "energy_query_sft.jsonl")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for ex in SEED_EXAMPLES:
            record = {
                "messages": [
                    {"role": "system", "content": ex["instruction"]},
                    {"role": "user", "content": ex["input"]},
                    {"role": "assistant", "content": json.dumps(ex["output"])},
                ]
            }
            fh.write(json.dumps(record) + "\n")
    return target


if __name__ == "__main__":
    path = build_sft_jsonl()
    print(f"Generated SFT dataset at {path}")
