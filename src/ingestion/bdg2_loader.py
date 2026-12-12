from __future__ import annotations

import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from configs.settings import get_settings
from src.models.domain import (
    Appliance,
    ApplianceCategory,
    Building,
    EnergyReading,
    FacilityType,
)


def tou_tariff_rate(hour: int) -> float:
    """Time-of-Use commercial electricity tariff ($/kWh)."""
    if 14 <= hour <= 19:
        return 0.24  # On-peak
    if 7 <= hour <= 13 or 20 <= hour <= 21:
        return 0.14  # Mid-peak
    return 0.08  # Off-peak


def default_bdg2_buildings() -> tuple[list[Building], list[Appliance]]:
    """Curated BDG2-style non-residential buildings paired with controllable subsystems."""
    buildings = [
        Building(
            building_id="Panther_office_Catherine",
            site_id="Panther",
            name="Panther Innovation Office",
            facility_type=FacilityType.OFFICE,
            area_sqm=8400.0,
            year_built=2011,
            floor_count=6,
            timezone="America/New_York",
            tariff_plan_id="TOU-COMMERCIAL-01",
            baseline_kwh_daily=4200.0,
        ),
        Building(
            building_id="Fox_education_Virginia",
            site_id="Fox",
            name="Fox Engineering Hall",
            facility_type=FacilityType.EDUCATION,
            area_sqm=12200.0,
            year_built=2006,
            floor_count=4,
            timezone="America/Phoenix",
            tariff_plan_id="TOU-CAMPUS-02",
            baseline_kwh_daily=6100.0,
        ),
        Building(
            building_id="Bear_industrial_PlantA",
            site_id="Bear",
            name="Bear Precision Manufacturing Plant A",
            facility_type=FacilityType.INDUSTRIAL,
            area_sqm=15500.0,
            year_built=2014,
            floor_count=2,
            timezone="America/Chicago",
            tariff_plan_id="TOU-INDUSTRIAL-03",
            baseline_kwh_daily=9800.0,
        ),
    ]

    appliances = [
        Appliance(
            appliance_id="Panther-HVAC-01",
            building_id="Panther_office_Catherine",
            name="Rooftop VAV Air Handling Unit #1",
            category=ApplianceCategory.HVAC,
            rated_kw=95.0,
            controllable=True,
            min_setpoint_c=20.0,
            max_setpoint_c=26.0,
            equipment_manual_doc_id="hvac_chiller_manual",
        ),
        Appliance(
            appliance_id="Panther-LIGHT-01",
            building_id="Panther_office_Catherine",
            name="Smart LED Lighting Grid Floors 1-6",
            category=ApplianceCategory.LIGHTING,
            rated_kw=38.0,
            controllable=True,
            min_setpoint_c=None,
            max_setpoint_c=None,
            equipment_manual_doc_id="ashrae_energy_policy",
        ),
        Appliance(
            appliance_id="Fox-CHILLER-01",
            building_id="Fox_education_Virginia",
            name="Centrifugal Water Chiller #1",
            category=ApplianceCategory.CHILLER,
            rated_kw=180.0,
            controllable=True,
            min_setpoint_c=19.5,
            max_setpoint_c=25.5,
            equipment_manual_doc_id="hvac_chiller_manual",
        ),
        Appliance(
            appliance_id="Fox-EV-01",
            building_id="Fox_education_Virginia",
            name="Campus Fleet EV Charger Bank",
            category=ApplianceCategory.EV_CHARGER,
            rated_kw=65.0,
            controllable=True,
            min_setpoint_c=None,
            max_setpoint_c=None,
            equipment_manual_doc_id="tariff_demand_policy",
        ),
        Appliance(
            appliance_id="Bear-HVAC-01",
            building_id="Bear_industrial_PlantA",
            name="Cleanroom & Floor HVAC Chiller Loop",
            category=ApplianceCategory.HVAC,
            rated_kw=240.0,
            controllable=True,
            min_setpoint_c=19.5,
            max_setpoint_c=25.0,
            equipment_manual_doc_id="hvac_chiller_manual",
        ),
        Appliance(
            appliance_id="Bear-PLUG-01",
            building_id="Bear_industrial_PlantA",
            name="Compressed Air & Process Line",
            category=ApplianceCategory.PLUG_LOAD,
            rated_kw=210.0,
            controllable=False,
            min_setpoint_c=None,
            max_setpoint_c=None,
            equipment_manual_doc_id="tariff_demand_policy",
        ),
    ]
    return buildings, appliances


def load_real_bdg2_subset(
    bdg2_dir: Optional[Path] = None, max_buildings: int = 5, max_hours: int = 720
) -> Optional[tuple[list[Building], list[Appliance], list[EnergyReading]]]:
    """
    Load real BDG2 CSV files if present under data/raw/bdg2/:
      - metadata.csv
      - weather.csv
      - electricity_cleaned.csv (or electricity.csv)
    Returns None if real BDG2 CSVs are not yet downloaded locally.
    """
    base = bdg2_dir or (get_settings().raw_data_dir / "bdg2")
    meta_file = base / "metadata.csv"
    weather_file = base / "weather.csv"
    elec_file = base / "electricity_cleaned.csv"
    if not elec_file.exists():
        elec_file = base / "electricity.csv"

    if not (meta_file.exists() and elec_file.exists()):
        return None

    meta_df = pd.read_csv(meta_file)
    elec_df = pd.read_csv(elec_file, nrows=max_hours)
    weather_df = pd.read_csv(weather_file) if weather_file.exists() else pd.DataFrame()

    candidate_cols = [
        c
        for c in elec_df.columns
        if c != "timestamp"
        and elec_df[c].notna().sum() >= min(100, max_hours // 2)
        and float(elec_df[c].dropna().mean()) > 1.0
    ][:max_buildings]
    if not candidate_cols:
        return None

    buildings: list[Building] = []
    appliances: list[Appliance] = []
    readings: list[EnergyReading] = []

    facility_map = {
        "Office": FacilityType.OFFICE,
        "Education": FacilityType.EDUCATION,
        "Industrial": FacilityType.INDUSTRIAL,
        "Lodging/residential": FacilityType.LODGING,
        "Healthcare": FacilityType.HEALTHCARE,
    }

    for b_id in candidate_cols:
        row = meta_df[meta_df["building_id"] == b_id]
        site_id = str(row["site_id"].iloc[0]) if not row.empty else b_id.split("_")[0]
        raw_use = (
            str(row["primaryspaceusage"].iloc[0])
            if not row.empty and "primaryspaceusage" in row and pd.notna(row["primaryspaceusage"].iloc[0])
            else "Office"
        )
        sqm = (
            float(row["sqm"].iloc[0])
            if not row.empty and "sqm" in row and pd.notna(row["sqm"].iloc[0])
            else 5000.0
        )
        floors = (
            int(row["numberoffloors"].iloc[0])
            if not row.empty and "numberoffloors" in row and pd.notna(row["numberoffloors"].iloc[0])
            else 1
        )
        series = elec_df[b_id].dropna()
        mean_kwh = float(series.mean())
        std_kwh = float(series.std()) if len(series) > 1 else mean_kwh * 0.2

        buildings.append(
            Building(
                building_id=b_id,
                site_id=site_id,
                name=b_id.replace("_", " "),
                facility_type=facility_map.get(raw_use, FacilityType.OFFICE),
                area_sqm=max(sqm, 100.0),
                year_built=(
                    int(row["yearbuilt"].iloc[0])
                    if not row.empty and "yearbuilt" in row and pd.notna(row["yearbuilt"].iloc[0])
                    else None
                ),
                floor_count=max(floors, 1),
                timezone=(
                    str(row["timezone"].iloc[0])
                    if not row.empty and "timezone" in row and pd.notna(row["timezone"].iloc[0])
                    else "UTC"
                ),
                baseline_kwh_daily=round(max(mean_kwh * 24.0, 10.0), 2),
            )
        )

        circuits = [
            (f"{b_id}-HVAC", "HVAC & Chiller Loop", ApplianceCategory.HVAC, 0.55, True, "hvac_chiller_manual"),
            (f"{b_id}-LIGHT", "Building Lighting Zones", ApplianceCategory.LIGHTING, 0.25, True, "ashrae_energy_policy"),
            (f"{b_id}-PLUG", "Plug & Equipment Loads", ApplianceCategory.PLUG_LOAD, 0.20, False, "tariff_demand_policy"),
        ]
        for app_id, app_name, cat, share, ctrl, doc_id in circuits:
            appliances.append(
                Appliance(
                    appliance_id=app_id,
                    building_id=b_id,
                    name=app_name,
                    category=cat,
                    rated_kw=round(max(mean_kwh * share * 1.4, 10.0), 2),
                    controllable=ctrl,
                    min_setpoint_c=19.5 if cat == ApplianceCategory.HVAC else None,
                    max_setpoint_c=26.0 if cat == ApplianceCategory.HVAC else None,
                    equipment_manual_doc_id=doc_id,
                )
            )

        weather_lookup = {}
        if not weather_df.empty and "site_id" in weather_df.columns:
            site_w = weather_df[weather_df["site_id"] == site_id].drop_duplicates(subset=["timestamp"])
            weather_lookup = site_w.set_index("timestamp").to_dict("index")

        for ts_str, val in zip(elec_df["timestamp"], elec_df[b_id]):
            if pd.isna(val):
                continue
            ts = datetime.fromisoformat(str(ts_str))
            total_kwh = max(float(val), 0.0)
            w_row = weather_lookup.get(str(ts_str), {})
            raw_temp = w_row.get("airTemperature", 22.0)
            raw_dew = w_row.get("dewTemperature", 12.0)
            temp_c = float(raw_temp) if pd.notna(raw_temp) else 22.0
            dew_c = float(raw_dew) if pd.notna(raw_dew) else 12.0
            occ = 75.0 if 8 <= ts.hour <= 18 and ts.weekday() < 5 else 15.0
            spike = total_kwh > (mean_kwh + 2.0 * std_kwh) or (occ < 20.0 and total_kwh > mean_kwh * 1.15)

            for app_id, _, cat, share, _, _ in circuits:
                kwh = round(total_kwh * share, 3)
                readings.append(
                    EnergyReading(
                        reading_id=f"{app_id}_{ts.strftime('%Y%m%d%H')}",
                        meter_id=f"meter_{app_id}",
                        building_id=b_id,
                        appliance_id=app_id,
                        meter_type="electricity",
                        timestamp_utc=ts,
                        active_power_kw=kwh,
                        energy_kwh=kwh,
                        voltage_v=400.0,
                        current_a=round((kwh * 1000.0) / (400.0 * math.sqrt(3) * 0.95), 2),
                        power_factor=0.95,
                        ambient_temp_c=round(temp_c, 2),
                        dew_temp_c=round(dew_c, 2),
                        occupancy_pct=occ,
                        tariff_rate_usd_kwh=tou_tariff_rate(ts.hour),
                        is_anomaly=spike and cat == ApplianceCategory.HVAC,
                    )
                )

    return buildings, appliances, readings


def generate_bdg2_hybrid_dataset(
    days: int = 14, seed: int = 42
) -> tuple[list[Building], list[Appliance], list[EnergyReading]]:
    """
    Generate realistic hourly BDG2-schema telemetry + disaggregated appliance readings
    with injectable HVAC off-hours & peak-tariff anomaly scenarios for end-to-end testing.
    """
    rng = np.random.default_rng(seed)
    buildings, appliances = default_bdg2_buildings()
    end_ts = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    start_ts = end_ts - timedelta(days=days)

    app_by_bldg: dict[str, list[Appliance]] = {}
    for app in appliances:
        app_by_bldg.setdefault(app.building_id, []).append(app)

    readings: list[EnergyReading] = []
    total_hours = days * 24

    for bldg in buildings:
        b_apps = app_by_bldg[bldg.building_id]
        base_hourly = bldg.baseline_kwh_daily / 24.0

        for h_idx in range(total_hours):
            ts = start_ts + timedelta(hours=h_idx)
            hour = ts.hour
            is_weekend = ts.weekday() >= 5

            # Diurnal temperature & occupancy curves
            ambient_temp = 21.0 + 7.5 * math.sin((hour - 9) * math.pi / 12.0) + float(rng.normal(0, 0.8))
            dew_temp = ambient_temp - 8.0
            occ = (85.0 if not is_weekend else 15.0) if 8 <= hour <= 18 else 10.0
            if bldg.facility_type == FacilityType.INDUSTRIAL:
                occ = 80.0 if 6 <= hour <= 22 else 35.0

            cooling_factor = max(0.0, (ambient_temp - 19.0) / 10.0)
            load_shape = (0.55 + 0.55 * (occ / 100.0) + 0.35 * cooling_factor)

            # Inject realistic energy waste anomalies in last 36 hours for demonstration
            is_anomaly = False
            waste_multiplier = 1.0
            if h_idx >= total_hours - 30 and bldg.building_id == "Panther_office_Catherine" and (hour >= 20 or hour <= 5):
                # Off-hours HVAC damper/schedule fault
                is_anomaly = True
                waste_multiplier = 1.85
            elif h_idx >= total_hours - 18 and bldg.building_id == "Fox_education_Virginia" and 14 <= hour <= 17:
                # Peak-tariff chiller surge
                is_anomaly = True
                waste_multiplier = 1.55

            total_bldg_kwh = max(5.0, base_hourly * load_shape * waste_multiplier + float(rng.normal(0, base_hourly * 0.04)))

            # Disaggregate across registered subsystems
            weights = np.array([a.rated_kw for a in b_apps], dtype=float)
            weights = weights / weights.sum()

            for app, weight in zip(b_apps, weights):
                app_kwh = round(float(total_bldg_kwh * weight), 3)
                pf = round(float(np.clip(0.94 + rng.normal(0, 0.015), 0.82, 0.99)), 3)
                voltage = round(float(400.0 + rng.normal(0, 2.5)), 2)
                current = round((app_kwh * 1000.0) / (voltage * math.sqrt(3) * pf), 2)

                readings.append(
                    EnergyReading(
                        reading_id=f"{app.appliance_id}_{ts.strftime('%Y%m%d%H')}",
                        meter_id=f"meter_{app.appliance_id}",
                        building_id=bldg.building_id,
                        appliance_id=app.appliance_id,
                        meter_type="electricity",
                        timestamp_utc=ts,
                        active_power_kw=app_kwh,
                        energy_kwh=app_kwh,
                        voltage_v=voltage,
                        current_a=current,
                        power_factor=pf,
                        ambient_temp_c=round(ambient_temp, 2),
                        dew_temp_c=round(dew_temp, 2),
                        occupancy_pct=round(occ, 1),
                        tariff_rate_usd_kwh=tou_tariff_rate(hour),
                        is_anomaly=is_anomaly and app.category in (ApplianceCategory.HVAC, ApplianceCategory.CHILLER),
                        quality_flag="VALID",
                    )
                )

    return buildings, appliances, readings
