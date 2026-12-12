from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class FacilityType(str, Enum):
    OFFICE = "Office"
    EDUCATION = "Education"
    INDUSTRIAL = "Industrial"
    LODGING = "Lodging"
    HEALTHCARE = "Healthcare"


class ApplianceCategory(str, Enum):
    HVAC = "HVAC"
    CHILLER = "Chiller"
    LIGHTING = "Lighting"
    PLUG_LOAD = "PlugLoad"
    EV_CHARGER = "EV_Charger"


class ApprovalStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class RiskLevel(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Building(BaseModel):
    building_id: str = Field(..., description="BDG2-compatible ID e.g. Panther_office_Catherine")
    site_id: str
    name: str
    facility_type: FacilityType
    area_sqm: float = Field(..., gt=0)
    year_built: Optional[int] = None
    floor_count: int = Field(default=1, ge=1)
    timezone: str = "UTC"
    tariff_plan_id: str = "TOU-COMMERCIAL-01"
    baseline_kwh_daily: float = Field(..., gt=0)


class Appliance(BaseModel):
    appliance_id: str
    building_id: str
    name: str
    category: ApplianceCategory
    rated_kw: float = Field(..., gt=0)
    controllable: bool = True
    min_setpoint_c: Optional[float] = 19.0
    max_setpoint_c: Optional[float] = 26.5
    equipment_manual_doc_id: Optional[str] = None


class EnergyReading(BaseModel):
    reading_id: str
    meter_id: str
    building_id: str
    appliance_id: Optional[str] = None
    meter_type: str = "electricity"
    timestamp_utc: datetime
    active_power_kw: float = Field(..., ge=0)
    energy_kwh: float = Field(..., ge=0)
    voltage_v: float = Field(default=400.0, gt=0)
    current_a: float = Field(default=0.0, ge=0)
    power_factor: float = Field(default=0.95, ge=0.0, le=1.0)
    ambient_temp_c: float = 22.0
    dew_temp_c: float = 12.0
    occupancy_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    tariff_rate_usd_kwh: float = Field(default=0.14, ge=0.0)
    is_anomaly: bool = False
    quality_flag: str = "VALID"


class EnergyForecast(BaseModel):
    forecast_id: str
    building_id: str
    target_timestamp_utc: datetime
    predicted_kwh: float = Field(..., ge=0)
    lower_ci_kwh: float = Field(..., ge=0)
    upper_ci_kwh: float = Field(..., ge=0)
    model_version: str
    created_at_utc: datetime


class OptimizationRecommendation(BaseModel):
    rec_id: str
    building_id: str
    appliance_id: Optional[str] = None
    action_summary: str
    rationale: str
    recommended_setpoint_c: Optional[float] = None
    estimated_savings_kwh_day: float = Field(..., ge=0)
    estimated_cost_savings_usd_day: float = Field(..., ge=0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    risk_level: RiskLevel = RiskLevel.LOW
    policy_citations: list[str] = Field(default_factory=list)
    guardrail_passed: bool = True
    guardrail_notes: str = "Passed Responsible AI checks."
    approval_status: ApprovalStatus = ApprovalStatus.PENDING
    reviewed_by: Optional[str] = None
    reviewed_at_utc: Optional[datetime] = None
    rejection_reason: Optional[str] = None
    created_at_utc: datetime
