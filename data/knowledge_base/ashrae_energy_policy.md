# ASHRAE & Corporate Building Energy Policy (ASHRAE-POL-2025)

## 1. Occupied vs. Unoccupied HVAC Temperature Setpoints
- During occupied business hours (08:00-18:00 weekdays), cooling setpoints must remain between **21.0°C and 25.5°C** (hard safety floor 19.0°C, ceiling 26.5°C) to preserve ASHRAE Standard 55 thermal comfort.
- During unoccupied periods (20:00-06:00 weekdays and weekends), apply an **unoccupied night setback** of **26.5°C** cooling / **16.5°C** heating and switch Air Handling Units (AHUs) to minimum ventilation or standby.
- Running AHUs at full daytime capacity during unoccupied hours wastes 35%-55% of daily HVAC electricity and must be flagged as an **off-hours scheduling fault**.

## 2. Lighting & Occupancy Controls
- Automated daylight harvesting and occupancy sensors should dim or switch off perimeter/office LED zones when occupancy drops below 15% for more than 20 minutes.

## 3. Responsible AI & Human Oversight
- No automated AI agent may directly alter BMS/SCADA setpoints or breaker states.
- All optimization proposals require facility engineer review and explicit approval in the HITL Operations Queue before dispatch.
