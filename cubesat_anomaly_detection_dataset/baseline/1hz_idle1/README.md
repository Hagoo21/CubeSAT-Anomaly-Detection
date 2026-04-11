# 1Hz Idle1

**Category**: baseline

## Description

Baseline idle recording with the ADCS in WHEEL_SET_DUTY_CYCLE mode but the reaction wheel duty cycle set to zero, so the satellite remains stationary. The magnetorquer driver is enabled but no active attitude control is performed, capturing nominal idle telemetry.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
