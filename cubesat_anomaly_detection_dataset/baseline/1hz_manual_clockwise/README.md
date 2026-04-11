# 1Hz Manual Clockwise

**Category**: baseline

## Description

Baseline recording where the turntable is manually rotated clockwise. The ADCS is in WHEEL_SET_DUTY_CYCLE mode with zero duty cycle and the magnetorquer driver enabled, capturing sensor response to externally induced clockwise rotation.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
