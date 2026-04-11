# 1Hz Reaction Wheel

**Category**: baseline

## Description

Baseline recording of reaction wheel operation. The ADCS transitions from STOP to WHEEL_SET_DUTY_CYCLE mode and the actuator switches from magnetorquers to the reaction wheel. The wheel duty cycle remains at zero throughout, capturing nominal reaction wheel subsystem behavior while the satellite rotates freely.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
