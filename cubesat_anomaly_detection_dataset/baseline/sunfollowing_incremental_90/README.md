# Sunfollowing Incremental 90

**Category**: baseline

## Description

Baseline recording where the ADCS transitions from STOP to FOLLOW_SOLAR mode with the target attitude incrementally changed in 90-degree steps (0 to 270 degrees). The magnetorquer driver activates as the controller tracks each new setpoint, capturing nominal sun-following behavior across multiple commanded orientations.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
