# 1Hz Charging

**Category**: baseline

## Description

Baseline recording of the CubeSat in a stationary, idle state while the battery charges under the sun lamp. The ADCS is in STOP mode with no actuators active, and the battery state of charge rises gradually from 75% to 77% over the session.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
