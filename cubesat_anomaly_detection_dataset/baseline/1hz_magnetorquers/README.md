# 1Hz Magnetorquers

**Category**: baseline

## Description

Baseline recording focused on magnetorquer operation. The ADCS is in STOP mode while the turntable is manually rotated, causing the solar and magnetic angles to sweep through a wide range (solar angle from 277 to 90 degrees). This captures the sensor response to external rotation without active attitude control.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
