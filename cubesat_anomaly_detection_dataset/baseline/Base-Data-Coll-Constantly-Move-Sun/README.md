# Base Data Coll Constantly Move Sun

**Category**: baseline

## Description

Baseline recording with the ADCS in FOLLOW_SOLAR mode using magnetorquers, while the sun lamp is continuously moved around the CubeSat. The magnetorquer driver toggles on and off as the controller attempts to track the changing sun position, capturing nominal sun-following behavior under constant illumination changes.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
