# Base Data Coll Move Sun 90

**Category**: baseline

## Description

Baseline recording with the ADCS in FOLLOW_SOLAR mode using magnetorquers, where the sun lamp is moved to a 90-degree offset position. The target attitude shifts between 270 and 0 degrees as the controller holds the satellite's orientation toward the lamp, capturing nominal sun-following behavior at a fixed offset.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
