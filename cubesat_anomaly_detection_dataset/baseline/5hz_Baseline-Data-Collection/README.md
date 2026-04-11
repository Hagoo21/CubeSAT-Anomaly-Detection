# 5Hz Baseline Data Collection

**Category**: baseline

## Description

Higher-rate (5 Hz) baseline data collection with the ADCS in STOP mode and the reaction wheel selected as actuator but not actively driven. The satellite rotates freely on the turntable, with rotational speed reaching up to 105 deg/s, providing a dense baseline telemetry recording across all subsystems.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
