# Magnetorquers Anomaly Hold

**Category**: anomalous

## Description

Anomalous scenario where the magnetorquer driver is toggled on and off while the ADCS is in STOP mode, simulating an unexpected magnetorquer activation anomaly. The rotational speed reaches -13 deg/s as the magnetorquers intermittently fire, causing unintended rotation of the satellite.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
