# Physical Turntable Anomalies

**Category**: anomalous

## Description

Anomalous scenario where physical disturbances are applied to the turntable during operation. The rotational speed swings between -95 and 141 deg/s due to external forces acting on the turntable. The OBC processor load remains pinned at 100% and temperature rises to 33.9 C, capturing the combined effect of physical perturbation and elevated system load.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
