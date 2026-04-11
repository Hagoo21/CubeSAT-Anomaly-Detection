# Actuator Data Collection Obc Anomalies

**Category**: anomalous

## Description

Anomalous scenario where the OBC is placed under heavy computational load, driving the processor load to 100-155% and causing processor temperature to rise from 28.6 to 30.8 C. The ADCS is in STOP mode with the actuator switching between magnetorquers and reaction wheel, while rotational speed reaches up to 101 deg/s due to the OBC-induced disturbances.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
