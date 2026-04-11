# Anomalous Step Up Dutycycle Hold

**Category**: anomalous

## Description

Anomalous scenario where the reaction wheel duty cycle is stepped up (25, 40, 50%) and held at each level. The rotational speed increases to 27 deg/s as the duty cycle ramps up, capturing the satellite's response to an abnormal duty cycle escalation pattern.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
