# Anomalous Step Up Down Hold

**Category**: anomalous

## Description

Anomalous scenario where the reaction wheel duty cycle is stepped up through increasing values (15, 25, 30, 50, 60, 70%), then stepped back down and held. The ADCS transitions from STOP to WHEEL_SET_DUTY_CYCLE mode, capturing the satellite's response to rapid duty cycle changes that simulate an actuator command anomaly.

## Files

- `raw_telemetry.csv` — Raw telemetry data recorded from COSMOS
- `parsed_telemetry/` — One CSV per signal with columns: `timestamp`, `value`
- `commands.csv` — Command log recorded from COSMOS

## Environment Setup

- **Turntable stabilization**: 3 weights on the turntable for stability
- **Magnets**: 10 cm away from the CubeSat
- **Sun lamp**: 30 cm away from the CubeSat
- **Lighting**: No natural lighting
