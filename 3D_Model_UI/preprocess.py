"""Convert XLSX telemetry + command logs to JSON for the 3D visualizer."""

import json, sys
from pathlib import Path
import pandas as pd

# Add parent dir so we can import parse_telemetry
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parse_telemetry import load_telemetry

DATA_DIR = Path(__file__).resolve().parent / "data"
TEL_DIR = Path(__file__).resolve().parent.parent / "telemetry"
CMD_DIR = Path(__file__).resolve().parent.parent / "commands"

SCENARIOS = {
    "idle1":             "idle",
    "manual_clockwise":  "manual_clockwise",
    "manual_ccw":        "manual_ccw",
    "reaction_wheel":    "reaction_wheel",
    "magnetorquers":     "magnetorquers",
    "charging":          "charging",
}

CMD_FILES = {
    "reaction_wheel": "reaction_wheel_cmd",
    "magnetorquers":  "magnetorquers_cmd",
}

# Columns to extract from each packet
ADCS_COLS = [
    "ADCS_MAGNETIC_ANGLE", "ADCS_SOLAR_ANGLE", "ADCS_ROTATIONAL_SPEED",
    "ADCS_WHEEL_SPEED", "ADCS_WHEEL_DUTY_CYCLE", "ADCS_TARGET_ATTITUDE",
    "ADCS_SOLAR_SENSOR_X_PLUS", "ADCS_SOLAR_SENSOR_Y_PLUS",
    "ADCS_SOLAR_SENSOR_X_MINUS", "ADCS_SOLAR_SENSOR_Y_MINUS",
]

EPS_COLS = [
    "EPS_BATTERY_STATE_OF_CHARGE", "EPS_BATTERY_TOTAL_VOLTAGE",
    "EPS_BATTERY_CURRENT", "EPS_BATTERY_TEMPERATURE",
    "EPS_BATTERY_1_VOLTAGE", "EPS_BATTERY_2_VOLTAGE",
    "EPS_3V3_LINE_VOLTAGE", "EPS_3V3_LINE_CURRENT",
    "EPS_5V_LINE_VOLTAGE", "EPS_5V_LINE_CURRENT",
    "EPS_INPUT_LINE_VOLTAGE", "EPS_INPUT_LINE_CURRENT",
    "EPS_SOLAR_PANEL_1_TEMPERATURE", "EPS_SOLAR_PANEL_2_TEMPERATURE",
]

# Short keys for JSON (saves file size)
KEY_MAP = {
    "ADCS_MAGNETIC_ANGLE": "magnetic_angle",
    "ADCS_SOLAR_ANGLE": "solar_angle",
    "ADCS_ROTATIONAL_SPEED": "rotational_speed",
    "ADCS_WHEEL_SPEED": "wheel_speed",
    "ADCS_WHEEL_DUTY_CYCLE": "wheel_duty_cycle",
    "ADCS_TARGET_ATTITUDE": "target_attitude",
    "ADCS_SOLAR_SENSOR_X_PLUS": "solar_x_plus",
    "ADCS_SOLAR_SENSOR_Y_PLUS": "solar_y_plus",
    "ADCS_SOLAR_SENSOR_X_MINUS": "solar_x_minus",
    "ADCS_SOLAR_SENSOR_Y_MINUS": "solar_y_minus",
    "EPS_BATTERY_STATE_OF_CHARGE": "battery_soc",
    "EPS_BATTERY_TOTAL_VOLTAGE": "battery_voltage",
    "EPS_BATTERY_CURRENT": "battery_current",
    "EPS_BATTERY_TEMPERATURE": "battery_temp",
    "EPS_BATTERY_1_VOLTAGE": "battery_1v",
    "EPS_BATTERY_2_VOLTAGE": "battery_2v",
    "EPS_3V3_LINE_VOLTAGE": "v3_3_voltage",
    "EPS_3V3_LINE_CURRENT": "v3_3_current",
    "EPS_5V_LINE_VOLTAGE": "v5_voltage",
    "EPS_5V_LINE_CURRENT": "v5_current",
    "EPS_INPUT_LINE_VOLTAGE": "input_voltage",
    "EPS_INPUT_LINE_CURRENT": "input_current",
    "EPS_SOLAR_PANEL_1_TEMPERATURE": "solar_panel_1_temp",
    "EPS_SOLAR_PANEL_2_TEMPERATURE": "solar_panel_2_temp",
}


def _match_scenario(filename):
    for key, name in SCENARIOS.items():
        if key in filename:
            return name
    return None


def _parse_commands(cmd_path, t0):
    df = pd.read_excel(cmd_path, header=None)
    rows = df[0].astype(str).tolist()

    commands = []
    i = 0
    while i < len(rows):
        line = rows[i].strip()
        if line.startswith("ESAT_COM10 ") and "PACKET_TIME" not in line:
            cmd_name = line.replace("ESAT_COM10 ", "")
            timestamp = None
            param_value = None
            j = i + 1
            while j < len(rows) and rows[j].strip() != "" and rows[j].strip() != "nan":
                r = rows[j].strip()
                if r.startswith("PACKET_TIMEFORMATTED:"):
                    ts_str = r.split(":", 1)[1].strip()
                    timestamp = pd.to_datetime(ts_str, errors="coerce")
                if r.startswith("PARAMETER_"):
                    param_value = r.split(":", 1)[1].strip()
                j += 1
            if timestamp is not None and t0 is not None:
                rel_t = (timestamp - t0).total_seconds()
                commands.append({
                    "t": round(rel_t, 1),
                    "name": cmd_name,
                    "value": param_value or "",
                })
            i = j
        else:
            i += 1
    return commands


def _num(val):
    try:
        v = float(val)
        return round(v, 3) if pd.notna(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _unwrap_angle(angles):
    """Unwrap a sequence of 0-360° angles into a continuous signal."""
    out = [angles[0]]
    for i in range(1, len(angles)):
        diff = angles[i] - angles[i - 1]
        # Shortest-arc correction
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        out.append(out[-1] + diff)
    return out


def _compute_integrated_yaw(frames):
    """Compute integrated_yaw from gyro + magnetometer for any dataset.

    Works generically:
    - Unwraps magnetic_angle to remove 360° jumps
    - Auto-detects whether rotational_speed needs sign inversion
      by correlating gyro-integrated deltas with unwrapped angle deltas
    - Integrates gyro for smooth rotation, blending with magnetometer
      to correct long-term drift (complementary filter)
    """
    mag_angles = [f.get("magnetic_angle", 0.0) for f in frames]
    rot_speeds = [f.get("rotational_speed", 0.0) for f in frames]

    # Step 1: Unwrap magnetometer angle
    unwrapped = _unwrap_angle(mag_angles)

    # Step 2: Auto-detect gyro sign convention
    # Correlate gyro-implied deltas with actual angle deltas
    corr_pos = 0.0
    corr_neg = 0.0
    for i in range(1, len(frames)):
        dt = frames[i]["t"] - frames[i - 1]["t"]
        if dt <= 0:
            continue
        angle_delta = unwrapped[i] - unwrapped[i - 1]
        gyro_delta = rot_speeds[i] * dt
        corr_pos += angle_delta * gyro_delta
        corr_neg += angle_delta * (-gyro_delta)
    sign = -1.0 if corr_neg > corr_pos else 1.0

    # Step 3: Integrate gyro with complementary filter blending toward
    # unwrapped magnetometer. Alpha controls how fast we correct drift:
    # 0 = pure gyro (drifts), 1 = pure magnetometer (wrapping issues at high rate).
    # Low alpha gives smooth rotation with gradual drift correction.
    alpha = 0.02  # blend 2% toward magnetometer each sample
    yaw = unwrapped[0]
    frames[0]["integrated_yaw"] = round(yaw, 2)

    for i in range(1, len(frames)):
        dt = frames[i]["t"] - frames[i - 1]["t"]
        # Gyro integration step
        yaw += sign * rot_speeds[i] * dt
        # Blend toward unwrapped magnetometer to correct drift
        mag_err = unwrapped[i] - yaw
        yaw += alpha * mag_err
        frames[i]["integrated_yaw"] = round(yaw, 2)


def process_scenario(tlm_path):
    scenario = _match_scenario(tlm_path.name)
    if scenario is None:
        print(f"  Skipping {tlm_path.name}")
        return

    print(f"  Processing {scenario} from {tlm_path.name}")
    pkts = load_telemetry(tlm_path)

    adcs = pkts.get("ADCS_PACKET")
    eps = pkts.get("EPS_PACKET")
    if adcs is None or eps is None:
        print(f"    Missing ADCS or EPS packet, skipping")
        return

    t0 = adcs["time"].min()
    adcs = adcs.sort_values("time").reset_index(drop=True)
    eps = eps.sort_values("time").reset_index(drop=True)

    adcs["_merge_key"] = adcs["time"]
    eps["_merge_key"] = eps["time"]

    eps_extract = ["_merge_key"] + [c for c in EPS_COLS if c in eps.columns]
    merged = pd.merge_asof(
        adcs.sort_values("_merge_key"),
        eps[eps_extract].sort_values("_merge_key"),
        on="_merge_key",
        direction="nearest",
    )

    all_cols = [c for c in ADCS_COLS if c in merged.columns] + \
               [c for c in EPS_COLS if c in merged.columns]

    frames = []
    for _, row in merged.iterrows():
        t = (row["time"] - t0).total_seconds()
        frame = {"t": round(t, 2)}
        for col in all_cols:
            frame[KEY_MAP[col]] = _num(row.get(col))
        frames.append(frame)

    # Compute integrated_yaw: a continuous unwrapped yaw angle for the 3D model.
    # Uses two data sources, handling any dataset generically:
    #   1. ADCS_MAGNETIC_ANGLE  — magnetometer heading (absolute, 0-360°, wraps)
    #   2. ADCS_ROTATIONAL_SPEED — gyroscope rate (deg/s, continuous)
    #
    # Strategy:
    #   - Unwrap magnetic_angle to remove 360° discontinuities
    #   - Auto-detect gyro sign convention by correlating with unwrapped angle
    #   - Integrate gyro rate for smooth inter-frame motion
    #   - Blend with unwrapped magnetometer to prevent gyro drift
    if len(frames) >= 2:
        _compute_integrated_yaw(frames)
    elif frames:
        frames[0]["integrated_yaw"] = frames[0].get("magnetic_angle", 0.0)

    # Parse commands
    commands = []
    cmd_key = CMD_FILES.get(scenario)
    if cmd_key:
        for cf in CMD_DIR.glob("*.xlsx"):
            if cmd_key in cf.name:
                commands = _parse_commands(cf, t0)
                print(f"    Found {len(commands)} commands from {cf.name}")
                break

    # Signal metadata for the UI (name, unit, min, max)
    signals = {}
    for col in all_cols:
        key = KEY_MAP[col]
        vals = [f[key] for f in frames]
        signals[key] = {
            "label": col.replace("ADCS_", "").replace("EPS_", "").replace("_", " ").title(),
            "min": round(min(vals), 2),
            "max": round(max(vals), 2),
        }
    # Add integrated_yaw to signals
    if frames and "integrated_yaw" in frames[0]:
        yaw_vals = [f["integrated_yaw"] for f in frames]
        signals["integrated_yaw"] = {
            "label": "Integrated Yaw (Gyro)",
            "min": round(min(yaw_vals), 2),
            "max": round(max(yaw_vals), 2),
        }

    # Compute sample frequency
    if len(frames) > 1:
        duration = frames[-1]["t"] - frames[0]["t"]
        freq_hz = round((len(frames) - 1) / duration, 2) if duration > 0 else 0
    else:
        freq_hz = 0

    output = {
        "scenario": scenario,
        "frequency_hz": freq_hz,
        "signals": signals,
        "frames": frames,
        "commands": commands,
    }

    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"{scenario}.json"
    with open(out_path, "w") as f:
        json.dump(output, f)
    print(f"    -> {out_path.name} ({len(frames)} frames, {len(commands)} cmds, {len(signals)} signals)")


if __name__ == "__main__":
    print("Preprocessing telemetry -> JSON")
    for tlm in sorted(TEL_DIR.glob("*.xlsx")):
        process_scenario(tlm)
    print("\nDone!")
