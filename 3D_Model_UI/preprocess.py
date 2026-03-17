"""Convert XLSX telemetry + command logs to JSON for the 3D visualizer.

Also scores each frame with the ML anomaly detection models (if available)
so that recording playback shows anomaly highlights identically to live mode.
"""

import json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add parent dir so we can import parse_telemetry and ml_pipeline
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from parse_telemetry import load_telemetry

MAIN_JS = Path(__file__).resolve().parent / "main.js"
DATA_DIR = Path(__file__).resolve().parent / "data"
BASELINE_TEL_DIR = Path(__file__).resolve().parent.parent / "data" / "telemetry" / "baseline"
ANOMALOUS_TEL_DIR = Path(__file__).resolve().parent.parent / "data" / "telemetry" / "anomalous"
CMD_DIR = Path(__file__).resolve().parent.parent / "data" / "commands"

# Legacy name overrides (filename stem -> scenario name) for backwards compat
_NAME_OVERRIDES = {
    "idle1": "idle",
}


def _auto_scenario_name(filename):
    """Derive a clean scenario name from an xlsx filename."""
    # Strip _tlm.xlsx suffix
    name = filename.replace("_tlm.xlsx", "")
    # Check legacy overrides first
    if name in _NAME_OVERRIDES:
        return _NAME_OVERRIDES[name]
    # Strip frequency prefixes like 1hz_, 5hz_
    name = re.sub(r"^\d+[hH]z_", "", name)
    if name in _NAME_OVERRIDES:
        return _NAME_OVERRIDES[name]
    # Replace hyphens with underscores, lowercase
    name = name.replace("-", "_").lower()
    # Strip common filler prefixes
    name = re.sub(r"^base_data_coll(ection)?_", "", name)
    name = re.sub(r"^actuator_data_collection_", "", name)
    name = re.sub(r"^physical_", "", name)
    return name


def _find_cmd_file(tlm_path):
    """Find matching command xlsx by replacing _tlm with _cmd in the filename."""
    cmd_name = tlm_path.name.replace("_tlm.xlsx", "_cmd.xlsx")
    cmd_path = CMD_DIR / cmd_name
    if cmd_path.exists():
        return cmd_path
    return None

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




def _parse_commands(cmd_path, t0):
    df = pd.read_excel(cmd_path, header=None)
    rows = df[0].astype(str).tolist()

    commands = []
    i = 0
    while i < len(rows):
        line = rows[i].strip()
        if line.startswith("ESAT_COM") and " " in line and "PACKET_TIME" not in line:
            cmd_name = line.split(" ", 1)[1]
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
    """Unwrap a sequence of 0-360 angles into a continuous signal."""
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
    """Compute integrated_yaw from gyro + magnetometer for any dataset."""
    mag_angles = [f.get("magnetic_angle", 0.0) for f in frames]
    rot_speeds = [f.get("rotational_speed", 0.0) for f in frames]

    # Step 1: Unwrap magnetometer angle
    unwrapped = _unwrap_angle(mag_angles)

    # Step 2: Auto-detect gyro sign convention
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

    # Step 3: Complementary filter
    alpha = 0.02
    yaw = unwrapped[0]
    frames[0]["integrated_yaw"] = round(yaw, 2)

    for i in range(1, len(frames)):
        dt = frames[i]["t"] - frames[i - 1]["t"]
        yaw += sign * rot_speeds[i] * dt
        mag_err = unwrapped[i] - yaw
        yaw += alpha * mag_err
        frames[i]["integrated_yaw"] = round(yaw, 2)


def _score_frames_with_ml(frames, tlm_path):
    """Score frames with ML models and bake anomaly fields into each frame.

    Adds adcs_anomaly_score, eps_anomaly_score, and anomaly_level to each frame.
    Also computes SHAP-based shap_regions for anomaly traceability.
    Falls back to all-zeros if ML models aren't available.

    Returns list of shap_regions (may be empty).
    """
    try:
        from ml_pipeline.live_inference import (
            load_models,
            score_rows_proba,
            determine_alert_level,
        )
        from ml_pipeline.data_loader import PACKET_FEATURE_MAP, get_packet_df
        from ml_pipeline.feature_engineering import prepare_for_training

        bundles = load_models(exit_on_error=False)
    except (ImportError, FileNotFoundError) as e:
        print(f"    ML scoring unavailable ({e}), setting scores to 0")
        for f in frames:
            f["adcs_anomaly_score"] = 0.0
            f["eps_anomaly_score"] = 0.0
            f["anomaly_level"] = "NOMINAL"
        return []

    # Load raw telemetry for ML scoring (needs full columns, not just the subset)
    df_raw = pd.read_excel(tlm_path, header=2)

    # Score ADCS rows
    adcs_probs = score_rows_proba(df_raw, bundles, "ADCS_PACKET")
    # Score EPS rows
    eps_probs = score_rows_proba(df_raw, bundles, "EPS_PACKET")

    # The ADCS rows in df_raw correspond to merged frames (since we merge ADCS+EPS
    # by time in process_scenario). Map ADCS scores to frames by position.
    n_frames = len(frames)
    n_adcs = len(adcs_probs)
    n_eps = len(eps_probs)

    for i, f in enumerate(frames):
        # Map frame index to ADCS/EPS score index (they may have different counts)
        adcs_idx = int(i * n_adcs / n_frames) if n_adcs > 0 else -1
        eps_idx = int(i * n_eps / n_frames) if n_eps > 0 else -1

        adcs_score = float(adcs_probs[min(adcs_idx, n_adcs - 1)]) if adcs_idx >= 0 else 0.0
        eps_score = float(eps_probs[min(eps_idx, n_eps - 1)]) if eps_idx >= 0 else 0.0

        f["adcs_anomaly_score"] = round(adcs_score, 4)
        f["eps_anomaly_score"] = round(eps_score, 4)

        # Determine per-frame alert level using ADCS XGBoost threshold.
        # EPS model has no discriminative power for these fault types,
        # so alerting is driven by ADCS alone.
        adcs_threshold = bundles.get("ADCS_PACKET", {}).get("xgb", {}).get("threshold", 0.5) if "ADCS_PACKET" in bundles else 0.5

        if adcs_score >= adcs_threshold:
            f["anomaly_level"] = "HIGH"
        else:
            f["anomaly_level"] = "NOMINAL"

    scored_count = sum(1 for f in frames if f["anomaly_level"] != "NOMINAL")
    print(f"    ML scoring: {scored_count}/{n_frames} frames flagged")

    # Compute SHAP values for ADCS anomaly traceability
    shap_regions = []
    if scored_count > 0 and "ADCS_PACKET" in bundles and n_adcs > 0:
        try:
            import shap
            from ml_pipeline.shap_utils import get_top_shap

            bundle_xgb = bundles["ADCS_PACKET"]["xgb"]

            # Rebuild X_xgb for SHAP (same pipeline as score_rows_proba)
            df_tmp = df_raw.copy()
            df_tmp["label"] = 0
            df_tmp["session"] = "live"
            sub = get_packet_df(df_tmp, "ADCS_PACKET")
            X_xgb, _, _, _, _ = prepare_for_training(
                sub.copy(),
                packet_type="ADCS_PACKET",
                baseline_values=bundle_xgb.get("baseline_values"),
                imputer=bundle_xgb["imputer"],
                label_encoders=bundle_xgb.get("label_encoders"),
                feature_cols_order=bundle_xgb["feature_cols"],
                is_training=False,
            )

            explainer = shap.TreeExplainer(bundle_xgb["model"])
            shap_values = explainer.shap_values(X_xgb)
            feature_names = bundle_xgb["feature_cols"]

            # Build shap_regions: contiguous runs of anomaly_level == "HIGH"
            region_start = None
            region_shap_indices = []

            for i, f in enumerate(frames):
                adcs_idx = int(i * n_adcs / n_frames) if n_adcs > 0 else -1
                adcs_idx = min(adcs_idx, n_adcs - 1) if adcs_idx >= 0 else -1

                if f["anomaly_level"] == "HIGH":
                    if region_start is None:
                        region_start = f["t"]
                        region_shap_indices = []
                    if adcs_idx >= 0:
                        region_shap_indices.append(adcs_idx)
                else:
                    if region_start is not None:
                        if region_shap_indices:
                            region_shap_matrix = shap_values[region_shap_indices]
                            top = get_top_shap(region_shap_matrix, feature_names, top_n=5)
                        else:
                            top = []
                        shap_regions.append({
                            "start_t": round(region_start, 2),
                            "end_t": round(frames[i - 1]["t"], 2),
                            "top_features": top,
                        })
                        region_start = None

            # Close final open region
            if region_start is not None and region_shap_indices:
                region_shap_matrix = shap_values[region_shap_indices]
                top = get_top_shap(region_shap_matrix, feature_names, top_n=5)
                shap_regions.append({
                    "start_t": round(region_start, 2),
                    "end_t": round(frames[-1]["t"], 2),
                    "top_features": top,
                })

            print(f"    SHAP: {len(shap_regions)} anomaly regions with traceability")
        except Exception as e:
            print(f"    SHAP computation failed ({e}), skipping traceability")

    return shap_regions


def process_scenario(tlm_path, scenario_name=None, category="baseline"):
    scenario = scenario_name or _auto_scenario_name(tlm_path.name)
    if not scenario:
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

    # Compute integrated_yaw
    if len(frames) >= 2:
        _compute_integrated_yaw(frames)
    elif frames:
        frames[0]["integrated_yaw"] = frames[0].get("magnetic_angle", 0.0)

    # ML anomaly scoring
    shap_regions = _score_frames_with_ml(frames, tlm_path)

    # Parse commands (auto-detect matching _cmd.xlsx)
    commands = []
    cmd_path = _find_cmd_file(tlm_path)
    if cmd_path:
        commands = _parse_commands(cmd_path, t0)
        print(f"    Found {len(commands)} commands from {cmd_path.name}")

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
    # Add anomaly score signals
    signals["adcs_anomaly_score"] = {
        "label": "ADCS Anomaly Score",
        "min": 0,
        "max": 1,
    }
    signals["eps_anomaly_score"] = {
        "label": "EPS Anomaly Score",
        "min": 0,
        "max": 1,
    }

    # Compute sample frequency
    if len(frames) > 1:
        duration = frames[-1]["t"] - frames[0]["t"]
        freq_hz = round((len(frames) - 1) / duration, 2) if duration > 0 else 0
    else:
        freq_hz = 0

    output = {
        "scenario": scenario,
        "category": category,
        "frequency_hz": freq_hz,
        "signals": signals,
        "frames": frames,
        "commands": commands,
        "shap_regions": shap_regions,
    }

    DATA_DIR.mkdir(exist_ok=True)
    out_path = DATA_DIR / f"{scenario}.json"
    with open(out_path, "w") as f:
        json.dump(output, f)
    print(f"    -> {out_path.name} ({len(frames)} frames, {len(commands)} cmds, {len(signals)} signals)")


def _update_main_js():
    """Scan data/ for generated JSONs and update the scenario lists in main.js."""
    baseline_names = []
    anomalous_names = []

    for json_file in sorted(DATA_DIR.glob("*.json")):
        with open(json_file) as f:
            data = json.load(f)
        name = data["scenario"]
        if data.get("category") == "anomalous":
            anomalous_names.append(name)
        else:
            baseline_names.append(name)

    # Build JS array strings
    baseline_js = "const BASELINE_SCENARIOS = [\n" + \
        "".join(f'  "{n}",\n' for n in baseline_names) + "];"
    anomalous_js = "const ANOMALOUS_SCENARIOS = [\n" + \
        "".join(f'  {{ value: "{n}", label: "{n.replace("_", " ").title()}" }},\n'
                for n in anomalous_names) + "];"

    js_text = MAIN_JS.read_text(encoding="utf-8")

    # Replace BASELINE_SCENARIOS array
    js_text = re.sub(
        r"const BASELINE_SCENARIOS = \[.*?\];",
        baseline_js,
        js_text,
        flags=re.DOTALL,
    )
    # Replace ANOMALOUS_SCENARIOS array
    js_text = re.sub(
        r"const ANOMALOUS_SCENARIOS = \[.*?\];",
        anomalous_js,
        js_text,
        flags=re.DOTALL,
    )

    MAIN_JS.write_text(js_text, encoding="utf-8")
    print(f"\nUpdated main.js: {len(baseline_names)} baseline, {len(anomalous_names)} anomalous scenarios")
    print(f"  Baseline:  {baseline_names}")
    print(f"  Anomalous: {anomalous_names}")


if __name__ == "__main__":
    import argparse as _ap
    _parser = _ap.ArgumentParser(description="Preprocess telemetry XLSX -> JSON")
    _parser.add_argument("files", nargs="*", help="Specific xlsx files to process (default: all)")
    _args = _parser.parse_args()

    print("Preprocessing telemetry -> JSON")

    generated_scenarios = set()

    if _args.files:
        for f in _args.files:
            tlm = Path(f)
            if not tlm.exists():
                print(f"  File not found: {f}")
                continue
            name = _auto_scenario_name(tlm.name)
            generated_scenarios.add(name)
            process_scenario(tlm)
    else:
        # Process all baseline telemetry
        for tlm in sorted(BASELINE_TEL_DIR.glob("*.xlsx")):
            name = _auto_scenario_name(tlm.name)
            generated_scenarios.add(name)
            process_scenario(tlm)

        # Process all anomalous telemetry
        for tlm in sorted(ANOMALOUS_TEL_DIR.glob("*.xlsx")):
            name = _auto_scenario_name(tlm.name)
            generated_scenarios.add(name)
            process_scenario(tlm, category="anomalous")

        # Remove stale JSON files that no longer have a source xlsx
        for old_json in DATA_DIR.glob("*.json"):
            if old_json.stem not in generated_scenarios:
                # Check if it's a manually created file (e.g. live recording) — keep it
                try:
                    with open(old_json) as _f:
                        cat = json.load(_f).get("category", "")
                    if cat not in ("baseline", "anomalous"):
                        print(f"  Keeping non-generated {old_json.name} (category: {cat!r})")
                        continue
                except (json.JSONDecodeError, KeyError):
                    print(f"  Keeping unrecognized {old_json.name}")
                    continue
                print(f"  Removing stale {old_json.name}")
                old_json.unlink()

    # Auto-update main.js scenario lists from generated JSONs
    _update_main_js()

    print("\nDone!")
