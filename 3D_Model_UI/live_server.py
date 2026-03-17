"""WebSocket bridge: polls COSMOS JSON-RPC API, scores anomalies with ML models,
and streams enriched telemetry to the 3D visualizer."""

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from collections import deque

import requests
import websockets

# Reuse KEY_MAP from preprocess so field names stay consistent
from preprocess import KEY_MAP
from preprocess import _update_main_js

# Add project root so ml_pipeline imports work
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import pandas as pd
from ml_pipeline.live_inference import (
    load_models,
    score_dataframe,
    score_rows_proba,
    determine_alert_level,
)
from ml_pipeline.data_loader import get_packet_df
from ml_pipeline.feature_engineering import prepare_for_training

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("live")

COSMOS_URL = "http://127.0.0.1:7777"
RPC_TIMEOUT = 2  # seconds

# Build signal metadata (labels + placeholder min/max — browser updates dynamically)
SIGNALS = {}
for cosmos_name, short_key in KEY_MAP.items():
    label = cosmos_name.replace("ADCS_", "").replace("EPS_", "").replace("_", " ").title()
    SIGNALS[short_key] = {"label": label, "min": 0, "max": 100}
SIGNALS["integrated_yaw"] = {"label": "Integrated Yaw (Gyro)", "min": 0, "max": 360}
SIGNALS["adcs_anomaly_score"] = {"label": "ADCS Anomaly Score", "min": 0, "max": 1}
SIGNALS["eps_anomaly_score"] = {"label": "EPS Anomaly Score", "min": 0, "max": 1}


# ─── ML Model Loading ──────────────────────────────────────────────────────────

_ml_bundles = None
_shap_explainer = None


def init_ml_models():
    """Load ML model bundles at startup. Non-fatal if models are missing."""
    global _ml_bundles, _shap_explainer
    try:
        _ml_bundles = load_models(exit_on_error=False)
        log.info(f"ML models loaded: {list(_ml_bundles.keys())}")
    except FileNotFoundError as e:
        log.warning(f"ML models not available: {e}")
        log.warning("Anomaly scoring disabled — run train_xgboost.py and train_isolation_forest.py first.")
        _ml_bundles = None
        return

    if _ml_bundles and "ADCS_PACKET" in _ml_bundles:
        try:
            import shap
            _shap_explainer = shap.TreeExplainer(_ml_bundles["ADCS_PACKET"]["xgb"]["model"])
            log.info("SHAP explainer ready for ADCS")
        except Exception as e:
            log.warning(f"SHAP explainer init failed: {e}")
            _shap_explainer = None


# ─── COSMOS JSON-RPC helpers ────────────────────────────────────────────────────

_rpc_id = 0
_config = {"password": None}

def cosmos_rpc(method, params):
    """Send a JSON-RPC 2.0 request to COSMOS CmdTlmServer."""
    global _rpc_id
    _rpc_id += 1
    payload = {"jsonrpc": "2.0", "method": method, "params": params, "id": _rpc_id}
    headers = {
        "Content-Type": "application/json-rpc",
        "X-Csrf-Token": "0",
    }
    if _config["password"]:
        headers["Authorization"] = _config["password"]
    resp = requests.post(COSMOS_URL, data=json.dumps(payload), headers=headers, timeout=RPC_TIMEOUT)
    resp.raise_for_status()
    result = resp.json()
    if "error" in result:
        raise RuntimeError(result["error"])
    return result["result"]


def _num(val):
    try:
        return round(float(val), 3)
    except (TypeError, ValueError):
        return 0.0


# ─── ML Scoring Buffer ─────────────────────────────────────────────────────────

# Keep a rolling buffer of raw COSMOS frames (with full column names) for scoring
SCORE_BUFFER_SIZE = 20
_raw_adcs_buffer = deque(maxlen=SCORE_BUFFER_SIZE)
_raw_eps_buffer = deque(maxlen=SCORE_BUFFER_SIZE)


def build_raw_row(cosmos_packet_data, packet_type_name):
    """Convert COSMOS get_tlm_packet response to a dict with original column names + PACKET."""
    row = {"PACKET": packet_type_name}
    for item_name, value, *_ in cosmos_packet_data:
        row[item_name] = _num(value)
    return row


def score_live_frame(adcs_raw_data, eps_raw_data):
    """Score the latest buffered frames and return anomaly scores + alert level.

    Returns dict with adcs_anomaly_score, eps_anomaly_score, anomaly_level, shap_top.
    """
    if _ml_bundles is None:
        return {"adcs_anomaly_score": 0.0, "eps_anomaly_score": 0.0, "anomaly_level": "NOMINAL", "shap_top": []}

    # Build ADCS row and add to buffer
    adcs_row = build_raw_row(adcs_raw_data, "ADCS_PACKET")
    _raw_adcs_buffer.append(adcs_row)

    # Build EPS row and add to buffer
    eps_row = build_raw_row(eps_raw_data, "EPS_PACKET")
    _raw_eps_buffer.append(eps_row)

    # Build combined DataFrame (both packet types) from buffers
    all_rows = list(_raw_adcs_buffer) + list(_raw_eps_buffer)
    df_raw = pd.DataFrame(all_rows)

    # Score using per-row probabilities — use last row (most complete rolling features)
    try:
        adcs_probs = score_rows_proba(df_raw, _ml_bundles, "ADCS_PACKET")
        eps_probs = score_rows_proba(df_raw, _ml_bundles, "EPS_PACKET")

        adcs_score = float(adcs_probs[-1]) if len(adcs_probs) > 0 else 0.0
        eps_score = float(eps_probs[-1]) if len(eps_probs) > 0 else 0.0

        adcs_thresh = _ml_bundles.get("ADCS_PACKET", {}).get("xgb", {}).get("threshold", 0.5)
        WARNING_THRESH = 0.55
        if adcs_score >= adcs_thresh:
            alert_level = "HIGH"
        elif adcs_score >= WARNING_THRESH:
            alert_level = "WARNING"
        else:
            alert_level = "NOMINAL"

        # Debug: log ADCS score so we can see what the model is producing
        if adcs_score > 0.1:
            log.info(f"ADCS score={adcs_score:.4f} (thresh={adcs_thresh:.3f}) buf={len(_raw_adcs_buffer)} rows={len(adcs_probs)} alert={alert_level}")

        result = {
            "adcs_anomaly_score": round(adcs_score, 4),
            "eps_anomaly_score": round(eps_score, 4),
            "anomaly_level": alert_level,
            "shap_top": [],
        }

        # If anomalous and SHAP explainer available, compute SHAP for latest row
        if alert_level == "HIGH" and _shap_explainer is not None:
            try:
                from ml_pipeline.shap_utils import get_top_shap

                bundle_xgb = _ml_bundles["ADCS_PACKET"]["xgb"]
                df_tmp = df_raw.copy()
                df_tmp["label"] = 0
                df_tmp["session"] = "live"
                sub = get_packet_df(df_tmp, "ADCS_PACKET")
                if len(sub) > 0:
                    X_xgb, _, _, _, _ = prepare_for_training(
                        sub.copy(),
                        packet_type="ADCS_PACKET",
                        baseline_values=bundle_xgb.get("baseline_values"),
                        imputer=bundle_xgb["imputer"],
                        label_encoders=bundle_xgb.get("label_encoders"),
                        feature_cols_order=bundle_xgb["feature_cols"],
                        is_training=False,
                    )
                    sv = _shap_explainer.shap_values(X_xgb[-1:])
                    feature_names = bundle_xgb["feature_cols"]
                    result["shap_top"] = get_top_shap(sv, feature_names, top_n=5)
            except Exception as e:
                log.debug(f"SHAP error: {e}")

        return result
    except Exception as e:
        log.debug(f"ML scoring error: {e}")
        return {"adcs_anomaly_score": 0.0, "eps_anomaly_score": 0.0, "anomaly_level": "NOMINAL", "shap_top": []}


# ─── Streaming complementary filter (same algorithm as preprocess.py) ───────────

class YawFilter:
    """Incremental complementary filter for integrated_yaw."""

    ALPHA = 0.02  # blend toward magnetometer each sample
    CALIBRATION_SAMPLES = 10  # samples before enabling gyro blending

    def __init__(self):
        self.yaw = None
        self.prev_mag = None
        self.prev_unwrapped = None
        self.prev_t = None
        self.sign = 1.0
        self.corr_pos = 0.0
        self.corr_neg = 0.0
        self.n = 0

    def update(self, mag_angle, rot_speed, t):
        """Process one sample, return integrated_yaw."""
        if self.yaw is None:
            # First sample
            self.yaw = mag_angle
            self.prev_mag = mag_angle
            self.prev_unwrapped = mag_angle
            self.prev_t = t
            self.n = 1
            return round(self.yaw, 2)

        # Unwrap magnetometer
        diff = mag_angle - self.prev_mag
        if diff > 180:
            diff -= 360
        elif diff < -180:
            diff += 360
        unwrapped = self.prev_unwrapped + diff
        self.prev_mag = mag_angle
        self.prev_unwrapped = unwrapped

        dt = t - self.prev_t
        self.prev_t = t
        self.n += 1

        if dt <= 0:
            self.yaw = unwrapped
            return round(self.yaw, 2)

        # Accumulate correlation for sign detection
        angle_delta = unwrapped - (self.prev_unwrapped - diff)  # same as diff after unwrap
        gyro_delta = rot_speed * dt
        self.corr_pos += angle_delta * gyro_delta
        self.corr_neg += angle_delta * (-gyro_delta)

        if self.n <= self.CALIBRATION_SAMPLES:
            # During calibration, use pure magnetometer
            self.yaw = unwrapped
            if self.n == self.CALIBRATION_SAMPLES:
                self.sign = -1.0 if self.corr_neg > self.corr_pos else 1.0
                log.info(f"Gyro sign detected: {self.sign:+.0f}")
        else:
            # Complementary filter: integrate gyro + blend toward magnetometer
            self.yaw += self.sign * rot_speed * dt
            mag_err = unwrapped - self.yaw
            self.yaw += self.ALPHA * mag_err

        return round(self.yaw, 2)


# ─── Recording xlsx export ─────────────────────────────────────────────────────

# Global recording buffer (one recording at a time)
_rec_buffer = {
    "active": False,
    "raw_packets": [],   # [(packet_type, raw_cosmos_data), ...]
    "commands": [],      # [{"name": str, "value": str}, ...]
    "target": "",
}


def _extract_anomaly_windows(frames):
    """Extract (start_elapsed_s, end_elapsed_s) windows from manual_anomaly flags on frames."""
    windows = []
    in_window = False
    win_start = 0.0
    win_end = 0.0
    for fr in frames:
        if fr.get("manual_anomaly"):
            if not in_window:
                win_start = fr["t"]
                in_window = True
            win_end = fr["t"]
        else:
            if in_window:
                windows.append((round(win_start, 2), round(win_end, 2)))
                in_window = False
    if in_window:
        windows.append((round(win_start, 2), round(win_end, 2)))
    return windows


def export_recording_xlsx(recording_data):
    """Export buffered raw COSMOS packets as xlsx for ML training."""
    if not _rec_buffer["raw_packets"]:
        log.info("No raw packets buffered — skipping xlsx export")
        return

    import openpyxl

    name = recording_data.get("scenario", "recording")
    category = recording_data.get("category", "baseline")
    target = _rec_buffer["target"]

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if category == "anomalous":
        tlm_dir = os.path.join(base_dir, "data", "telemetry", "anomalous")
    else:
        tlm_dir = os.path.join(base_dir, "data", "telemetry", "baseline")
    os.makedirs(tlm_dir, exist_ok=True)

    # Collect all column names and build rows
    all_columns = set()
    rows = []
    for pkt_type, raw_data in _rec_buffer["raw_packets"]:
        row = {"TARGET": target, "PACKET": pkt_type}
        for item_name, value, *_ in raw_data:
            row[item_name] = value
            all_columns.add(item_name)
        rows.append(row)

    col_order = ["TARGET", "PACKET"] + sorted(all_columns - {"TARGET", "PACKET"})

    # Write xlsx matching COSMOS export format (header at row index 2)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.cell(row=1, column=1, value=f"live_recording_{name}")
    # Row 2: empty
    for ci, col in enumerate(col_order, 1):
        ws.cell(row=3, column=ci, value=col)
    for ri, row in enumerate(rows, 4):
        for ci, col in enumerate(col_order, 1):
            val = row.get(col)
            if val is not None:
                ws.cell(row=ri, column=ci, value=val)

    tlm_path = os.path.join(tlm_dir, f"{name}_tlm.xlsx")
    wb.save(tlm_path)
    log.info(f"Telemetry xlsx: {tlm_path} ({len(rows)} packets)")

    # Extract anomaly windows from manual_anomaly flags and write metadata sidecar
    anomaly_windows = _extract_anomaly_windows(recording_data.get("frames", []))
    meta = {
        "session": name,
        "label": 1 if category == "anomalous" else 0,
        "anomaly_windows": anomaly_windows,
    }
    meta_path = os.path.join(tlm_dir, f"{name}_meta.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    if anomaly_windows:
        log.info(f"Anomaly windows: {anomaly_windows}")
    log.info(f"Metadata: {meta_path}")

    # Export commands
    if _rec_buffer["commands"]:
        cmd_dir = os.path.join(base_dir, "data", "commands")
        os.makedirs(cmd_dir, exist_ok=True)

        wb_cmd = openpyxl.Workbook()
        ws_cmd = wb_cmd.active
        ws_cmd.cell(row=1, column=1, value=f"live_recording_{name}_commands")
        cmd_cols = ["TARGET", "COMMAND", "VALUE"]
        for ci, col in enumerate(cmd_cols, 1):
            ws_cmd.cell(row=3, column=ci, value=col)
        for ri, cmd in enumerate(_rec_buffer["commands"], 4):
            ws_cmd.cell(row=ri, column=1, value=target)
            ws_cmd.cell(row=ri, column=2, value=cmd["name"])
            ws_cmd.cell(row=ri, column=3, value=cmd["value"])

        cmd_path = os.path.join(cmd_dir, f"{name}_cmd.xlsx")
        wb_cmd.save(cmd_path)
        log.info(f"Command xlsx: {cmd_path} ({len(_rec_buffer['commands'])} commands)")

    # Clear buffer
    _rec_buffer["raw_packets"] = []
    _rec_buffer["commands"] = []


# ─── WebSocket server ───────────────────────────────────────────────────────────

CLIENTS = set()


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def save_recording(recording_data):
    """Save a recording JSON to the data/ folder, export xlsx for ML training, and update main.js."""
    name = recording_data.get("scenario", "recording")
    os.makedirs(DATA_DIR, exist_ok=True)
    out_path = os.path.join(DATA_DIR, f"{name}.json")
    with open(out_path, "w") as f:
        json.dump(recording_data, f)
    log.info(f"Recording saved: {out_path} ({len(recording_data.get('frames', []))} frames)")
    # Export xlsx for ML training
    try:
        export_recording_xlsx(recording_data)
    except Exception as e:
        log.warning(f"xlsx export failed: {e}")
    _rec_buffer["active"] = False
    # Update main.js scenario lists so the recording appears in the dropdown
    try:
        _update_main_js()
    except Exception as e:
        log.warning(f"Failed to update main.js scenario lists: {e}")
    return out_path


async def handler(ws, target):
    """Per-client WebSocket handler: sends signals then streams frames."""
    CLIENTS.add(ws)
    _rec_buffer["target"] = target
    log.info(f"Client connected ({len(CLIENTS)} total)")

    # Listen for client messages (start/stop recording)
    async def recv_loop():
        try:
            async for raw_msg in ws:
                try:
                    msg = json.loads(raw_msg)
                    if msg.get("type") == "start_recording":
                        _rec_buffer["active"] = True
                        _rec_buffer["raw_packets"] = []
                        _rec_buffer["commands"] = []
                        log.info("Recording: buffering raw COSMOS data for xlsx export")
                    elif msg.get("type") == "stop_recording":
                        _rec_buffer["active"] = False
                        log.info(f"Recording stopped: {len(_rec_buffer['raw_packets'])} packets buffered")
                except json.JSONDecodeError:
                    pass
        except websockets.ConnectionClosed:
            pass

    recv_task = asyncio.create_task(recv_loop())

    try:
        # Send signal metadata
        await ws.send(json.dumps({"type": "signals", "signals": SIGNALS}))

        yaw_filter = YawFilter()
        t0 = time.monotonic()
        backoff = 1.0
        prev_telemetry = None  # for duplicate detection
        cmd_polling_enabled = True
        # Seed with current command so we don't fire a stale command on connect
        try:
            seed = cosmos_rpc("get_cmd_time", [target])
            last_cmd_name = seed[1]
            last_cmd_time = (seed[2], seed[3])
        except Exception:
            last_cmd_name = None
            last_cmd_time = None

        while True:
            try:
                # Fetch raw COSMOS data (keep raw for ML scoring)
                adcs_raw = cosmos_rpc("get_tlm_packet", [target, "ADCS_PACKET"])
                eps_raw = cosmos_rpc("get_tlm_packet", [target, "EPS_PACKET"])

                # Buffer raw packets for xlsx export (before duplicate filter)
                if _rec_buffer["active"]:
                    _rec_buffer["raw_packets"].append(("ADCS_PACKET", adcs_raw))
                    _rec_buffer["raw_packets"].append(("EPS_PACKET", eps_raw))

                # Build display frame with short keys
                frame = {}
                for item_name, value, *_ in adcs_raw:
                    if item_name in KEY_MAP:
                        frame[KEY_MAP[item_name]] = _num(value)
                for item_name, value, *_ in eps_raw:
                    if item_name in KEY_MAP:
                        frame[KEY_MAP[item_name]] = _num(value)

                # Skip if telemetry hasn't changed (COSMOS returns cached packet)
                telemetry_snapshot = tuple(sorted(frame.items()))
                if telemetry_snapshot == prev_telemetry:
                    await asyncio.sleep(0.01)  # 10ms poll — avoids busy-wait
                    continue
                prev_telemetry = telemetry_snapshot

                t = round(time.monotonic() - t0, 2)
                frame["t"] = t

                # Compute integrated_yaw
                mag = frame.get("magnetic_angle", 0.0)
                rot = frame.get("rotational_speed", 0.0)
                frame["integrated_yaw"] = yaw_filter.update(mag, rot, t)

                # ML anomaly scoring
                anomaly = score_live_frame(adcs_raw, eps_raw)
                frame["adcs_anomaly_score"] = anomaly["adcs_anomaly_score"]
                frame["eps_anomaly_score"] = anomaly["eps_anomaly_score"]
                frame["anomaly_level"] = anomaly["anomaly_level"]
                frame["shap_top"] = anomaly.get("shap_top", [])

                await ws.send(json.dumps({"type": "frame", "data": frame}))
                await ws.send(json.dumps({"type": "status", "cosmos": True, "msg": "Streaming"}))
                backoff = 1.0  # reset on success

                # Poll for new commands from COSMOS
                if cmd_polling_enabled:
                    try:
                        cmd_result = cosmos_rpc("get_cmd_time", [target])
                        # Returns [target_name, cmd_name, time_sec, time_usec]
                        cmd_name = cmd_result[1]
                        cmd_time = (cmd_result[2], cmd_result[3])
                        if cmd_name != last_cmd_name or cmd_time != last_cmd_time:
                            last_cmd_name = cmd_name
                            last_cmd_time = cmd_time
                            # Fetch parameter value via get_cmd_value (skip CCSDS/internal params)
                            val_str = ""
                            try:
                                param_list = cosmos_rpc("get_cmd_param_list", [target, cmd_name])
                                for param_entry in param_list:
                                    param_name = param_entry[0]
                                    if param_name.startswith(("CCSDS_", "PACKET_", "RECEIVED_")):
                                        continue
                                    try:
                                        val = cosmos_rpc("get_cmd_value", [target, cmd_name, param_name])
                                        val_str = str(val)
                                    except Exception:
                                        pass
                                    break  # take first user param
                            except Exception:
                                pass
                            await ws.send(json.dumps({
                                "type": "command",
                                "data": {"t": t, "name": cmd_name, "value": val_str},
                            }))
                            if _rec_buffer["active"]:
                                _rec_buffer["commands"].append({"name": cmd_name, "value": val_str})
                    except Exception as e:
                        log.warning(f"Command polling unavailable: {e} — disabling")
                        cmd_polling_enabled = False

            except (requests.RequestException, RuntimeError, ConnectionError) as e:
                await ws.send(json.dumps({
                    "type": "status", "cosmos": False,
                    "msg": f"COSMOS not available: {e}"
                }))
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 10.0)
                continue

            await asyncio.sleep(0.01)  # 10ms poll — up to ~100 Hz max

    except websockets.ConnectionClosed:
        pass
    finally:
        recv_task.cancel()
        CLIENTS.discard(ws)
        log.info(f"Client disconnected ({len(CLIENTS)} total)")


# ─── HTTP endpoint for saving recordings ──────────────────────────────────────

async def handle_http_client(reader, writer):
    """Handle a single HTTP request (POST /save_recording)."""
    try:
        # Read request line
        request_line = await asyncio.wait_for(reader.readline(), timeout=5)
        method, path, *_ = request_line.decode().split()

        # Read headers
        content_length = 0
        while True:
            line = await reader.readline()
            if line == b"\r\n" or line == b"\n" or not line:
                break
            if line.lower().startswith(b"content-length:"):
                content_length = int(line.split(b":")[1].strip())

        if method == "POST" and path == "/save_recording" and content_length > 0:
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=30)
            recording = json.loads(body)
            save_path = save_recording(recording)

            response_body = json.dumps({"ok": True, "path": save_path}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\n")
            writer.write(b"Content-Type: application/json\r\n")
            writer.write(b"Access-Control-Allow-Origin: *\r\n")
            writer.write(f"Content-Length: {len(response_body)}\r\n".encode())
            writer.write(b"\r\n")
            writer.write(response_body)
        elif method == "POST" and path == "/delete_scenario" and content_length > 0:
            body = await asyncio.wait_for(reader.readexactly(content_length), timeout=5)
            msg = json.loads(body)
            scenario_name = msg.get("name", "")
            json_path = os.path.join(DATA_DIR, f"{scenario_name}.json")

            # Only delete the JSON file — never touch xlsx source files
            if os.path.isfile(json_path):
                os.remove(json_path)
                log.info(f"Deleted scenario JSON: {json_path}")
                try:
                    _update_main_js()
                except Exception as e:
                    log.warning(f"Failed to update main.js: {e}")
                response_body = json.dumps({"ok": True, "name": scenario_name}).encode()
            else:
                response_body = json.dumps({"ok": False, "error": "File not found"}).encode()

            writer.write(b"HTTP/1.1 200 OK\r\n")
            writer.write(b"Content-Type: application/json\r\n")
            writer.write(b"Access-Control-Allow-Origin: *\r\n")
            writer.write(f"Content-Length: {len(response_body)}\r\n".encode())
            writer.write(b"\r\n")
            writer.write(response_body)
        elif method == "OPTIONS":
            # CORS preflight
            writer.write(b"HTTP/1.1 204 No Content\r\n")
            writer.write(b"Access-Control-Allow-Origin: *\r\n")
            writer.write(b"Access-Control-Allow-Methods: POST, OPTIONS\r\n")
            writer.write(b"Access-Control-Allow-Headers: Content-Type\r\n")
            writer.write(b"\r\n")
        else:
            writer.write(b"HTTP/1.1 404 Not Found\r\n\r\n")

        await writer.drain()
    except Exception as e:
        log.error(f"HTTP handler error: {e}")
    finally:
        writer.close()


HTTP_PORT = 8766  # HTTP endpoint for saving recordings


async def main(target, host, port):
    init_ml_models()

    log.info(f"Live telemetry server starting on ws://{host}:{port}")
    log.info(f"Recording save endpoint on http://{host}:{HTTP_PORT}/save_recording")
    log.info(f"Target: {target}")
    log.info("Waiting for browser connections...")

    # Start HTTP server for saving recordings
    http_server = await asyncio.start_server(handle_http_client, host, HTTP_PORT)

    async with websockets.serve(lambda ws: handler(ws, target), host, port, max_size=50 * 1024 * 1024):
        await asyncio.Future()  # run forever


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="COSMOS -> WebSocket telemetry bridge")
    parser.add_argument("--target", default="ESAT_COM10", help="COSMOS target name")
    parser.add_argument("--host", default="0.0.0.0", help="WebSocket bind address")
    parser.add_argument("--port", type=int, default=8765, help="WebSocket port")
    parser.add_argument("--password", default=None, help="COSMOS API password (from cmd_tlm_server.txt)")
    args = parser.parse_args()

    _config["password"] = args.password
    asyncio.run(main(args.target, args.host, args.port))
