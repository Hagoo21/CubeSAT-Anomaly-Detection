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
from preprocess import KEY_MAP, ADCS_COLS, EPS_COLS

# Add project root so ml_pipeline imports work
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import numpy as np
import pandas as pd
from ml_pipeline.live_inference import (
    load_models,
    score_dataframe,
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

# Reverse KEY_MAP: short_key -> COSMOS column name
_REV_KEY_MAP = {v: k for k, v in KEY_MAP.items()}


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


def poll_cosmos(target):
    """Fetch one ADCS + EPS frame from COSMOS, return dict with short keys."""
    adcs_raw = cosmos_rpc("get_tlm_packet", [target, "ADCS_PACKET"])
    eps_raw = cosmos_rpc("get_tlm_packet", [target, "EPS_PACKET"])

    # get_tlm_packet returns a list of [item_name, value, limits_state] triples
    frame = {}
    for item_name, value, *_ in adcs_raw:
        if item_name in KEY_MAP:
            frame[KEY_MAP[item_name]] = _num(value)
    for item_name, value, *_ in eps_raw:
        if item_name in KEY_MAP:
            frame[KEY_MAP[item_name]] = _num(value)
    return frame


def _num(val):
    try:
        return round(float(val), 3)
    except (TypeError, ValueError):
        return 0.0


# ─── ML Scoring Buffer ─────────────────────────────────────────────────────────

# Keep a rolling buffer of raw COSMOS frames (with full column names) for scoring
SCORE_BUFFER_SIZE = 10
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

    # Score using the existing score_dataframe function
    try:
        results = score_dataframe(df_raw, _ml_bundles, filename="live")
        alert_level = determine_alert_level(results)

        adcs_score = results.get("ADCS_PACKET", {}).get("xgb_mean_prob", 0.0)
        eps_score = results.get("EPS_PACKET", {}).get("xgb_mean_prob", 0.0)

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


# ─── WebSocket server ───────────────────────────────────────────────────────────

CLIENTS = set()


async def handler(ws, target):
    """Per-client WebSocket handler: sends signals then streams frames."""
    CLIENTS.add(ws)
    log.info(f"Client connected ({len(CLIENTS)} total)")

    try:
        # Send signal metadata
        await ws.send(json.dumps({"type": "signals", "signals": SIGNALS}))

        yaw_filter = YawFilter()
        t0 = time.monotonic()
        backoff = 1.0

        while True:
            try:
                # Fetch raw COSMOS data (keep raw for ML scoring)
                adcs_raw = cosmos_rpc("get_tlm_packet", [target, "ADCS_PACKET"])
                eps_raw = cosmos_rpc("get_tlm_packet", [target, "EPS_PACKET"])

                # Build display frame with short keys
                frame = {}
                for item_name, value, *_ in adcs_raw:
                    if item_name in KEY_MAP:
                        frame[KEY_MAP[item_name]] = _num(value)
                for item_name, value, *_ in eps_raw:
                    if item_name in KEY_MAP:
                        frame[KEY_MAP[item_name]] = _num(value)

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

            except (requests.RequestException, RuntimeError, ConnectionError) as e:
                await ws.send(json.dumps({
                    "type": "status", "cosmos": False,
                    "msg": f"COSMOS not available: {e}"
                }))
                await asyncio.sleep(backoff)
                backoff = min(backoff * 1.5, 10.0)
                continue

            await asyncio.sleep(1.0)  # 1 Hz poll rate

    except websockets.ConnectionClosed:
        pass
    finally:
        CLIENTS.discard(ws)
        log.info(f"Client disconnected ({len(CLIENTS)} total)")


async def main(target, host, port):
    init_ml_models()

    log.info(f"Live telemetry server starting on ws://{host}:{port}")
    log.info(f"Target: {target}")
    log.info("Waiting for browser connections...")

    async with websockets.serve(lambda ws: handler(ws, target), host, port):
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
