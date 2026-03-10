"""WebSocket bridge: polls COSMOS JSON-RPC API and streams telemetry to the 3D visualizer."""

import argparse
import asyncio
import json
import logging
import time

import requests
import websockets

# Reuse KEY_MAP from preprocess so field names stay consistent
from preprocess import KEY_MAP, ADCS_COLS, EPS_COLS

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
                frame = poll_cosmos(target)
                t = round(time.monotonic() - t0, 2)
                frame["t"] = t

                # Compute integrated_yaw
                mag = frame.get("magnetic_angle", 0.0)
                rot = frame.get("rotational_speed", 0.0)
                frame["integrated_yaw"] = yaw_filter.update(mag, rot, t)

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
