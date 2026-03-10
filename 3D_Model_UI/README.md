# 3D Telemetry Visualizer

## Scenario Replay (offline)

```bash
pip install pandas openpyxl
python preprocess.py
cd 3D_Model_UI
python -m http.server 8000
```

Open `http://localhost:8000` and select a scenario.

## Live Telemetry (requires COSMOS)

```bash
pip install websockets requests
```

Terminal 1 — HTTP server:
```bash
cd 3D_Model_UI
python -m http.server 8000
```

Terminal 2 — WebSocket bridge:
```bash
cd 3D_Model_UI
python live_server.py --target ESAT_COM10
```

Open `http://localhost:8000` and click **LIVE**.

The bridge polls COSMOS on `127.0.0.1:7777` at 1 Hz. If COSMOS isn't running, it retries automatically.
