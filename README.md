# CubeSAT-Anomaly-Detection

Machine learning-based anomaly detection for ESAT CubeSAT CCSDS telemetry data at 5 Hz.

## Overview

This repository contains:

- **`ml_pipeline/`** — Complete ML pipeline with XGBoost (supervised) and Isolation Forest (unsupervised) anomaly detectors. See [`ml_pipeline/README.md`](ml_pipeline/README.md) for full architecture documentation.
- **`INSIGHTS.md`** — Detailed model analysis, per-packet results, and poster-ready metrics.
- **`Data Excel Files/`** — Raw telemetry sessions (baseline + 2 anomaly types).
- **`eda.ipynb`** — Exploratory data analysis notebook.
- **`parse_telemetry.py`** — Standalone utility for parsing COSMOS telemetry exports.
- **`commands/`** — Command log data (reaction wheels, magnetorquers).
- **`telemetry/`** — Additional telemetry exports from earlier data collections.

## Quick Start

```bash
# Install dependencies
pip3 install pandas openpyxl numpy xgboost scikit-learn matplotlib seaborn joblib

# Train models
python3 ml_pipeline/train_xgboost.py
python3 ml_pipeline/train_isolation_forest.py

# Score a telemetry file
python3 ml_pipeline/live_inference.py --file "Data Excel Files/ESAT-Physical-Turntable-Anomaly-Data/ESAT-Data-Collection-Physical-Turntable-Anomalies.xlsx"

# Generate poster visuals
python3 ml_pipeline/poster_visuals.py
```

## Headline Results

| Subsystem | XGBoost AUC | XGBoost F1 | Test Rows |
|-----------|-------------|------------|-----------|
| **ADCS** | **0.936** | **0.925** | 736 |
| EPS | 0.681 | 0.747 | 761 |

See [`INSIGHTS.md`](INSIGHTS.md) for full per-packet analysis and methodology.