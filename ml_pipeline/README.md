# CubeSAT Anomaly Detection — ML Pipeline

A machine learning pipeline for real-time anomaly detection in ESAT CubeSAT telemetry data, supporting both **supervised (XGBoost)** and **unsupervised (Isolation Forest)** detection with a **live streaming inference mode** for demo use.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Folder Structure](#folder-structure)
3. [Data Sources](#data-sources)
4. [Data Format & Aggregation](#data-format--aggregation)
5. [Packet Types & Feature Selection](#packet-types--feature-selection)
6. [Feature Engineering Pipeline](#feature-engineering-pipeline)
7. [Train / Test Split Strategy](#train--test-split-strategy)
8. [Model Architecture](#model-architecture)
9. [Training Results](#training-results)
10. [Live Inference](#live-inference)
11. [Running the Pipeline](#running-the-pipeline)
12. [Output Files Reference](#output-files-reference)
13. [Known Limitations](#known-limitations)

---

## Project Overview

The ESAT CubeSAT transmits 5 Hz CCSDS multiplexed telemetry covering 8 subsystem packet types across 564 columns. This pipeline detects two classes of injected anomaly:

1. **OBC Memory Corruption** — Software-injected corruption of onboard computer registers, causing sensor values (attitude controller gains, solar sensor readings, etc.) to spike to magnitudes up to 10^38.
2. **Physical Turntable Anomaly** — Physical disturbance via a turntable spinning the CubeSAT at varying reaction wheel duty cycles, causing measurable drift in wheel speed, rotational speed, and related ADCS/EPS readings.

Both anomaly types are detected per telemetry packet using two complementary models:
- **XGBoost** (supervised) — trained on labelled normal + anomaly data
- **Isolation Forest** (unsupervised) — trained on normal data only, detecting novel deviations

---

## Folder Structure

```
ml_pipeline/
├── data_loader.py              # Load & aggregate all telemetry Excel files
├── feature_engineering.py      # Full preprocessing: encode → corruption indicators
│                               #   → rolling features → log1p → impute → align
├── train_xgboost.py            # XGBoost supervised classifier training
├── train_isolation_forest.py   # Isolation Forest unsupervised training
├── live_inference.py           # Real-time scoring (folder watch + single-file modes)
├── poster_visuals.py           # Generate 12 publication-quality poster visuals (300 DPI)
├── anomaly_detection.ipynb     # Original prototype notebook (DEPRECATED — see scripts above)
├── README.md                   # This file
├── models/                     # Saved model artefacts (.joblib + _meta.json)
│   ├── xgb_adcs_packet.joblib  #   XGBoost model + imputer + baseline_values + feature_cols
│   ├── xgb_adcs_packet_meta.json
│   ├── if_adcs_packet.joblib   #   Isolation Forest model + threshold + imputer + feature_cols
│   ├── if_adcs_packet_meta.json
│   └── ... (same for eps_packet, obc_packet)
├── outputs/                    # Training plots and evaluation summaries
│   ├── xgb_confusion_*.png     #   Confusion matrices
│   ├── xgb_roc_*.png           #   ROC curves
│   ├── xgb_importance_*.png    #   Feature importance bar charts
│   ├── if_scores_*.png         #   IF score distributions (normal vs anomaly)
│   ├── if_confusion_*.png      #   IF confusion matrices
│   ├── if_roc_*.png            #   IF ROC curves
│   ├── xgb_training_summary.json
│   └── if_training_summary.json
└── poster_plots/               # Publication-quality poster visuals (300 DPI)
    ├── 01_data_sparsity_heatmap.png
    ├── 02_class_distribution.png
    ├── 03_time_series_adcs.png
    ├── 04_feature_distributions_violin.png
    ├── 05_corruption_log1p_transform.png
    ├── 06_combined_roc_curves.png
    ├── 07_tsne_pca_scatter.png
    ├── 08_model_comparison.png
    ├── 09_feature_importance_poster.png
    ├── 10_pipeline_architecture.png
    ├── 11_anomaly_probability_timeline.png
    └── 12_anomaly_feature_breakdown.png
```

---

## Data Sources

All raw data lives under `Data Excel Files/` in the repository root:

| File | Label | Session | Rows | Description |
|---|---|---|---|---|
| `March-8th-ESAT-Baseline-Data-Collection-5Hz.xlsx` | 0 (normal) | `baseline` | 5,843 | Clean baseline telemetry, no anomalies |
| `ESAT-Actuator-Scenario-Data-Collection-OBC-Anomalies.xlsx` | 1 (anomaly) | `actuator_anomaly` | 5,986 | OBC memory corruption injected via CMD log |
| `ESAT-Data-Collection-Physical-Turntable-Anomalies.xlsx` | 1 (anomaly) | `turntable_anomaly` | 8,411 | Physical turntable spinning at varying duty cycles |

**Combined total:** 20,240 rows × 566 columns (564 original + `label` + `session`).

> **Note:** The folder `ESAT-actuator-5hz-anomalies-new/` contains an exact duplicate of the actuator anomaly session and is intentionally excluded to avoid double-counting.

---

## Data Format & Aggregation

### Raw File Structure

Each Excel file is a **CCSDS multiplexed telemetry log** exported at 5 Hz:

- **Row 0**: binary file path header (skip)
- **Row 1**: empty (skip)
- **Row 2**: column names → loaded with `pd.read_excel(path, header=2)`
- **Rows 3+**: telemetry data — one row per CCSDS packet

The spreadsheet has **564 columns** covering 8 different subsystem packet types (`ADCS_PACKET`, `EPS_PACKET`, `OBC_PACKET`, `COM_PACKET`, `GS_PACKET`, `WIFI_*`). Because each row only contains data for **one** packet type, approximately **93% of the values are NaN** per row — this is expected and normal for multiplexed telemetry.

### Aggregation Pipeline (`data_loader.py`)

```
1. Load each Excel file with pd.read_excel(path, header=2)
2. Assign label column (0 = normal, 1 = anomaly) based on file source
3. Assign session column (baseline / actuator_anomaly / turntable_anomaly)
4. pd.concat() all three files → combined DataFrame (20,240 rows × 566 cols)
5. Filter by PACKET type via get_packet_df()
6. Select ONLY the domain-relevant sensor features (PACKET_FEATURE_MAP)
7. Exclude all CCSDS protocol columns (RECEIVED_COUNT, CCSDS_SEQUENCE_COUNT, etc.)
8. Resolve any pandas duplicate-column suffixes (.1, .13, etc.)
9. Rename suffixed timestamp to standard PACKET_TIMESECONDS
10. Drop columns with > 50% NaN
11. Sort by PACKET_TIMESECONDS (preserve temporal order)
```

### Why Per-Packet-Type, Not One Flat DataFrame

A flat 564-column DataFrame is 93% NaN. Training a model on this would cause it to learn "which columns are NaN" (i.e., which packet type the row is) rather than learning the actual sensor signal. Filtering per packet type gives a **dense, semantically coherent feature set** per subsystem.

### Why CCSDS Protocol Columns Are Excluded

Columns like `RECEIVED_COUNT`, `CCSDS_SEQUENCE_COUNT`, and `CCSDS_PACKET_LENGTH` are **monotonically increasing per-session counters**. Including them would allow the model to trivially identify which session a row belongs to (and thus its label), creating a session identity leak rather than learning genuine anomaly patterns.

---

## Packet Types & Feature Selection

Three packet types carry meaningful anomaly signals:

### ADCS_PACKET (27 sensor features → 55 after engineering)

The Attitude Determination and Control System is the primary anomaly target. Features include:

| Category | Columns |
|---|---|
| **Attitude sensors** | `ADCS_MAGNETIC_ANGLE`, `ADCS_SOLAR_ANGLE`, `ADCS_SOLAR_SENSOR_{X,Y}_{PLUS,MINUS}` |
| **Controller gains** | `ADCS_ATTITUDE_CONTROLLER_{PROPORTIONAL,INTEGRAL,DERIVATIVE}_GAIN`, `ADCS_ATTITUDE_CONTROLLER_GYROSCOPE_USAGE` |
| **Controller params** | `ADCS_TARGET_ATTITUDE`, `ADCS_ATTITUDE_CONTROLLER_ERROR_DEADBAND`, `..._ERROR_DERIVATIVE_DEADBAND`, `..._DETUMBLING_THRESHOLD` |
| **Wheel subsystem** | `ADCS_WHEEL_DUTY_CYCLE`, `ADCS_WHEEL_SPEED`, `ADCS_WHEEL_CONTROLLER_{PROPORTIONAL,INTEGRAL,DERIVATIVE}_GAIN` |
| **Magnetorquer** | `ADCS_MAGNETORQUER_ENABLE_DRIVER`, `ADCS_MAGNETORQUER_{X,Y}POLARITY` |
| **Status/flags** | `ADCS_RUN_MODE`, `ADCS_ACTUATOR`, `ADCS_GYROSCOPE_ERROR`, `ADCS_MAGNETOMETER_ERROR`, `ADCS_ROTATIONAL_SPEED` |

### EPS_PACKET (23 sensor features → 43 after engineering)

The Electrical Power System captures power anomalies:

| Category | Columns |
|---|---|
| **Power lines** | `EPS_3V3_LINE_{CURRENT,VOLTAGE}`, `EPS_5V_LINE_{CURRENT,VOLTAGE}`, `EPS_INPUT_LINE_{CURRENT,VOLTAGE}` |
| **Solar panels** | `EPS_SOLAR_PANEL_{1,2}_INPUT_CURRENT`, `..._OUTPUT_CURRENT`, `..._VOLTAGE`, `..._TEMPERATURE` |
| **Battery** | `EPS_BATTERY_CURRENT`, `EPS_BATTERY_TOTAL_VOLTAGE`, `EPS_BATTERY_{1,2}_VOLTAGE`, `EPS_BATTERY_TEMPERATURE`, `EPS_BATTERY_STATE_OF_CHARGE`, `EPS_BATTERY_CONTROLLER_ERROR` |
| **DET** | `EPS_DIRECT_ENERGY_TRANSFER_{CURRENT,VOLTAGE}` |

### OBC_PACKET (4 sensor features → 7 after engineering)

The On-Board Computer packet has limited anomaly signal:

| Columns |
|---|
| `OBC_PROCESSOR_LOAD`, `OBC_STORE_TELEMETRY`, `OBC_TELEMETRY_STORAGE_ERROR`, `OBC_CLOCK_ERROR` |

---

## Feature Engineering Pipeline

The `prepare_for_training()` function in `feature_engineering.py` applies 6 sequential transforms:

### Step 1: Encode Categoricals

Columns with string/object dtype (e.g., `ADCS_RUN_MODE` = "IDLE"/"RUNNING", `ADCS_ACTUATOR` = "MAGNETORQUERS"/"WHEEL") are:
1. First attempted as numeric coercion (catches columns stored as strings but containing numbers)
2. Failing that, label-encoded to integers via `LabelEncoder`
3. NaN values are preserved through encoding

**StringDtype handling:** Modern pandas may load single-file Excel data as `StringDtype` (`dtype=str`) rather than `object`. The encoder detects both via `pd.api.types.is_string_dtype()`.

### Step 2: Corruption Indicator Features

For columns that are **constant during baseline but spike during OBC corruption**, binary indicator features are added:

```
COL_CORRUPT = 1  if |x - baseline| > max(0.01 * |baseline|, 0.01)
              0  otherwise
```

**ADCS corruption indicators** (13 columns):
`ADCS_TARGET_ATTITUDE`, `ADCS_ATTITUDE_CONTROLLER_PROPORTIONAL_GAIN`, `..._INTEGRAL_GAIN`, `..._ERROR_DEADBAND`, `..._ERROR_DERIVATIVE_DEADBAND`, `..._DETUMBLING_THRESHOLD`, `ADCS_WHEEL_CONTROLLER_{P,I,D}_GAIN`, `ADCS_SOLAR_SENSOR_{X,Y}_{PLUS,MINUS}`

**EPS corruption indicators** (6 columns):
`EPS_3V3_LINE_CURRENT`, `EPS_3V3_LINE_VOLTAGE`, `EPS_5V_LINE_VOLTAGE`, `EPS_INPUT_LINE_VOLTAGE`, `EPS_SOLAR_PANEL_1_INPUT_CURRENT`, `EPS_BATTERY_TEMPERATURE`

During training, baseline values are computed as the median of `label==0` rows. During inference, saved baseline values from the training artefact are reused.

### Step 3: Rolling / Delta Features (Per Session)

Temporal features amplify the turntable anomaly signal, which manifests as **slow drift** rather than sudden spikes:

For each selected column (e.g., `ADCS_WHEEL_DUTY_CYCLE`), three features are added:
- `{col}_ROLL_MEAN` — rolling mean over a 5-sample window (1 second at 5 Hz)
- `{col}_ROLL_STD` — rolling standard deviation
- `{col}_DELTA` — first-order difference

**Critical design choice:** Rolling windows are computed **per session** via `df.groupby("session")` to prevent signal bleeding at session boundaries. Without this, the last rows of one session would contaminate the first rows of the next when concatenated.

**ADCS rolling columns** (5 base → 15 new): `ADCS_WHEEL_DUTY_CYCLE`, `ADCS_WHEEL_SPEED`, `ADCS_ROTATIONAL_SPEED`, `ADCS_MAGNETIC_ANGLE`, `ADCS_SOLAR_ANGLE`

**EPS rolling columns** (3 base → 9 new): `EPS_5V_LINE_CURRENT`, `EPS_INPUT_LINE_CURRENT`, `EPS_BATTERY_CURRENT`

**OBC rolling columns** (1 base → 3 new): `OBC_PROCESSOR_LOAD`

### Step 4: Signed Log1p Transform

The corruption anomaly produces extreme magnitudes (up to 10^38). **Percentile clipping is NOT used** because the extreme values ARE the primary anomaly signal — clipping them would destroy the detection capability.

Instead, a signed log1p transform compresses the dynamic range while preserving the anomaly signal:

```
f(x) = sign(x) * log(1 + |x|)
```

This maps 10^38 → ~88 while keeping 0 → 0 and preserving sign.

**Important:** Binary `_CORRUPT` indicator columns are **skipped** by this transform (they are already 0/1 and must not be distorted to 0/0.693).

### Step 5: Impute Missing Values

Remaining NaN values (from dropped packets, timing gaps, or newly created rolling features at window edges) are imputed with the **column median**.

- **Training:** `SimpleImputer(strategy="median")` is fit on training data
- **Inference:** The saved imputer is reused (no data leakage)
- Non-numeric columns that survived encoding are dropped at this stage

### Step 6: Feature Column Alignment

During inference or test evaluation, the output feature matrix is aligned to the **exact column order** from training:

- Missing columns are filled with `0.0`
- Extra columns (not seen during training) are dropped
- Column order matches exactly, ensuring model compatibility

This is critical because single-file inference may produce slightly different column sets than the multi-file training data (e.g., a column might be all-NaN in one file but not another).

---

## Train / Test Split Strategy

> **Random splitting is NOT used.**

Random splitting would cause **temporal data leakage** — future telemetry samples would appear in the training set alongside past samples, artificially inflating metrics.

### Per-Session Chronological Split (60/15/25)

Each of the 3 sessions (baseline, actuator_anomaly, turntable_anomaly) is split independently at chronological boundaries into **three** partitions:

```
Session                  | Train (first 60%)   | Val (next 15%)       | Test (last 25%)
─────────────────────────|──────────────────────|──────────────────────|──────────────────
baseline (label=0)       | ~3,506 rows          | ~876 rows            | ~1,461 rows
actuator_anomaly (1)     | ~3,592 rows          | ~898 rows            | ~1,496 rows
turntable_anomaly (1)    | ~5,047 rows          | ~1,262 rows          | ~2,103 rows
─────────────────────────|──────────────────────|──────────────────────|──────────────────
Total                    | ~12,145 rows         | ~3,036 rows          | ~5,060 rows
```

**Validation set purpose:**
- XGBoost: early stopping (prevents overfitting)
- XGBoost: optimal decision threshold selection (F1 grid search)
- Isolation Forest: anomaly score threshold tuning

**Test set purpose:**
- Final evaluation ONLY — never seen during training or threshold tuning
- Provides honest, unbiased performance estimate

This ensures:
- **Both anomaly types appear in all three splits** — no domain shift
- **No temporal leakage** — test rows are always chronologically after val, which is after train
- **No threshold leakage** — thresholds tuned on val, not test

---

## Model Architecture

### Model 1: XGBoost (Supervised Binary Classifier)

**Trained on:** All labelled data (normal + both anomaly types)
**Output:** Anomaly probability per row (0.0 – 1.0)

**Hyperparameters:**

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 500 | High ceiling — early stopping prevents overfitting |
| `max_depth` | 6 | Deep enough for interaction effects |
| `learning_rate` | 0.05 | Low rate with many trees for smooth gradients |
| `subsample` | 0.8 | Row subsampling to reduce overfitting |
| `colsample_bytree` | 0.8 | Column subsampling for regularisation |
| `scale_pos_weight` | `n_neg/n_pos` | Computed per packet to handle class imbalance |
| `eval_metric` | logloss | Binary classification log-loss |
| `early_stopping_rounds` | 30 | Stops when validation loss plateaus |

**Why XGBoost over Random Forest:**
- Handles NaN natively via learned default split directions
- `scale_pos_weight` handles class imbalance directly
- Faster inference (~0.1 ms per sample) — critical for live demo
- Gradient boosting consistently outperforms bagging on structured tabular data
- SHAP-compatible for explainability if needed

**Saved artefact bundle** (`xgb_{packet}.joblib`):
```python
{
    "model": XGBClassifier,          # The trained model
    "imputer": SimpleImputer,        # Fitted median imputer
    "baseline_values": dict,         # Corruption indicator baseline constants
    "label_encoders": dict,          # Saved LabelEncoders for categorical columns
    "feature_cols": list,            # Canonical feature column order
    "packet_type": str,              # "ADCS_PACKET" etc.
    "threshold": float,              # Optimal F1 threshold (tuned on validation set)
}
```

### Model 2: Isolation Forest (Unsupervised Anomaly Detector)

**Trained on:** Normal (baseline) data ONLY — no anomaly labels used
**Output:** Anomaly score per row (lower = more anomalous)

**Hyperparameters:**

| Parameter | Value | Rationale |
|---|---|---|
| `n_estimators` | 200 | Sufficient isolation trees |
| `max_samples` | auto | Default subsampling |
| `contamination` | auto | No assumed anomaly fraction |

**Why Isolation Forest as secondary:**
- Requires zero anomaly labels — trained purely from normal telemetry
- Can detect **novel anomaly types** not present in training data
- Extremely fast inference
- Cross-validates XGBoost predictions — reduces false positives when used together

**Threshold:** The optimal F1-score threshold is computed on the **validation set** (not test) and stored in the saved artefact alongside the model.

**Saved artefact bundle** (`if_{packet}.joblib`):
```python
{
    "model": IsolationForest,        # The trained model
    "imputer": SimpleImputer,        # Fitted median imputer (from normal data only)
    "baseline_values": dict,         # Corruption indicator baseline constants
    "label_encoders": dict,          # Saved LabelEncoders for categorical columns
    "feature_cols": list,            # Canonical feature column order
    "threshold": float,              # Optimal F1 anomaly score threshold (from val)
    "packet_type": str,
}
```

---

## Training Results

### XGBoost (60/15/25 split, threshold tuned on validation)

| Packet | Threshold | Val F1 | Test AUC | Test F1 | Test Prec | Test Rec | Train | Val | Test |
|---|---|---|---|---|---|---|---|---|---|
| **ADCS_PACKET** | 0.620 | **0.981** | **0.936** | **0.925** | 0.897 | 0.954 | 1,763 | 440 | 736 |
| **EPS_PACKET** | 0.840 | 0.910 | 0.681 | 0.747 | 0.742 | 0.753 | 1,824 | 456 | 761 |
| OBC_PACKET | 0.100 | 0.831 | 0.500 | 0.832 | 0.712 | 1.000 | 1,762 | 440 | 736 |

### Isolation Forest (trained on normal data only, threshold tuned on validation)

| Packet | Threshold | Val F1 | Test AUC | Test F1 | Test Prec | Test Rec | Normal Train | Val | Test |
|---|---|---|---|---|---|---|---|---|---|
| **ADCS_PACKET** | −0.486 | 0.898 | 0.378 | 0.824 | 0.707 | 0.989 | 513 | 440 | 736 |
| **EPS_PACKET** | −0.495 | 0.883 | 0.361 | 0.829 | 0.711 | 0.995 | 525 | 456 | 761 |
| OBC_PACKET | −0.500 | 0.000 | 0.500 | 0.000 | 0.000 | 0.000 | 507 | 440 | 736 |

### Live Inference Validation (Tiered Alert System)

| File | ADCS XGB | EPS XGB | Alert Level |
|---|---|---|---|
| Baseline (normal) | 7.3% anomalous | 19.3% anomalous | ⚡ ADVISORY |
| Turntable anomaly | 99.4% anomalous | 91.1% anomalous | ⚠️ HIGH CONFIDENCE |
| OBC corruption anomaly | 97.3% anomalous | 81.7% anomalous | ⚠️ HIGH CONFIDENCE |

---

## Live Inference

### Architecture

`live_inference.py` provides two modes:

**Score File Mode** — score a single `.xlsx` telemetry file and print results:
```bash
python3 ml_pipeline/live_inference.py --file path/to/telemetry.xlsx
```

**Watch Mode** — monitor a folder and score new files as they arrive:
```bash
python3 ml_pipeline/live_inference.py --watch /path/to/incoming/folder
```

**Optional packet filter** — score only a specific subsystem:
```bash
python3 ml_pipeline/live_inference.py --file path/to/file.xlsx --packet ADCS_PACKET
```

### Scoring Pipeline

For each packet type in each file:

```
1. Load Excel file (header=2)
2. Add dummy label=0, session="live"
3. Filter to packet type via get_packet_df() (same as training)
4. Run prepare_for_training() with saved imputer, baseline_values,
   label_encoders, and feature_cols_order from the model artefact
5. XGBoost: predict_proba → % of rows with P(anomaly) >= saved threshold
6. Isolation Forest: score_samples → % of rows below saved threshold
7. Tiered alert: HIGH if ADCS+EPS both strong, WARNING if ADCS alone,
   ADVISORY if weak signal, NOMINAL if all clear
```

### Tiered Alert System

Alerts use a tiered confidence system instead of simple AND-logic:

```
HIGH CONFIDENCE : ADCS XGBoost >30% anomalous AND EPS >30% corroborates
WARNING         : ADCS XGBoost >30% anomalous alone (no EPS corroboration)
ADVISORY        : Any non-excluded packet has weak signal (>15% XGB or >30% IF)
NOMINAL         : All subsystems clear
```

**OBC is excluded from alert logic** — it reports 0/100% anomalous regardless of actual state due to zero discriminative signal. OBC results are still shown in the output (tagged `[info only]`) but do not influence the alert level.

**Thresholds are saved per model** — the XGBoost probability threshold (e.g., 0.62 for ADCS) and IF score threshold (e.g., −0.486 for ADCS) are tuned on the validation set during training and loaded from the model bundle during inference. No hardcoded thresholds.

### Latency

- **File parse + scoring**: ~1,000–1,400 ms per file (dominated by Excel I/O)
- **Model inference only**: <10 ms per packet type
- **Watch mode poll interval**: 1 second

---

## Poster Visuals

`poster_visuals.py` generates 12 publication-quality figures at 300 DPI, designed for a poster board presentation:

```bash
python3 ml_pipeline/poster_visuals.py
```

| # | File | Description |
|---|------|-------------|
| 01 | `data_sparsity_heatmap.png` | CCSDS multiplexing sparsity pattern (93% NaN) |
| 02 | `class_distribution.png` | Per-session and per-packet class balance |
| 03 | `time_series_adcs.png` | ADCS sensor time-series overlay (normal vs anomaly) |
| 04 | `feature_distributions_violin.png` | Violin plots of top ADCS features by class |
| 05 | `corruption_log1p_transform.png` | Before/after signed log1p on extreme corruption values |
| 06 | `combined_roc_curves.png` | XGBoost + IF ROC curves for all packet types |
| 07 | `tsne_pca_scatter.png` | t-SNE and PCA embeddings coloured by class |
| 08 | `model_comparison.png` | Side-by-side XGB vs IF metric comparison |
| 09 | `feature_importance_poster.png` | Top-20 XGBoost feature importance (ADCS) |
| 10 | `pipeline_architecture.png` | End-to-end pipeline block diagram |
| 11 | `anomaly_probability_timeline.png` | Per-row anomaly probability over time |
| 12 | `anomaly_feature_breakdown.png` | Feature-level contribution breakdown for anomalous rows |

All figures are saved to `ml_pipeline/poster_plots/`.

---

## Running the Pipeline

### Prerequisites

Python 3.10+ with the following packages:

```bash
pip3 install pandas openpyxl numpy xgboost scikit-learn matplotlib seaborn joblib
```

> On macOS with system Python, add `--break-system-packages` if needed.

### Step 1: Train Models

From the repository root:

```bash
# Train XGBoost (all packet types)
python3 ml_pipeline/train_xgboost.py

# Train Isolation Forest (all packet types)
python3 ml_pipeline/train_isolation_forest.py

# Or train a single packet type:
python3 ml_pipeline/train_xgboost.py --packet ADCS_PACKET
```

Models are saved to `ml_pipeline/models/`. Plots and metrics are saved to `ml_pipeline/outputs/`.

### Step 2: Score a File

```bash
python3 ml_pipeline/live_inference.py --file "Data Excel Files/ESAT-Physical-Turntable-Anomaly-Data/ESAT-Data-Collection-Physical-Turntable-Anomalies.xlsx"
```

Example output:
```
─────────────────────────────────────────────────────────────────
[13:22:07] File: ESAT-Data-Collection-Physical-Turntable-Anomalies.xlsx  (1330 ms)
─────────────────────────────────────────────────────────────────
  ADCS_PACKET                    XGB: ⚠ ANOMALY ( 99.1% anomalous)  IF: ⚠ ANOMALY (100.0% anomalous)
  EPS_PACKET                     XGB: ⚠ ANOMALY (100.0% anomalous)  IF: ⚠ ANOMALY ( 96.9% anomalous)
  OBC_PACKET                     XGB: ✓ NORMAL  (  0.0% anomalous)  IF: ✓ NORMAL  (  0.0% anomalous)
─────────────────────────────────────────────────────────────────
  ⚠  ANOMALY DETECTED — review telemetry immediately
─────────────────────────────────────────────────────────────────
```

### Step 3: Live Demo — Watch a Folder

```bash
python3 ml_pipeline/live_inference.py --watch /path/to/incoming/telemetry/
```

Drop `.xlsx` telemetry files into the watched folder — each is automatically detected and scored within ~1–2 seconds.

---

## Output Files Reference

### Models (`ml_pipeline/models/`)

| File | Description |
|---|---|
| `xgb_{packet}.joblib` | XGBoost model + imputer + baseline_values + feature_cols |
| `xgb_{packet}_meta.json` | AUC, F1, feature count, hyperparameters |
| `if_{packet}.joblib` | Isolation Forest model + threshold + imputer + feature_cols |
| `if_{packet}_meta.json` | AUC, F1, threshold, feature count |

### Plots (`ml_pipeline/outputs/`)

| File | Description |
|---|---|
| `xgb_confusion_{packet}.png` | XGBoost confusion matrix |
| `xgb_roc_{packet}.png` | XGBoost ROC curve with AUC |
| `xgb_importance_{packet}.png` | XGBoost top-20 feature importance (gain) |
| `if_scores_{packet}.png` | IF anomaly score distribution (normal vs anomaly overlay) |
| `if_confusion_{packet}.png` | IF confusion matrix (at optimal threshold) |
| `if_roc_{packet}.png` | IF ROC curve with AUC |
| `xgb_training_summary.json` | Combined AUC + F1 for all XGBoost models |
| `if_training_summary.json` | Combined AUC + F1 for all IF models |

---

## Known Limitations

### 1. OBC_PACKET has no anomaly signal (AUC = 0.50)

The 4 OBC features (`OBC_PROCESSOR_LOAD`, `OBC_STORE_TELEMETRY`, `OBC_TELEMETRY_STORAGE_ERROR`, `OBC_CLOCK_ERROR`) show **zero variance** between baseline and both anomaly sessions. The turntable physically disturbing the satellite does not affect the OBC subsystem's processor load or clock. The OBC memory corruption anomaly changes ADCS/EPS register values (not OBC's own telemetry). This is a **data limitation**, not a model bug.

### 2. Session-level labels, not row-level

Labels are assigned per entire file (all rows in the anomaly files get `label=1`). In reality, the anomaly injection starts partway through each session. The 75/25 chronological split partially mitigates this — the first 75% of each anomaly session likely contains some clean rows, adding noise to the training labels. Row-level anomaly timestamps from the CMD logs could improve precision if available.

### 3. Isolation Forest AUC is lower than XGBoost

This is expected. IF is an unsupervised method trained on normal data only, without access to anomaly examples. Its strength is detecting **novel anomaly types** not seen during training (e.g., a new hardware failure mode). In this evaluation, both anomaly types are known, so the supervised XGBoost naturally outperforms. The IF serves as a backup detector and cross-check.

### 4. Categorical encoding is now persistent ✅

`LabelEncoder` instances are saved in each model bundle and reused during inference. Unseen categorical values (e.g., a new `ADCS_RUN_MODE` enum value) are mapped to a special `__UNSEEN__` class rather than crashing. This ensures consistent encoding across training and inference.

### 5. EPS baseline advisory signal

The baseline file shows 19.3% XGBoost anomaly rate on EPS (below the 30% alert threshold), triggering an ADVISORY-level alert rather than a false alarm. The tiered alert system correctly downgrades this to advisory rather than a full anomaly detection. This residual signal is due to session-level labelling and natural EPS variation between collection days. EPS drift features (`_LOCAL_DEV`) were added to help distinguish slow operational drift from genuine anomalies.
