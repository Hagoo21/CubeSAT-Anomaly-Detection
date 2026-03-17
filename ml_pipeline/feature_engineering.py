"""
feature_engineering.py
=======================
Cleans and prepares per-packet-type DataFrames for ML training.

Key challenges and solutions in this dataset:
  1. Extreme outliers from OBC memory corruption (values up to 1e38) —
     The corruption signal IS the extreme value, so percentile clipping
     destroys the primary anomaly signal. Instead we apply a signed log1p
     transform: sign(x) * log1p(|x|). This compresses the dynamic range
     while preserving the anomaly magnitude signal.

  2. Columns that are constant in baseline but go non-zero during OBC
     corruption (e.g. ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN baseline=0) —
     Binary "is_nonzero" indicator features are added for these columns so
     the model can detect corruption from the indicator alone, even after
     the log transform normalises the magnitude.

  3. Residual NaN values after packet filtering —
     Imputed with the column median (computed on training data only).

  4. Categorical/flag columns (ADCS_RUN_MODE, ADCS_GYROSCOPE_ERROR etc.) —
     Label-encoded to integers.

  5. Rolling/delta features for turntable anomaly detection —
     Computed PER SESSION to avoid signal bleeding across session boundaries.
     Rolling mean and std over a 5-sample window amplify the temporal signal
     that a per-row classifier would otherwise miss.

  6. Class imbalance (~1:2.5 normal:anomaly) —
     Handled in the model via scale_pos_weight (XGBoost).
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
from typing import Tuple, List, Optional, Dict


# ── Columns that are CONSTANT in baseline but vary during OBC corruption ──────
# These get binary "_CORRUPT" indicator features.
CORRUPTION_INDICATOR_COLS = {
    "ADCS_PACKET": [
        "ADCS_TARGET_ATTITUDE",
        "ADCS_ATTITUDE_CONTROLLER_PROPORTIONAL_GAIN",
        "ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN",
        "ADCS_ATTITUDE_CONTROLLER_ERROR_DEADBAND",
        "ADCS_ATTITUDE_CONTROLLER_ERROR_DERIVATIVE_DEADBAND",
        "ADCS_ATTITUDE_CONTROLLER_DETUMBLING_THRESHOLD",
        "ADCS_WHEEL_CONTROLLER_PROPORTIONAL_GAIN",
        "ADCS_WHEEL_CONTROLLER_INTEGRAL_GAIN",
        "ADCS_WHEEL_CONTROLLER_DERIVATIVE_GAIN",
        "ADCS_SOLAR_SENSOR_X_PLUS",
        "ADCS_SOLAR_SENSOR_Y_PLUS",
        "ADCS_SOLAR_SENSOR_X_MINUS",
        "ADCS_SOLAR_SENSOR_Y_MINUS",
    ],
    "EPS_PACKET": [
        "EPS_3V3_LINE_CURRENT",
        "EPS_3V3_LINE_VOLTAGE",
        "EPS_5V_LINE_VOLTAGE",
        "EPS_INPUT_LINE_VOLTAGE",
        "EPS_SOLAR_PANEL_1_INPUT_CURRENT",
        "EPS_BATTERY_TEMPERATURE",
    ],
    "OBC_PACKET": [],
}

# ── Columns that benefit from rolling/delta features ──────────────────────────
# These carry the turntable physical anomaly signal (wheel speed/duty drift).
ROLLING_FEATURE_COLS = {
    "ADCS_PACKET": [
        "ADCS_WHEEL_DUTY_CYCLE",
        "ADCS_WHEEL_SPEED",
        "ADCS_ROTATIONAL_SPEED",
        "ADCS_MAGNETIC_ANGLE",
        "ADCS_SOLAR_ANGLE",
    ],
    "EPS_PACKET": [
        "EPS_5V_LINE_CURRENT",
        "EPS_INPUT_LINE_CURRENT",
        "EPS_BATTERY_CURRENT",
    ],
    "OBC_PACKET": [
        "OBC_PROCESSOR_LOAD",
    ],
}

ROLLING_WINDOW = 5  # samples (5 Hz → 1-second window)

# Cross-feature constants for stall detection
STALL_EPSILON = 0.5  # avoid division by zero in duty/speed ratio
CORRELATION_WINDOW = 10  # samples for rolling correlation (2s at 5Hz)

# EPS features that benefit from rolling-baseline deviation features.
# These measure how far the current value is from its own local rolling mean,
# reducing session/day confounding effects (different battery states, etc.)
EPS_DRIFT_COLS = [
    "EPS_DIRECT_ENERGY_TRANSFER_CURRENT",
    "EPS_BATTERY_STATE_OF_CHARGE",
    "EPS_SOLAR_PANEL_1_INPUT_CURRENT",
    "EPS_SOLAR_PANEL_2_OUTPUT_CURRENT",
    "EPS_BATTERY_CURRENT",
]

# Columns that must NEVER be used as features
_EXCLUDE_COLS = {"label", "session", "PACKET_TIMESECONDS", "PACKET"}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Helpers
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def get_feature_cols(df: pd.DataFrame) -> List[str]:
    """
    Return the list of feature column names.

    Explicitly excludes label, session, PACKET_TIMESECONDS, and PACKET.
    """
    return [c for c in df.columns if c not in _EXCLUDE_COLS]


def _detect_packet_type(df: pd.DataFrame) -> str:
    """Detect which packet type a DataFrame belongs to from its columns."""
    for pkt, cols in CORRUPTION_INDICATOR_COLS.items():
        if cols and any(c in df.columns for c in cols):
            return pkt
    if any("OBC_" in c for c in df.columns):
        return "OBC_PACKET"
    return "ADCS_PACKET"


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Step 1: Encode categoricals
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def encode_categoricals(
    df: pd.DataFrame,
    feature_cols: List[str],
    label_encoders: Optional[Dict[str, LabelEncoder]] = None,
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Convert object/string columns to numeric.

    First tries pd.to_numeric coercion (for columns stored as object but
    containing numeric strings). Falls back to LabelEncoder for true
    categorical columns. NaN values are preserved.

    When label_encoders is None (training), new encoders are fitted and
    returned. When provided (inference), saved encoders are reused and
    unseen categories are mapped to -1.
    """
    df = df.copy()
    fitted_encoders = label_encoders if label_encoders is not None else {}
    is_inference = label_encoders is not None

    for col in feature_cols:
        if col not in df.columns:
            continue
        col_dtype = df[col].dtype
        is_string_like = (
            col_dtype == object
            or str(col_dtype) in ("string", "str", "String", "string[python]")
            or pd.api.types.is_string_dtype(col_dtype)
        )
        if is_string_like:
            numeric_attempt = pd.to_numeric(df[col], errors="coerce")
            if numeric_attempt.notna().sum() > df[col].notna().sum() * 0.5:
                df[col] = numeric_attempt
            else:
                mask_nan = df[col].isna()
                filled = df[col].fillna("__MISSING__").astype(str)

                if is_inference and col in fitted_encoders:
                    le = fitted_encoders[col]
                    known_classes = set(le.classes_)
                    safe = filled.map(
                        lambda x, _kc=known_classes: x if x in _kc else "__UNSEEN__"
                    )
                    # Add __UNSEEN__ to classes if needed
                    if "__UNSEEN__" not in known_classes:
                        le.classes_ = np.append(le.classes_, "__UNSEEN__")
                    encoded = le.transform(safe).astype(float)
                else:
                    le = LabelEncoder()
                    encoded = le.fit_transform(filled).astype(float)
                    fitted_encoders[col] = le

                encoded[mask_nan] = np.nan
                df[col] = encoded

    return df, fitted_encoders


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Step 2: Corruption indicator features
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def add_corruption_indicators(
    df: pd.DataFrame,
    packet_type: str,
    baseline_values: Optional[Dict[str, float]] = None,
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Add binary indicator columns for corruption-sensitive features.

    For each corruption-sensitive column, adds ``{col}_CORRUPT`` = 1 if the
    value deviates from the baseline constant, else 0.

    During training, baseline constants are computed from label==0 rows.
    During inference, saved baseline_values are reused.
    """
    df = df.copy()
    cols = CORRUPTION_INDICATOR_COLS.get(packet_type, [])
    if not cols:
        return df, baseline_values or {}

    if baseline_values is None:
        baseline_values = {}
        normal = df[df["label"] == 0] if "label" in df.columns else df
        for col in cols:
            if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                val = normal[col].median()
                baseline_values[col] = float(val) if not np.isnan(val) else 0.0

    for col in cols:
        if col in df.columns and col in baseline_values:
            bval = baseline_values[col]
            tol = max(abs(bval) * 0.01, 0.01)
            df[f"{col}_CORRUPT"] = (
                (df[col].fillna(bval) - bval).abs() > tol
            ).astype(np.float32)

    return df, baseline_values


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Step 3: Rolling / delta features (PER SESSION)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def add_rolling_features(df: pd.DataFrame, packet_type: str) -> pd.DataFrame:
    """
    Add rolling-window statistics for selected columns.

    CRITICAL: Rolling features are computed PER SESSION to prevent signal
    bleeding across session boundaries. When train/test DataFrames are
    concatenations of multiple sessions sorted by time, a naive rolling
    window would mix the last rows of one session with the first rows of
    the next, creating artificial signal at the boundaries.
    """
    df = df.copy()
    cols = ROLLING_FEATURE_COLS.get(packet_type, [])
    cols = [c for c in cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]

    if not cols:
        return df

    # Initialise new columns
    for col in cols:
        df[f"{col}_ROLL_MEAN"] = np.nan
        df[f"{col}_ROLL_STD"] = np.nan
        df[f"{col}_DELTA"] = np.nan

    # Compute per session (if session column exists) or over entire df
    if "session" in df.columns:
        for session_name, group in df.groupby("session"):
            idx = group.index
            for col in cols:
                series = group[col].astype(float)
                df.loc[idx, f"{col}_ROLL_MEAN"] = series.rolling(
                    window=ROLLING_WINDOW, min_periods=1
                ).mean().values
                df.loc[idx, f"{col}_ROLL_STD"] = series.rolling(
                    window=ROLLING_WINDOW, min_periods=1
                ).std().fillna(0.0).values
                df.loc[idx, f"{col}_DELTA"] = series.diff().fillna(0.0).values
    else:
        for col in cols:
            series = df[col].astype(float)
            df[f"{col}_ROLL_MEAN"] = series.rolling(
                window=ROLLING_WINDOW, min_periods=1
            ).mean()
            df[f"{col}_ROLL_STD"] = series.rolling(
                window=ROLLING_WINDOW, min_periods=1
            ).std().fillna(0.0)
            df[f"{col}_DELTA"] = series.diff().fillna(0.0)

    # ── ADCS cross-features for stall detection ────────────────────────
    # These capture the mismatch between control effort and physical response.
    if packet_type == "ADCS_PACKET":
        duty_col = "ADCS_WHEEL_DUTY_CYCLE"
        speed_col = "ADCS_ROTATIONAL_SPEED"
        mag_enable_col = "ADCS_MAGNETORQUER_ENABLE_DRIVER"

        if duty_col in df.columns and speed_col in df.columns:
            duty = df[duty_col].astype(float).abs()
            speed = df[speed_col].astype(float).abs()

            # Ratio: high when duty is active but speed is near zero
            ratio = duty / (speed + STALL_EPSILON)
            df["DUTY_SPEED_RATIO"] = np.clip(ratio, 0, 200)

            # Rolling correlation between duty and speed (low = stall)
            df["DUTY_SPEED_CORR"] = np.nan
            if "session" in df.columns:
                for session_name, group in df.groupby("session"):
                    idx = group.index
                    d = group[duty_col].astype(float)
                    s = group[speed_col].astype(float).abs()
                    corr = d.rolling(window=CORRELATION_WINDOW, min_periods=3).corr(s)
                    corr = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    df.loc[idx, "DUTY_SPEED_CORR"] = corr.values
            else:
                d = df[duty_col].astype(float)
                s = df[speed_col].astype(float).abs()
                corr = d.rolling(
                    window=CORRELATION_WINDOW, min_periods=3
                ).corr(s)
                df["DUTY_SPEED_CORR"] = corr.replace([np.inf, -np.inf], np.nan).fillna(0.0)

            # Angle delta magnitude (low = stall, angles not changing)
            mag_col = "ADCS_MAGNETIC_ANGLE"
            if mag_col in df.columns:
                df["ANGLE_CHANGE_RATE"] = np.nan
                if "session" in df.columns:
                    for session_name, group in df.groupby("session"):
                        idx = group.index
                        angle = group[mag_col].astype(float)
                        delta = angle.diff().fillna(0.0).abs()
                        # Handle 360->0 wraps
                        delta = delta.where(delta < 180, 360 - delta)
                        df.loc[idx, "ANGLE_CHANGE_RATE"] = delta.rolling(
                            window=ROLLING_WINDOW, min_periods=1
                        ).mean().values
                else:
                    angle = df[mag_col].astype(float)
                    delta = angle.diff().fillna(0.0).abs()
                    delta = delta.where(delta < 180, 360 - delta)
                    df["ANGLE_CHANGE_RATE"] = delta.rolling(
                        window=ROLLING_WINDOW, min_periods=1
                    ).mean()

            # Duty-active but no angle change: strong stall indicator
            if "ANGLE_CHANGE_RATE" in df.columns:
                mismatch = duty / (df["ANGLE_CHANGE_RATE"].abs() + 0.1)
                df["DUTY_ANGLE_MISMATCH"] = np.clip(mismatch, 0, 1000)

        # Magnetorquer effort without rotation
        if mag_enable_col in df.columns and speed_col in df.columns:
            mag_active = df[mag_enable_col].astype(float).abs()
            speed = df[speed_col].astype(float).abs()
            mag_ratio = mag_active / (speed + STALL_EPSILON)
            df["MAG_SPEED_RATIO"] = np.clip(mag_ratio, 0, 200)

        # Solar sensor total intensity -- drops to ~0 when sun source is lost
        sensor_cols = [c for c in ["ADCS_SOLAR_SENSOR_X_PLUS", "ADCS_SOLAR_SENSOR_Y_PLUS",
                                    "ADCS_SOLAR_SENSOR_X_MINUS", "ADCS_SOLAR_SENSOR_Y_MINUS"]
                       if c in df.columns]
        if sensor_cols:
            sensor_sum = sum(df[c].astype(float).abs() for c in sensor_cols)
            df["SOLAR_SENSOR_TOTAL"] = sensor_sum

            # Rolling drop detector: ratio of current sensor sum to recent rolling mean
            # Low value = sudden dropout
            df["SOLAR_SENSOR_DROP"] = np.nan
            if "session" in df.columns:
                for session_name, group in df.groupby("session"):
                    idx = group.index
                    s = group["SOLAR_SENSOR_TOTAL"] if "SOLAR_SENSOR_TOTAL" in group.columns else sensor_sum.loc[idx]
                    s = pd.Series(df.loc[idx, "SOLAR_SENSOR_TOTAL"].values, index=idx).astype(float)
                    rmean = s.rolling(window=CORRELATION_WINDOW, min_periods=1).mean()
                    drop = s / (rmean + 1.0)
                    df.loc[idx, "SOLAR_SENSOR_DROP"] = drop.replace(
                        [np.inf, -np.inf], np.nan).fillna(1.0).values
            else:
                s = df["SOLAR_SENSOR_TOTAL"].astype(float)
                rmean = s.rolling(window=CORRELATION_WINDOW, min_periods=1).mean()
                drop = s / (rmean + 1.0)
                df["SOLAR_SENSOR_DROP"] = drop.replace(
                    [np.inf, -np.inf], np.nan).fillna(1.0)

            # Duty active while sensors are dead = anomaly signal
            if duty_col in df.columns:
                duty = df[duty_col].astype(float).abs()
                sensor_low = (df["SOLAR_SENSOR_TOTAL"] < 20).astype(float)
                df["DUTY_NO_SUN"] = duty * sensor_low

    # ── EPS drift features: deviation from local rolling baseline ────────
    # These reduce session/day confounding by measuring *local* change
    # rather than absolute value.
    if packet_type == "EPS_PACKET":
        drift_cols = [c for c in EPS_DRIFT_COLS
                      if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
        drift_window = 30  # 30 samples = 6 seconds at 5 Hz

        for col in drift_cols:
            df[f"{col}_LOCAL_DEV"] = np.nan

        if "session" in df.columns:
            for session_name, group in df.groupby("session"):
                idx = group.index
                for col in drift_cols:
                    series = group[col].astype(float)
                    local_mean = series.rolling(
                        window=drift_window, min_periods=1
                    ).mean()
                    local_std = series.rolling(
                        window=drift_window, min_periods=1
                    ).std().fillna(1.0).replace(0.0, 1.0)
                    df.loc[idx, f"{col}_LOCAL_DEV"] = (
                        (series - local_mean) / local_std
                    ).fillna(0.0).values
        else:
            for col in drift_cols:
                series = df[col].astype(float)
                local_mean = series.rolling(
                    window=drift_window, min_periods=1
                ).mean()
                local_std = series.rolling(
                    window=drift_window, min_periods=1
                ).std().fillna(1.0).replace(0.0, 1.0)
                df[f"{col}_LOCAL_DEV"] = (
                    (series - local_mean) / local_std
                ).fillna(0.0)

    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Step 4: Signed log1p transform
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def signed_log1p(df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    """
    Apply sign(x) * log1p(|x|) to numeric feature columns.

    IMPORTANT: Skips binary indicator columns (*_CORRUPT) — these are
    already 0/1 and should not be distorted by the log transform.
    """
    df = df.copy()
    # Columns to skip: binary indicators and engineered ratio/correlation features
    _SKIP_SUFFIXES = ("_CORRUPT", "_RATIO", "_CORR", "_MISMATCH", "_RATE", "_DROP", "_TOTAL", "_NO_SUN")
    for col in feature_cols:
        if any(col.endswith(s) for s in _SKIP_SUFFIXES):
            continue  # preserve engineered features as-is
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            vals = df[col].astype(float)
            df[col] = np.sign(vals) * np.log1p(np.abs(vals))
    return df


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Step 5: Impute missing values
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def impute_missing(
    df: pd.DataFrame,
    feature_cols: List[str],
    imputer: Optional[SimpleImputer] = None,
) -> Tuple[pd.DataFrame, SimpleImputer]:
    """
    Impute remaining NaN values with the column median.

    Only operates on numeric columns. Non-numeric columns that survived
    encode_categoricals are dropped.
    """
    df = df.copy()

    valid_cols = [
        c for c in feature_cols
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c])
    ]

    non_numeric = [c for c in feature_cols if c in df.columns and c not in valid_cols]
    if non_numeric:
        df = df.drop(columns=non_numeric)

    if imputer is None:
        imputer = SimpleImputer(strategy="median")
        df[valid_cols] = imputer.fit_transform(df[valid_cols])
    else:
        trained_cols = list(imputer.feature_names_in_) if hasattr(imputer, "feature_names_in_") else valid_cols
        aligned_cols = [c for c in trained_cols if c in df.columns]
        if aligned_cols:
            df[aligned_cols] = imputer.transform(df[aligned_cols])

    return df, imputer


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Train / Test split
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def time_based_split(
    df: pd.DataFrame,
    val_fraction: float = 0.15,
    test_fraction: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split DataFrame into train / validation / test preserving temporal order.

    Each session (baseline, actuator_anomaly, turntable_anomaly) is split
    independently at the 60% / 75% chronological marks. This ensures ALL
    anomaly types appear in every split, preventing domain shift.

    The validation set is used for threshold tuning and early stopping.
    The test set is held out for final evaluation only.

    Returns
    -------
    (df_train, df_val, df_test)
    """
    train_frac = 1.0 - val_fraction - test_fraction

    if "session" in df.columns:
        train_parts, val_parts, test_parts = [], [], []

        for session_name in df["session"].unique():
            session_df = df[df["session"] == session_name].copy()
            n = len(session_df)
            train_end = int(n * train_frac)
            val_end = int(n * (train_frac + val_fraction))
            train_parts.append(session_df.iloc[:train_end].copy())
            val_parts.append(session_df.iloc[train_end:val_end].copy())
            test_parts.append(session_df.iloc[val_end:].copy())

        df_train = pd.concat(train_parts, ignore_index=True)
        df_val = pd.concat(val_parts, ignore_index=True)
        df_test = pd.concat(test_parts, ignore_index=True)

        if "PACKET_TIMESECONDS" in df.columns:
            df_train = df_train.sort_values("PACKET_TIMESECONDS").reset_index(drop=True)
            df_val = df_val.sort_values("PACKET_TIMESECONDS").reset_index(drop=True)
            df_test = df_test.sort_values("PACKET_TIMESECONDS").reset_index(drop=True)

        print(
            f"Session-based chronological split (60/15/25):\n"
            f"  Train: {len(df_train)} rows  "
            f"(normal={(df_train['label']==0).sum()}, anomaly={(df_train['label']==1).sum()})\n"
            f"  Val  : {len(df_val)} rows  "
            f"(normal={(df_val['label']==0).sum()}, anomaly={(df_val['label']==1).sum()})\n"
            f"  Test : {len(df_test)} rows  "
            f"(normal={(df_test['label']==0).sum()}, anomaly={(df_test['label']==1).sum()})"
        )
        return df_train, df_val, df_test

    # Fallback: simple chronological split
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_fraction))
    df_train = df.iloc[:train_end].copy()
    df_val = df.iloc[train_end:val_end].copy()
    df_test = df.iloc[val_end:].copy()
    print(f"Chronological split: train={len(df_train)}, val={len(df_val)}, test={len(df_test)}")
    return df_train, df_val, df_test


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Main pipeline entry point
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def prepare_for_training(
    df: pd.DataFrame,
    packet_type: Optional[str] = None,
    baseline_values: Optional[Dict[str, float]] = None,
    imputer: Optional[SimpleImputer] = None,
    label_encoders: Optional[Dict[str, LabelEncoder]] = None,
    feature_cols_order: Optional[List[str]] = None,
    is_training: bool = True,
) -> Tuple[np.ndarray, np.ndarray, List[str], Dict, SimpleImputer]:
    """
    Full preprocessing pipeline:
        encode → corruption indicators → rolling features → log1p → impute
        → align columns → return X, y arrays.

    Parameters
    ----------
    df                : Per-packet-type DataFrame from get_packet_df()
    packet_type       : "ADCS_PACKET", "EPS_PACKET", or "OBC_PACKET"
    baseline_values   : Pre-computed baseline constants for corruption indicators
    imputer           : Pre-fitted imputer (pass in for inference)
    label_encoders    : Pre-fitted LabelEncoders (pass in for inference)
    feature_cols_order: Canonical feature column order from training. When
                        provided (inference mode), the output X is aligned
                        to exactly these columns in this order. Missing
                        columns are filled with 0.0.
    is_training       : If True, fit baseline_values, imputer, and encoders.

    Returns
    -------
    X               : np.ndarray (n_samples, n_features)
    y               : np.ndarray (n_samples,) — 0 or 1
    feature_cols    : Ordered list of feature column names
    artefacts       : Dict with 'baseline_values', 'packet_type', 'label_encoders'
    imputer         : Fitted SimpleImputer
    """
    if packet_type is None:
        packet_type = _detect_packet_type(df)

    feature_cols = get_feature_cols(df)

    # Step 1: encode categoricals (ADCS_RUN_MODE etc.)
    df, fitted_encoders = encode_categoricals(
        df, feature_cols,
        label_encoders=None if is_training else label_encoders,
    )

    # Step 2: add corruption indicator features BEFORE log transform
    df, baseline_values = add_corruption_indicators(
        df,
        packet_type,
        baseline_values=None if is_training else baseline_values,
    )

    # Step 3: add rolling/delta temporal features (per-session)
    df = add_rolling_features(df, packet_type)

    # Refresh feature list after new columns were added
    feature_cols = get_feature_cols(df)

    # Step 4: signed log1p transform (skips _CORRUPT binary columns)
    df = signed_log1p(df, feature_cols)

    # Step 5: impute remaining NaN
    df, imputer = impute_missing(
        df,
        feature_cols,
        imputer=None if is_training else imputer,
    )

    # Rebuild feature list after any column drops
    feature_cols = get_feature_cols(df)

    # Step 6: align to canonical feature order (inference / test mode)
    if feature_cols_order is not None:
        aligned = pd.DataFrame(0.0, index=df.index, columns=feature_cols_order)
        for col in feature_cols_order:
            if col in df.columns:
                aligned[col] = df[col].values
        X = aligned.values.astype(np.float32)
        feature_cols = feature_cols_order
    else:
        X = df[feature_cols].values.astype(np.float32)

    y = df["label"].values.astype(int)

    artefacts = {
        "baseline_values": baseline_values,
        "packet_type": packet_type,
        "label_encoders": fitted_encoders,
    }

    return X, y, feature_cols, artefacts, imputer
