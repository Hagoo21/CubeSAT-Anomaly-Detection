"""
data_loader.py
==============
Loads all ESAT CubeSAT telemetry Excel files, assigns labels, and returns
clean per-packet-type DataFrames ready for feature engineering and training.

Data layout:
  - Row 0  : file path header (skip)
  - Row 1  : empty (skip)
  - Row 2  : column names  → header=2
  - Row 3+ : telemetry data

Each row in the raw data is one CCSDS telemetry packet. Because 8 different
packet types share the same 564-column spreadsheet, ~93% of values are NaN —
each row only populates the columns belonging to its own packet type.
We therefore filter by PACKET type before selecting features.
"""

import json
import os
import warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

# ─── Absolute paths ───────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASELINE_DIR = os.path.join(BASE_DIR, "data", "telemetry", "baseline")
ANOMALOUS_DIR = os.path.join(BASE_DIR, "data", "telemetry", "anomalous")

# Telemetry files with their anomaly labels.
# All baseline recordings (both 1Hz and 5Hz) are included as normal (label=0)
# so the model learns generalised "normal satellite behaviour" rather than
# overfitting to a single 5Hz session's specific sensor values.
TELEMETRY_FILES = [
    # ── Baseline (normal) sessions ────────────────────────────────────────
    {
        "path": os.path.join(BASELINE_DIR, "5hz_Baseline-Data-Collection_tlm.xlsx"),
        "label": 0,
        "session": "baseline_5hz",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_idle1_tlm.xlsx"),
        "label": 0,
        "session": "baseline_idle",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_charging_tlm.xlsx"),
        "label": 0,
        "session": "baseline_charging",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_manual_clockwise_tlm.xlsx"),
        "label": 0,
        "session": "baseline_manual_cw",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_manual_ccw_tlm.xlsx"),
        "label": 0,
        "session": "baseline_manual_ccw",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_reaction_wheel_tlm.xlsx"),
        "label": 0,
        "session": "baseline_reaction_wheel",
    },
    {
        "path": os.path.join(BASELINE_DIR, "1hz_magnetorquers_tlm.xlsx"),
        "label": 0,
        "session": "baseline_magnetorquers",
    },
    {
        "path": os.path.join(BASELINE_DIR, "Base-Data-Coll-Constantly-Move-Sun_tlm.xlsx"),
        "label": 0,
        "session": "baseline_constantly_move_sun",
    },
    {
        "path": os.path.join(BASELINE_DIR, "Base-Data-Coll-Move-Sun-90_tlm.xlsx"),
        "label": 0,
        "session": "baseline_move_sun_90",
    },
    {
        "path": os.path.join(BASELINE_DIR, "sunfollowing_incremental_90_tlm.xlsx"),
        "label": 0,
        "session": "baseline_sunfollowing_inc90",
    },
    # ── Anomalous sessions ────────────────────────────────────────────────
    # NOTE: OBC anomaly data removed — not needed for demo (stall detection only)
    {
        "path": os.path.join(ANOMALOUS_DIR, "Physical-Turntable-Anomalies_tlm.xlsx"),
        "label": 1,
        "session": "turntable_anomaly",
    },
]

# ─── Per-row anomaly windows ─────────────────────────────────────────────────
# Physical anomalies were only injected during short windows in the turntable
# recording. Rows outside these windows are normal satellite operation.
# Each tuple is (start_elapsed_s, end_elapsed_s).
ANOMALY_WINDOWS = {
    "turntable_anomaly": [
        # Each window spans from the duty-cycle command to the end of the
        # physical intervention + trailing buffer for physical lag.
        # Format: (start_elapsed_s, end_elapsed_s)
        # NOTE: removed (0, 17) — that was idle at duty=0, not a real anomaly
        (90,  102),   # 1:30  send 50%  -> 1:35 push 2s + buffer
        (180, 198),   # 3:00  send 65%  -> 3:10 hold 3s + buffer
        (300, 312),   # 5:00  reduce 50% -> 5:05 resist + buffer
        (360, 377),   # 6:00  drop 25%  -> 6:10 push + buffer
        (420, 437),   # 7:00  set 65%   -> 7:10 spin opposite + buffer
    ],
}
ANOMALY_WINDOW_BUFFER_S = 2.0  # extra trailing buffer for physical lag


def _discover_recordings():
    """Auto-discover UI recordings that have a _meta.json sidecar file.

    Returns a list of file_info dicts compatible with TELEMETRY_FILES,
    and registers any anomaly windows found in the sidecar.
    """
    discovered = []
    for directory, default_label in [(BASELINE_DIR, 0), (ANOMALOUS_DIR, 1)]:
        if not os.path.isdir(directory):
            continue
        for fname in sorted(os.listdir(directory)):
            if not fname.endswith("_meta.json"):
                continue
            meta_path = os.path.join(directory, fname)
            with open(meta_path) as f:
                meta = json.load(f)
            tlm_name = fname.replace("_meta.json", "_tlm.xlsx")
            tlm_path = os.path.join(directory, tlm_name)
            if not os.path.isfile(tlm_path):
                continue
            session = meta.get("session", fname.replace("_meta.json", ""))
            discovered.append({
                "path": tlm_path,
                "label": meta.get("label", default_label),
                "session": session,
            })
            # Register anomaly windows so _apply_anomaly_windows can use them
            windows = meta.get("anomaly_windows")
            if windows:
                ANOMALY_WINDOWS[session] = [tuple(w) for w in windows]
    return discovered


def _apply_anomaly_windows(df: pd.DataFrame, session: str) -> pd.DataFrame:
    """Re-label rows using time-windowed anomaly injection metadata.

    For sessions listed in ANOMALY_WINDOWS, only rows whose elapsed time
    falls within an injection window (+ trailing buffer) are labelled
    anomalous; all other rows are set to normal (label=0).

    Sessions not in ANOMALY_WINDOWS are returned unchanged.
    """
    if session not in ANOMALY_WINDOWS:
        return df

    # Each packet type stores its timestamp in a different suffixed column
    # (PACKET_TIMESECONDS, .1, .4, .13, etc.).  Coalesce all of them into
    # a single per-row timestamp so the window logic works across all packets.
    time_cols = [c for c in df.columns
                 if c == "PACKET_TIMESECONDS" or c.startswith("PACKET_TIMESECONDS.")]
    if not time_cols:
        print(f"    WARNING: no PACKET_TIMESECONDS columns found for {session}, skipping window labelling")
        return df

    # Coalesce: take the first non-NaN value across all time columns per row
    t = df[time_cols].bfill(axis=1).iloc[:, 0].astype(float)
    t_start = t.min()
    elapsed = t - t_start

    mask = pd.Series(False, index=df.index)
    for win_start, win_end in ANOMALY_WINDOWS[session]:
        mask |= (elapsed >= win_start) & (elapsed <= win_end + ANOMALY_WINDOW_BUFFER_S)

    df["label"] = mask.astype(int)

    n_anom = mask.sum()
    n_total = len(df)
    print(f"    Windowed labels: {n_anom} anomalous / {n_total} total ({100*n_anom/n_total:.1f}%)")

    return df


# Packet types that carry meaningful sensor data for anomaly detection.
# Each entry maps a packet name to the domain-relevant feature columns
# (columns that carry real sensor readings, not CCSDS protocol overhead).
PACKET_FEATURE_MAP = {
    "ADCS_PACKET": [
        "ADCS_RUN_MODE",
        "ADCS_TARGET_ATTITUDE",
        "ADCS_MAGNETIC_ANGLE",
        "ADCS_SOLAR_ANGLE",
        "ADCS_SOLAR_SENSOR_X_PLUS",
        "ADCS_SOLAR_SENSOR_Y_PLUS",
        "ADCS_SOLAR_SENSOR_X_MINUS",
        "ADCS_SOLAR_SENSOR_Y_MINUS",
        "ADCS_ROTATIONAL_SPEED",
        "ADCS_ATTITUDE_CONTROLLER_PROPORTIONAL_GAIN",
        "ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN",
        "ADCS_ATTITUDE_CONTROLLER_DERIVATIVE_GAIN",
        "ADCS_ATTITUDE_CONTROLLER_GYROSCOPE_USAGE",
        "ADCS_ACTUATOR",
        "ADCS_ATTITUDE_CONTROLLER_ERROR_DEADBAND",
        "ADCS_ATTITUDE_CONTROLLER_ERROR_DERIVATIVE_DEADBAND",
        "ADCS_ATTITUDE_CONTROLLER_DETUMBLING_THRESHOLD",
        "ADCS_WHEEL_DUTY_CYCLE",
        "ADCS_WHEEL_SPEED",
        "ADCS_WHEEL_CONTROLLER_PROPORTIONAL_GAIN",
        "ADCS_WHEEL_CONTROLLER_INTEGRAL_GAIN",
        "ADCS_WHEEL_CONTROLLER_DERIVATIVE_GAIN",
        "ADCS_MAGNETORQUER_ENABLE_DRIVER",
        "ADCS_MAGNETORQUER_XPOLARITY",
        "ADCS_MAGNETORQUER_YPOLARITY",
        "ADCS_GYROSCOPE_ERROR",
        "ADCS_MAGNETOMETER_ERROR",
    ],
    "EPS_PACKET": [
        "EPS_3V3_LINE_CURRENT",
        "EPS_3V3_LINE_VOLTAGE",
        "EPS_5V_LINE_CURRENT",
        "EPS_5V_LINE_VOLTAGE",
        "EPS_INPUT_LINE_CURRENT",
        "EPS_INPUT_LINE_VOLTAGE",
        "EPS_SOLAR_PANEL_1_INPUT_CURRENT",
        "EPS_SOLAR_PANEL_1_OUTPUT_CURRENT",
        "EPS_SOLAR_PANEL_1_VOLTAGE",
        "EPS_SOLAR_PANEL_2_INPUT_CURRENT",
        "EPS_SOLAR_PANEL_2_OUTPUT_CURRENT",
        "EPS_SOLAR_PANEL_2_VOLTAGE",
        "EPS_BATTERY_CURRENT",
        "EPS_BATTERY_TOTAL_VOLTAGE",
        "EPS_BATTERY_1_VOLTAGE",
        "EPS_BATTERY_2_VOLTAGE",
        "EPS_BATTERY_TEMPERATURE",
        "EPS_BATTERY_STATE_OF_CHARGE",
        "EPS_BATTERY_CONTROLLER_ERROR",
        "EPS_SOLAR_PANEL_1_TEMPERATURE",
        "EPS_SOLAR_PANEL_2_TEMPERATURE",
        "EPS_DIRECT_ENERGY_TRANSFER_CURRENT",
        "EPS_DIRECT_ENERGY_TRANSFER_VOLTAGE",
    ],
    "OBC_PACKET": [
        "OBC_PROCESSOR_LOAD",
        "OBC_STORE_TELEMETRY",
        "OBC_TELEMETRY_STORAGE_ERROR",
        "OBC_CLOCK_ERROR",
    ],
}

def _load_single_file(file_info: dict) -> pd.DataFrame:
    """Load one telemetry Excel file and attach label + session metadata."""
    path = file_info["path"]
    label = file_info["label"]
    session = file_info["session"]

    print(f"  Loading: {os.path.basename(path)} (label={label}, session={session})")
    df = pd.read_excel(path, header=2)
    df["label"] = label
    df["session"] = session
    df = _apply_anomaly_windows(df, session)
    return df


def load_all_telemetry(verbose: bool = True) -> pd.DataFrame:
    """
    Load and concatenate all telemetry files into a single DataFrame.

    Returns
    -------
    pd.DataFrame
        Combined raw telemetry (20,240 rows × 566 columns including
        'label' and 'session' metadata columns).
    """
    if verbose:
        print("Loading telemetry files...")

    frames = []
    for file_info in TELEMETRY_FILES:
        df = _load_single_file(file_info)
        frames.append(df)

    # Auto-discover UI recordings with _meta.json sidecars
    discovered = _discover_recordings()
    for file_info in discovered:
        if verbose:
            print(f"  [auto-discovered] ", end="")
        df = _load_single_file(file_info)
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)

    if verbose:
        print(f"\nCombined shape : {combined.shape}")
        print(f"Label distribution:\n{combined['label'].value_counts().to_string()}")
        print(f"Sessions       : {combined['session'].unique().tolist()}")
        print("\nPer-session label breakdown:")
        for sess in combined["session"].unique():
            s = combined[combined["session"] == sess]
            n0 = (s["label"] == 0).sum()
            n1 = (s["label"] == 1).sum()
            print(f"  {sess:<30} normal={n0:<6} anomaly={n1}")

    return combined


def get_packet_df(
    combined_df: pd.DataFrame,
    packet_type: str,
    nan_threshold: float = 0.5,
    include_synthetic: bool = False,
) -> pd.DataFrame:
    """
    Filter the combined DataFrame to a single packet type and select
    only the meaningful sensor features for that subsystem.

    CCSDS protocol columns (RECEIVED_COUNT, CCSDS_SEQUENCE_COUNT, etc.)
    are intentionally EXCLUDED — they are monotonically increasing
    per-session counters that would leak session identity into the model.

    Parameters
    ----------
    combined_df     : Full combined DataFrame from load_all_telemetry()
    packet_type     : One of the keys in PACKET_FEATURE_MAP
    nan_threshold   : Drop columns with NaN fraction above this threshold

    Returns
    -------
    pd.DataFrame
        Filtered DataFrame with sensor columns, label, session, and timestamp.
    """
    if packet_type not in PACKET_FEATURE_MAP:
        raise ValueError(
            f"Unknown packet type '{packet_type}'. "
            f"Available: {list(PACKET_FEATURE_MAP.keys())}"
        )

    sub = combined_df[combined_df["PACKET"] == packet_type].copy()

    # Desired sensor features for this packet type
    desired_features = PACKET_FEATURE_MAP[packet_type]

    # Some feature columns may have suffixes (.1, .13, etc.) from pandas
    # duplicate-column handling when loading the wide Excel format.
    # We resolve each feature name to its actual column name in the DataFrame.
    resolved = []
    for feat in desired_features:
        if feat in sub.columns:
            resolved.append(feat)
        else:
            # Try to find the suffixed version
            candidates = [c for c in sub.columns if c == feat or c.startswith(feat + ".")]
            if candidates:
                resolved.append(candidates[0])

    # Resolve the timestamp column (may have a suffix like .13)
    time_col = None
    if "PACKET_TIMESECONDS" in sub.columns:
        time_col = "PACKET_TIMESECONDS"
    else:
        time_candidates = [c for c in sub.columns if c.startswith("PACKET_TIMESECONDS")]
        if time_candidates:
            time_col = time_candidates[0]

    # Always keep label, session, timestamp + resolved sensor features
    keep = []
    if time_col:
        keep.append(time_col)
    keep += ["label", "session"] + resolved
    keep = list(dict.fromkeys(keep))  # deduplicate while preserving order
    keep = [c for c in keep if c in sub.columns]

    sub = sub[keep].copy()

    # Rename suffixed time column to a standard name for consistency
    if time_col and time_col != "PACKET_TIMESECONDS":
        sub = sub.rename(columns={time_col: "PACKET_TIMESECONDS"})

    # Drop columns exceeding NaN threshold
    nan_fractions = sub.isna().mean()
    good_cols = nan_fractions[nan_fractions <= nan_threshold].index.tolist()
    sub = sub[good_cols].copy()

    # Sort by time
    if "PACKET_TIMESECONDS" in sub.columns:
        sub = sub.sort_values("PACKET_TIMESECONDS").reset_index(drop=True)

    # Append synthetic data if requested (only for ADCS training)
    if include_synthetic and packet_type == "ADCS_PACKET":
        try:
            from ml_pipeline.generate_synthetic import generate_all_synthetic
            synth_dfs = generate_all_synthetic()
            if synth_dfs:
                # Only keep columns that exist in the real data
                real_cols = set(sub.columns)
                filtered_synth = []
                for sdf in synth_dfs:
                    common = [c for c in sdf.columns if c in real_cols]
                    s = sdf[common].copy()
                    # Fill missing columns with 0
                    for c in real_cols:
                        if c not in s.columns:
                            s[c] = 0.0
                    filtered_synth.append(s[sub.columns])
                synth_combined = pd.concat(filtered_synth, ignore_index=True)
                print(f"\n  Appending {len(synth_combined)} synthetic rows to {packet_type}")
                sub = pd.concat([sub, synth_combined], ignore_index=True)
        except Exception as e:
            print(f"  WARNING: Failed to load synthetic data: {e}")

    return sub


def describe_dataset(combined_df: pd.DataFrame) -> None:
    """Print a summary table of all packet types and their class balance."""
    print("\n" + "=" * 65)
    print(f"{'PACKET TYPE':<40} {'TOTAL':>6} {'NORMAL':>7} {'ANOMALY':>8}")
    print("=" * 65)
    for pkt in combined_df["PACKET"].dropna().unique():
        sub = combined_df[combined_df["PACKET"] == pkt]
        total = len(sub)
        normal = (sub["label"] == 0).sum()
        anomaly = (sub["label"] == 1).sum()
        print(f"{pkt:<40} {total:>6} {normal:>7} {anomaly:>8}")
    print("=" * 65)


if __name__ == "__main__":
    df_all = load_all_telemetry(verbose=True)
    describe_dataset(df_all)

    for pkt in PACKET_FEATURE_MAP:
        df_pkt = get_packet_df(df_all, pkt)
        print(f"\n{pkt}: shape={df_pkt.shape}, features={[c for c in df_pkt.columns if c not in ['label','session','PACKET_TIMESECONDS']]}")
