"""
live_inference.py
=================
Real-time anomaly detection for the live demo.

Tiered Alert System
-------------------
  HIGH CONFIDENCE : ADCS XGBoost strongly anomalous AND EPS corroborates
  WARNING         : ADCS XGBoost strongly anomalous alone
  ADVISORY        : Weak / borderline signal from either subsystem
  NOMINAL         : All subsystems clear

OBC is excluded from alert logic (zero discriminative signal) but still
scored and reported for completeness.

Two modes:
  1. WATCH MODE (default): monitors a folder for new Excel telemetry files
     and scores them immediately.
  2. SCORE FILE mode: score a single already-existing file and exit.

Usage
-----
    python live_inference.py --watch /path/to/incoming/folder
    python live_inference.py --file /path/to/telemetry.xlsx
    python live_inference.py --file /path/to/telemetry.xlsx --packet ADCS_PACKET
"""

import os
import sys
import time
import argparse
import warnings
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_pipeline.data_loader import PACKET_FEATURE_MAP, get_packet_df
from ml_pipeline.feature_engineering import prepare_for_training

warnings.filterwarnings("ignore")

# ─── Paths ──────────────────────────────────────────────────────────────────
MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# ─── Terminal colours ────────────────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
MAGENTA = "\033[95m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

# ─── Packets excluded from alert logic (still scored for reporting) ─────────
ALERT_EXCLUDED_PACKETS = {"OBC_PACKET"}


# ═══════════════════════════════════════════════════════════════════════════════
#  Model loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_models(exit_on_error: bool = True) -> dict:
    """Load all trained XGBoost and Isolation Forest model bundles.

    Parameters
    ----------
    exit_on_error : bool
        If True (default, CLI usage), calls sys.exit(1) when no models found.
        If False (library usage), raises FileNotFoundError instead.
    """
    bundles = {}
    for pkt in PACKET_FEATURE_MAP.keys():
        pkt_key = pkt.lower()
        xgb_path = os.path.join(MODELS_DIR, f"xgb_{pkt_key}.joblib")
        if_path  = os.path.join(MODELS_DIR, f"if_{pkt_key}.joblib")

        if not os.path.exists(xgb_path) or not os.path.exists(if_path):
            continue

        bundles[pkt] = {
            "xgb": joblib.load(xgb_path),
            "if":  joblib.load(if_path),
        }

    if not bundles:
        msg = f"No trained models found in {MODELS_DIR}. Run train_xgboost.py and train_isolation_forest.py first."
        if exit_on_error:
            print(f"{RED}[ERROR] {msg}{RESET}")
            sys.exit(1)
        else:
            raise FileNotFoundError(msg)

    print(f"{CYAN}Loaded models for: {list(bundles.keys())}{RESET}\n")
    return bundles


def score_rows_proba(
    df_raw: pd.DataFrame,
    bundles: dict,
    packet_type: str,
) -> np.ndarray:
    """Score individual rows and return per-row XGBoost anomaly probabilities.

    Used by the live server and preprocess to get per-frame anomaly scores
    rather than file-level aggregate percentages.

    Returns
    -------
    np.ndarray of shape (n_rows,) with anomaly probabilities in [0, 1].
    Returns empty array if packet_type not in bundles or no rows found.
    """
    if packet_type not in bundles:
        return np.array([])

    df_tmp = df_raw.copy()
    df_tmp["label"] = 0
    df_tmp["session"] = "live"

    sub = get_packet_df(df_tmp, packet_type)
    if len(sub) == 0:
        return np.array([])

    bundle_xgb = bundles[packet_type]["xgb"]

    X_xgb, _, _, _, _ = prepare_for_training(
        sub.copy(),
        packet_type=packet_type,
        baseline_values=bundle_xgb.get("baseline_values"),
        imputer=bundle_xgb["imputer"],
        label_encoders=bundle_xgb.get("label_encoders"),
        feature_cols_order=bundle_xgb["feature_cols"],
        is_training=False,
    )

    return bundle_xgb["model"].predict_proba(X_xgb)[:, 1]


# ═══════════════════════════════════════════════════════════════════════════════
#  Telemetry parsing
# ═══════════════════════════════════════════════════════════════════════════════

def parse_telemetry_file(filepath: str) -> Optional[pd.DataFrame]:
    """Load a CubeSAT telemetry Excel file and return the raw DataFrame."""
    try:
        df = pd.read_excel(filepath, header=2)
        if "PACKET" not in df.columns and "TARGET" not in df.columns:
            print(f"{YELLOW}  [SKIP] {os.path.basename(filepath)} — not a telemetry file{RESET}")
            return None
        return df
    except Exception as e:
        print(f"{YELLOW}  [SKIP] {os.path.basename(filepath)} — parse error: {e}{RESET}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
#  Scoring
# ═══════════════════════════════════════════════════════════════════════════════

def score_dataframe(
    df_raw: pd.DataFrame,
    bundles: dict,
    filename: str = "",
    packets_to_score: Optional[list] = None,
) -> dict:
    """
    Score all packet types in a telemetry DataFrame.

    Returns per-packet results dict with XGBoost and IF metrics.
    Uses the saved threshold from each model bundle (tuned on validation set).
    """
    results = {}
    packets = packets_to_score or list(bundles.keys())

    for pkt in packets:
        if pkt not in bundles:
            continue

        # Prepare the raw data with dummy label / session for get_packet_df
        df_tmp = df_raw.copy()
        df_tmp["label"] = 0
        df_tmp["session"] = "live"

        sub = get_packet_df(df_tmp, pkt)
        if len(sub) == 0:
            continue

        bundle_xgb = bundles[pkt]["xgb"]
        bundle_if  = bundles[pkt]["if"]

        # ── XGBoost scoring ──────────────────────────────────────────────
        X_xgb, _, _, _, _ = prepare_for_training(
            sub.copy(),
            packet_type=pkt,
            baseline_values=bundle_xgb.get("baseline_values"),
            imputer=bundle_xgb["imputer"],
            label_encoders=bundle_xgb.get("label_encoders"),
            feature_cols_order=bundle_xgb["feature_cols"],
            is_training=False,
        )

        xgb_threshold = bundle_xgb.get("threshold", 0.5)
        xgb_probs = bundle_xgb["model"].predict_proba(X_xgb)[:, 1]
        xgb_alert_pct = (xgb_probs >= xgb_threshold).mean() * 100

        # ── Isolation Forest scoring ─────────────────────────────────────
        X_if, _, _, _, _ = prepare_for_training(
            sub.copy(),
            packet_type=pkt,
            baseline_values=bundle_if.get("baseline_values"),
            imputer=bundle_if["imputer"],
            label_encoders=bundle_if.get("label_encoders"),
            feature_cols_order=bundle_if["feature_cols"],
            is_training=False,
        )

        if_threshold = bundle_if["threshold"]
        if_scores = bundle_if["model"].score_samples(X_if)
        if_alert_pct = (if_scores < if_threshold).mean() * 100

        results[pkt] = {
            "n_rows": len(sub),
            "xgb_anomaly_pct": round(xgb_alert_pct, 1),
            "if_anomaly_pct": round(if_alert_pct, 1),
            "xgb_mean_prob": round(float(xgb_probs.mean()), 4),
            "xgb_threshold": round(xgb_threshold, 4),
            "if_threshold": round(float(if_threshold), 4),
        }

    return results


# ═══════════════════════════════════════════════════════════════════════════════
#  Tiered alert logic
# ═══════════════════════════════════════════════════════════════════════════════

def determine_alert_level(results: dict) -> str:
    """
    Determine overall alert level using tiered logic.

    HIGH CONFIDENCE : ADCS XGBoost strong (>30% of rows exceed threshold)
                      AND EPS corroborates (>30%)
    WARNING         : ADCS XGBoost strong (>30%) alone
    ADVISORY        : Any non-excluded packet has weak signal (>15% but ≤30%)
    NOMINAL         : All clear
    """
    # Gather alert percentages only from non-excluded packets
    adcs_xgb = results.get("ADCS_PACKET", {}).get("xgb_anomaly_pct", 0)
    eps_xgb  = results.get("EPS_PACKET", {}).get("xgb_anomaly_pct", 0)

    adcs_strong = adcs_xgb > 30
    eps_strong  = eps_xgb > 30

    if adcs_strong and eps_strong:
        return "HIGH"
    if adcs_strong:
        return "WARNING"

    # Check for any weak signals
    for pkt, res in results.items():
        if pkt in ALERT_EXCLUDED_PACKETS:
            continue
        if res.get("xgb_anomaly_pct", 0) > 15 or res.get("if_anomaly_pct", 0) > 30:
            return "ADVISORY"

    return "NOMINAL"


# ═══════════════════════════════════════════════════════════════════════════════
#  Output formatting
# ═══════════════════════════════════════════════════════════════════════════════

ALERT_STYLES = {
    "HIGH":     (RED,    "⚠  HIGH-CONFIDENCE ANOMALY — review telemetry immediately"),
    "WARNING":  (YELLOW, "⚠  WARNING — anomaly signal from ADCS, EPS not corroborating"),
    "ADVISORY": (MAGENTA, "⚡ ADVISORY — weak / borderline anomaly signal detected"),
    "NOMINAL":  (GREEN,  "✓  All subsystems nominal"),
}


def print_results(results: dict, filename: str, elapsed_ms: float) -> None:
    """Pretty-print scoring results with tiered alert banner."""
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    print(f"\n{BOLD}{'─'*72}{RESET}")
    print(f"{BOLD}[{ts}] File: {os.path.basename(filename)}  ({elapsed_ms:.0f} ms){RESET}")
    print(f"{'─'*72}")

    for pkt, res in results.items():
        excluded_tag = f" {CYAN}[info only]{RESET}" if pkt in ALERT_EXCLUDED_PACKETS else ""

        xgb_pct = res["xgb_anomaly_pct"]
        if_pct  = res["if_anomaly_pct"]

        # Colour per-packet status
        if pkt in ALERT_EXCLUDED_PACKETS:
            xgb_col = CYAN
            if_col  = CYAN
        else:
            xgb_col = RED if xgb_pct > 30 else (YELLOW if xgb_pct > 15 else GREEN)
            if_col  = RED if if_pct > 40  else (YELLOW if if_pct > 20  else GREEN)

        print(
            f"  {pkt:<25}{excluded_tag}\n"
            f"    XGB: {xgb_col}{xgb_pct:>5.1f}% anomalous{RESET} (thresh={res['xgb_threshold']:.3f})  "
            f"IF: {if_col}{if_pct:>5.1f}% anomalous{RESET} (thresh={res['if_threshold']:.4f})"
        )

    alert_level = determine_alert_level(results)
    colour, message = ALERT_STYLES[alert_level]

    print(f"{'─'*72}")
    print(f"{colour}{BOLD}  {message}{RESET}")
    print(f"{BOLD}{'─'*72}{RESET}\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  Watch mode
# ═══════════════════════════════════════════════════════════════════════════════

def watch_folder(folder: str, bundles: dict, poll_interval: float = 1.0) -> None:
    """Poll a folder for new .xlsx files and score them as they arrive."""
    print(f"{CYAN}{BOLD}Watching folder: {folder}{RESET}")
    print(f"{CYAN}Press Ctrl+C to stop.{RESET}\n")

    seen_files = set(os.listdir(folder))

    try:
        while True:
            current_files = set(os.listdir(folder))
            new_files = current_files - seen_files

            for fname in sorted(new_files):
                if not fname.lower().endswith(".xlsx"):
                    seen_files.add(fname)
                    continue

                filepath = os.path.join(folder, fname)
                time.sleep(0.3)

                t0 = time.perf_counter()
                df_raw = parse_telemetry_file(filepath)
                if df_raw is not None:
                    results = score_dataframe(df_raw, bundles, filename=filepath)
                    elapsed = (time.perf_counter() - t0) * 1000
                    print_results(results, filepath, elapsed)

                seen_files.add(fname)

            time.sleep(poll_interval)

    except KeyboardInterrupt:
        print(f"\n{CYAN}Watcher stopped.{RESET}")


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="CubeSAT Live Anomaly Detection")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--watch", metavar="FOLDER", help="Folder to monitor for new telemetry files")
    group.add_argument("--file",  metavar="FILE",   help="Single telemetry file to score")
    parser.add_argument("--packet", metavar="PACKET_TYPE", default=None,
                        help="Score only this packet type (default: all)")
    args = parser.parse_args()

    bundles = load_models()
    packets = [args.packet] if args.packet else None

    if args.watch:
        if not os.path.isdir(args.watch):
            print(f"{RED}[ERROR] Folder not found: {args.watch}{RESET}")
            sys.exit(1)
        watch_folder(args.watch, bundles)

    elif args.file:
        if not os.path.isfile(args.file):
            print(f"{RED}[ERROR] File not found: {args.file}{RESET}")
            sys.exit(1)
        t0 = time.perf_counter()
        df_raw = parse_telemetry_file(args.file)
        if df_raw is not None:
            results = score_dataframe(df_raw, bundles, filename=args.file, packets_to_score=packets)
            elapsed = (time.perf_counter() - t0) * 1000
            print_results(results, args.file, elapsed)


if __name__ == "__main__":
    main()
