"""Shared SHAP utilities for anomaly traceability.

Provides display-name formatting and top-contributor extraction
from SHAP value matrices, used by both preprocess.py (recordings)
and live_server.py (real-time).
"""

import numpy as np

# Suffix -> display label mapping
_SUFFIX_MAP = {
    "_ROLL_MEAN": " (Rolling Mean)",
    "_ROLL_STD": " (Rolling Std)",
    "_DELTA": " (Delta)",
    "_LOCAL_DEV": " (Local Dev)",
    "_CORRUPT": " (Corruption)",
}


def make_display_name(feature_col: str) -> str:
    """ADCS_WHEEL_SPEED_ROLL_STD -> 'Wheel Speed (Rolling Std)'"""
    name = feature_col
    # Strip packet prefix
    for prefix in ("ADCS_", "EPS_", "OBC_"):
        if name.startswith(prefix):
            name = name[len(prefix):]
            break
    # Check for known suffixes
    suffix_label = ""
    for suffix, label in _SUFFIX_MAP.items():
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            suffix_label = label
            break
    # Title case, replace underscores
    display = name.replace("_", " ").title()
    return display + suffix_label


def get_top_shap(shap_matrix, feature_names, top_n=5):
    """Given SHAP matrix (n_rows, n_features), return top contributors.

    Returns list of {"name": display_name, "value": round(mean_abs_shap, 4)}
    sorted by descending importance.
    """
    mean_abs = np.mean(np.abs(shap_matrix), axis=0)
    top_indices = np.argsort(mean_abs)[::-1][:top_n]
    return [
        {"name": make_display_name(feature_names[i]), "value": round(float(mean_abs[i]), 4)}
        for i in top_indices
        if mean_abs[i] > 0
    ]
