"""
poster_visuals.py
=================
Generate publication-quality visuals for the CubeSAT Anomaly Detection
poster presentation.

All plots are saved to ml_pipeline/poster_plots/ at 300 DPI with clean
styling suitable for printing on a poster board.

Usage:
    python3 ml_pipeline/poster_visuals.py
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_curve, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_pipeline.data_loader import load_all_telemetry, get_packet_df, PACKET_FEATURE_MAP
from ml_pipeline.feature_engineering import (
    prepare_for_training,
    time_based_split,
    get_feature_cols,
)

warnings.filterwarnings("ignore")

# ─── Output directory ────────────────────────────────────────────────────────
POSTER_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "poster_plots")
os.makedirs(POSTER_DIR, exist_ok=True)

# ─── Easy-to-edit poster placeholders ───────────────────────────────────────
# These are intentionally gathered in one place so poster tweaks do not require
# hunting through the plotting logic.
PLOT_DPI = 300
TIME_AXIS_LABEL = "Sample Index (5 Hz)"
DEFAULT_ADCS_TIMESERIES_COLS = [
    "ADCS_WHEEL_SPEED",
    "ADCS_ROTATIONAL_SPEED",
    "ADCS_MAGNETIC_ANGLE",
    "ADCS_SOLAR_ANGLE",
]
SESSION_TIME_MARKERS = {
    # Optional approximate onset markers for poster annotation.
    # Set to None to suppress a vertical onset line.
    "baseline": None,
    "actuator_anomaly": None,
    "turntable_anomaly": None,
}
POSTER_METRICS = {
    "ADCS XGBoost": {"AUC": 0.9355, "F1": 0.9248},
    "EPS XGBoost": {"AUC": 0.6810, "F1": 0.7473},
    # Kept intentionally de-emphasized for poster context only.
    "OBC XGBoost": {"AUC": 0.5000, "F1": 0.8317},
}
FILE_LEVEL_ALERT_SUMMARY = [
    {"file": "Baseline", "adcs": 7.3, "eps": 19.3, "alert": "ADVISORY"},
    {"file": "Actuator Anomaly", "adcs": 97.3, "eps": 81.7, "alert": "HIGH"},
    {"file": "Turntable Anomaly", "adcs": 99.4, "eps": 91.1, "alert": "HIGH"},
]

# ─── Poster styling ─────────────────────────────────────────────────────────
PALETTE = {
    "normal": "#2196F3",       # blue
    "actuator": "#F44336",     # red
    "turntable": "#FF9800",    # orange
    "anomaly": "#E53935",      # red for combined anomaly
    "bg": "#FAFAFA",           # light background
    "grid": "#E0E0E0",        # subtle grid
}

SESSION_COLORS = {
    "baseline": PALETTE["normal"],
    "actuator_anomaly": PALETTE["actuator"],
    "turntable_anomaly": PALETTE["turntable"],
}

SESSION_LABELS = {
    "baseline": "Baseline (Normal)",
    "actuator_anomaly": "OBC Corruption Anomaly",
    "turntable_anomaly": "Turntable Anomaly",
}


def set_poster_style():
    """Apply clean, large-font styling for poster readability."""
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": PALETTE["bg"],
        "axes.grid": True,
        "axes.grid.which": "major",
        "grid.color": PALETTE["grid"],
        "grid.linewidth": 0.5,
        "font.family": "sans-serif",
        "font.size": 14,
        "axes.titlesize": 18,
        "axes.labelsize": 15,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 22,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, name):
    path = os.path.join(POSTER_DIR, f"{name}.png")
    fig.savefig(path, dpi=PLOT_DPI, bbox_inches="tight", facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  ✓ Saved: {path}")


def _first_available_columns(df: pd.DataFrame, candidates, limit=4):
    """Return the first available numeric-like columns from a candidate list."""
    available = []
    for col in candidates:
        if col in df.columns:
            available.append(col)
        if len(available) >= limit:
            break
    if available:
        return available

    fallback = []
    for col in df.columns:
        if col in ("label", "session", "PACKET_TIMESECONDS", "PACKET"):
            continue
        if pd.api.types.is_numeric_dtype(df[col]) or pd.to_numeric(df[col], errors="coerce").notna().sum() > 0:
            fallback.append(col)
        if len(fallback) >= limit:
            break
    return fallback


def _session_span(ax, start, end, color, label=None, alpha=0.08):
    """Draw a subtle shaded region for a session or anomaly segment."""
    ax.axvspan(start, end, color=color, alpha=alpha, linewidth=0)
    if label:
        ax.text((start + end) / 2, 0.98, label, ha="center", va="top",
                transform=ax.get_xaxis_transform(), fontsize=10, color=color,
                fontweight="bold")


def _style_axis_for_poster(ax, title, xlabel=None, ylabel=None):
    ax.set_title(title, fontsize=17, pad=10, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=14)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=14)
    ax.grid(True, alpha=0.25)
    ax.spines["left"].set_color("#9E9E9E")
    ax.spines["bottom"].set_color("#9E9E9E")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 1: Data Sparsity Heatmap
# ═══════════════════════════════════════════════════════════════════════════════

def plot_data_sparsity(df_all):
    """Show the raw data NaN pattern — illustrates the CCSDS multiplexing challenge."""
    print("\n[1/9] Data Sparsity Heatmap...")

    # Sample 200 rows evenly across the dataset for visual clarity
    sample_idx = np.linspace(0, len(df_all) - 1, 200, dtype=int)
    sample = df_all.iloc[sample_idx]

    # Only keep data columns (exclude label, session, etc.)
    data_cols = [c for c in sample.columns if c not in ("label", "session")]
    # Limit to 100 columns for readability
    data_cols = data_cols[:100]
    not_nan = sample[data_cols].notna().astype(int)

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.imshow(not_nan.values, aspect="auto", cmap="Blues", interpolation="none")
    ax.set_xlabel("Feature Columns (first 100 of 564)")
    ax.set_ylabel("Telemetry Rows (sampled)")
    ax.set_title("Raw Telemetry Data: ~93% of Values are NaN\n(Blue = data present, White = NaN)")
    ax.set_xticks([])

    # Add packet type annotations on the right
    if "PACKET" in df_all.columns:
        packets = df_all.iloc[sample_idx]["PACKET"].values
        unique_packets = []
        for i, p in enumerate(packets):
            if not unique_packets or unique_packets[-1][1] != p:
                unique_packets.append((i, p))

    fig.tight_layout()
    save_fig(fig, "01_data_sparsity_heatmap")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 2: Session Class Distribution
# ═══════════════════════════════════════════════════════════════════════════════

def plot_class_distribution(df_all):
    """Bar chart showing the dataset composition across sessions."""
    print("[2/9] Class Distribution...")

    session_counts = df_all.groupby(["session", "label"]).size().reset_index(name="count")

    fig, ax = plt.subplots(figsize=(10, 5))

    sessions = ["baseline", "actuator_anomaly", "turntable_anomaly"]
    x = np.arange(len(sessions))
    counts = [len(df_all[df_all["session"] == s]) for s in sessions]
    colors = [SESSION_COLORS[s] for s in sessions]
    labels = [SESSION_LABELS[s] for s in sessions]

    bars = ax.bar(x, counts, color=colors, width=0.6, edgecolor="white", linewidth=1.5)

    # Add count labels on bars
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{count:,}", ha="center", va="bottom", fontweight="bold", fontsize=14)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylabel("Number of Telemetry Rows")
    ax.set_title("Dataset Composition: 20,240 Total Rows Across 3 Sessions")
    ax.set_ylim(0, max(counts) * 1.15)

    # Add label annotations
    ax.annotate("Normal", xy=(0, counts[0] * 0.5), ha="center",
                fontsize=16, fontweight="bold", color="white")
    ax.annotate("Anomaly", xy=(1, counts[1] * 0.5), ha="center",
                fontsize=16, fontweight="bold", color="white")
    ax.annotate("Anomaly", xy=(2, counts[2] * 0.5), ha="center",
                fontsize=16, fontweight="bold", color="white")

    fig.tight_layout()
    save_fig(fig, "02_class_distribution")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 3: Time Series — Key ADCS Features by Session
# ═══════════════════════════════════════════════════════════════════════════════

def plot_time_series(df_all):
    """
    Poster figure 1: ADCS anomaly time-series plot using real telemetry columns,
    with session/anomaly regions highlighted and graceful fallback columns.
    """
    print("[3/12] ADCS Anomaly Time-Series...")

    df_adcs = get_packet_df(df_all, "ADCS_PACKET")
    features = _first_available_columns(df_adcs, DEFAULT_ADCS_TIMESERIES_COLS, limit=4)

    if not features:
        print("    Skipping — no suitable ADCS numeric columns found")
        return

    fig, axes = plt.subplots(len(features), 1, figsize=(15, max(8, 3.1 * len(features))), sharex=True)
    if len(features) == 1:
        axes = [axes]

    sessions = ["baseline", "actuator_anomaly", "turntable_anomaly"]
    x_offset = 0
    session_ranges = []

    for session in sessions:
        sub = df_adcs[df_adcs["session"] == session].reset_index(drop=True)
        start = x_offset
        end = x_offset + len(sub) - 1
        session_ranges.append((session, start, end, sub))
        x_offset = end + 1 + 30  # visual gap between sessions

    for ax, feat in zip(axes, features):
        feat_display = feat.replace("ADCS_", "").replace("_", " ").title()
        for session, start, end, sub in session_ranges:
            vals = pd.to_numeric(sub.get(feat), errors="coerce")
            x = np.arange(start, start + len(sub))
            ax.plot(
                x,
                vals.values,
                color=SESSION_COLORS[session],
                linewidth=1.2,
                alpha=0.9,
                label=SESSION_LABELS[session] if feat == features[0] else None,
            )
            _session_span(ax, start, end, SESSION_COLORS[session], alpha=0.06)

            onset = SESSION_TIME_MARKERS.get(session)
            if onset is not None and 0 <= onset < len(sub):
                ax.axvline(start + onset, color=SESSION_COLORS[session], linestyle="--", linewidth=1.2, alpha=0.9)

        _style_axis_for_poster(ax, f"{feat_display}", ylabel=feat_display)

    axes[-1].set_xlabel(TIME_AXIS_LABEL, fontsize=14)
    axes[0].legend(loc="upper right", framealpha=0.95, ncol=3)
    fig.suptitle("ADCS Telemetry Time-Series with Anomaly Regions Highlighted",
                 fontsize=21, y=1.01, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "03_time_series_adcs")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 4: Normal vs Anomaly Feature Distributions (Violin Plots)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_feature_distributions(df_all):
    """Violin plots showing how features shift between normal and anomaly."""
    print("[4/9] Feature Distribution Violin Plots...")

    df_adcs = get_packet_df(df_all, "ADCS_PACKET")

    features = [
        "ADCS_WHEEL_SPEED",
        "ADCS_WHEEL_DUTY_CYCLE",
        "ADCS_ROTATIONAL_SPEED",
        "ADCS_MAGNETIC_ANGLE",
        "ADCS_SOLAR_ANGLE",
    ]
    feature_labels = [
        "Wheel Speed",
        "Wheel Duty Cycle",
        "Rotational Speed",
        "Magnetic Angle",
        "Solar Angle",
    ]

    # Create label column for plotting
    df_plot = df_adcs[features + ["session"]].copy()
    for f in features:
        df_plot[f] = pd.to_numeric(df_plot[f], errors="coerce")
    df_plot["Status"] = df_plot["session"].map(
        lambda s: "Normal" if s == "baseline" else "Anomaly"
    )

    fig, axes = plt.subplots(1, len(features), figsize=(18, 5))

    for i, (feat, label) in enumerate(zip(features, feature_labels)):
        ax = axes[i]
        parts = ax.violinplot(
            [df_plot[df_plot["Status"] == "Normal"][feat].dropna().values,
             df_plot[df_plot["Status"] == "Anomaly"][feat].dropna().values],
            positions=[0, 1],
            showmeans=True,
            showmedians=True,
        )

        # Color the violins
        colors = [PALETTE["normal"], PALETTE["anomaly"]]
        for pc, color in zip(parts["bodies"], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)

        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Normal", "Anomaly"], fontsize=12)
        ax.set_title(label, fontsize=14)

    fig.suptitle("ADCS Feature Distributions: Normal vs Anomaly", fontsize=20, y=1.02)
    fig.tight_layout()
    save_fig(fig, "04_feature_distributions_violin")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 5: Corruption Magnitude — Before/After Log1p Transform
# ═══════════════════════════════════════════════════════════════════════════════

def plot_corruption_transform(df_all):
    """Show the extreme OBC corruption values and how log1p compresses them."""
    print("[5/9] Corruption Magnitude Visualization...")

    df_adcs = get_packet_df(df_all, "ADCS_PACKET")
    col = "ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN"

    if col not in df_adcs.columns:
        print(f"    Skipping — {col} not found")
        return

    raw_vals = pd.to_numeric(df_adcs[col], errors="coerce").dropna()
    log_vals = np.sign(raw_vals) * np.log1p(np.abs(raw_vals))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Before transform
    for session in ["baseline", "actuator_anomaly", "turntable_anomaly"]:
        mask = df_adcs["session"] == session
        vals = pd.to_numeric(df_adcs.loc[mask, col], errors="coerce").dropna()
        ax1.hist(vals, bins=80, alpha=0.6, color=SESSION_COLORS[session],
                 label=SESSION_LABELS[session])

    ax1.set_title("Before Transform (Raw Values)", fontsize=15)
    ax1.set_xlabel(col.replace("ADCS_", ""), fontsize=11)
    ax1.set_ylabel("Count")
    ax1.legend(fontsize=10)
    ax1.set_yscale("log")

    # After log1p transform
    for session in ["baseline", "actuator_anomaly", "turntable_anomaly"]:
        mask = df_adcs["session"] == session
        vals = pd.to_numeric(df_adcs.loc[mask, col], errors="coerce").dropna()
        transformed = np.sign(vals) * np.log1p(np.abs(vals))
        ax2.hist(transformed, bins=80, alpha=0.6, color=SESSION_COLORS[session],
                 label=SESSION_LABELS[session])

    ax2.set_title("After sign(x) · log(1+|x|) Transform", fontsize=15)
    ax2.set_xlabel(f"Transformed {col.replace('ADCS_', '')}", fontsize=11)
    ax2.set_ylabel("Count")
    ax2.legend(fontsize=10)

    fig.suptitle(
        "OBC Memory Corruption: Values Spike to 10³⁸\nLog1p Compresses Range While Preserving Signal",
        fontsize=18, y=1.05,
    )
    fig.tight_layout()
    save_fig(fig, "05_corruption_log1p_transform")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 6: Combined ROC Curves (Both Models, All Packets)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_combined_roc(df_all):
    """ROC curves for XGBoost and IF on ADCS and EPS, all on one figure."""
    print("[6/9] Combined ROC Curves...")

    import joblib

    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    for ax, pkt, title in [
        (ax1, "ADCS_PACKET", "ADCS Packet"),
        (ax2, "EPS_PACKET", "EPS Packet"),
    ]:
        df_pkt = get_packet_df(df_all, pkt)
        _, _, df_test = time_based_split(df_pkt)

        # XGBoost
        xgb_path = os.path.join(models_dir, f"xgb_{pkt.lower()}.joblib")
        if os.path.exists(xgb_path):
            bundle = joblib.load(xgb_path)
            X_test, y_test, _, _, _ = prepare_for_training(
                df_test, packet_type=pkt,
                baseline_values=bundle["baseline_values"],
                imputer=bundle["imputer"],
                label_encoders=bundle.get("label_encoders"),
                feature_cols_order=bundle["feature_cols"],
                is_training=False,
            )
            y_prob = bundle["model"].predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            ax.plot(fpr, tpr, color="#1565C0", linewidth=2.5,
                    label=f"XGBoost (AUC = {auc:.3f})")

        # Isolation Forest
        if_path = os.path.join(models_dir, f"if_{pkt.lower()}.joblib")
        if os.path.exists(if_path):
            bundle_if = joblib.load(if_path)
            X_test_if, y_test_if, _, _, _ = prepare_for_training(
                df_test, packet_type=pkt,
                baseline_values=bundle_if["baseline_values"],
                imputer=bundle_if["imputer"],
                label_encoders=bundle_if.get("label_encoders"),
                feature_cols_order=bundle_if["feature_cols"],
                is_training=False,
            )
            scores = bundle_if["model"].score_samples(X_test_if)
            fpr_if, tpr_if, _ = roc_curve(y_test_if, -scores)
            auc_if = roc_auc_score(y_test_if, -scores)
            ax.plot(fpr_if, tpr_if, color="#E65100", linewidth=2.5, linestyle="--",
                    label=f"Isolation Forest (AUC = {auc_if:.3f})")

        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("False Positive Rate", fontsize=13)
        ax.set_ylabel("True Positive Rate", fontsize=13)
        ax.set_title(title, fontsize=16)
        ax.legend(loc="lower right", fontsize=12)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)

    fig.suptitle("ROC Curves: XGBoost vs Isolation Forest", fontsize=20, y=1.02)
    fig.tight_layout()
    save_fig(fig, "06_combined_roc_curves")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 7: t-SNE / PCA Scatter Plot
# ═══════════════════════════════════════════════════════════════════════════════

def plot_tsne_pca(df_all):
    """2D projection showing normal vs anomaly clustering."""
    print("[7/9] t-SNE & PCA Scatter Plots...")

    df_adcs = get_packet_df(df_all, "ADCS_PACKET")
    X, y, feature_cols, _, _ = prepare_for_training(df_adcs, packet_type="ADCS_PACKET", is_training=True)

    sessions = df_adcs["session"].values

    # Subsample for speed (t-SNE is O(n²))
    n_sample = min(2000, len(X))
    rng = np.random.RandomState(42)
    idx = rng.choice(len(X), n_sample, replace=False)
    X_sub = X[idx]
    y_sub = y[idx]
    sessions_sub = sessions[idx]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # PCA
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_sub)

    for session in ["baseline", "actuator_anomaly", "turntable_anomaly"]:
        mask = sessions_sub == session
        ax1.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            c=SESSION_COLORS[session],
            label=SESSION_LABELS[session],
            alpha=0.5, s=15, edgecolors="none",
        )

    ax1.set_title(f"PCA Projection\n(Var explained: {pca.explained_variance_ratio_.sum():.1%})",
                  fontsize=15)
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
    ax1.legend(fontsize=11, markerscale=3)

    # t-SNE
    print("    Running t-SNE (this may take ~30 seconds)...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
    X_tsne = tsne.fit_transform(X_sub)

    for session in ["baseline", "actuator_anomaly", "turntable_anomaly"]:
        mask = sessions_sub == session
        ax2.scatter(
            X_tsne[mask, 0], X_tsne[mask, 1],
            c=SESSION_COLORS[session],
            label=SESSION_LABELS[session],
            alpha=0.5, s=15, edgecolors="none",
        )

    ax2.set_title("t-SNE Projection", fontsize=15)
    ax2.set_xlabel("t-SNE 1")
    ax2.set_ylabel("t-SNE 2")
    ax2.legend(fontsize=11, markerscale=3)

    fig.suptitle("Feature Space Visualization: Normal vs Anomaly Sessions",
                 fontsize=20, y=1.02)
    fig.tight_layout()
    save_fig(fig, "07_tsne_pca_scatter")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 8: Model Comparison Bar Chart
# ═══════════════════════════════════════════════════════════════════════════════

def plot_model_comparison():
    """Poster figure 3: compact performance chart emphasizing ADCS and EPS XGBoost."""
    print("[8/12] Compact Performance Chart...")

    labels = ["ADCS XGBoost", "EPS XGBoost", "OBC XGBoost"]
    auc_vals = [POSTER_METRICS[k]["AUC"] for k in labels]
    f1_vals = [POSTER_METRICS[k]["F1"] for k in labels]

    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(labels))
    width = 0.32
    colors_auc = ["#0D47A1", "#1565C0", "#B0BEC5"]
    colors_f1 = ["#C62828", "#EF6C00", "#CFD8DC"]

    bars_auc = ax.bar(x - width / 2, auc_vals, width, color=colors_auc, edgecolor="white", label="AUC")
    bars_f1 = ax.bar(x + width / 2, f1_vals, width, color=colors_f1, edgecolor="white", label="F1")

    for bars in (bars_auc, bars_f1):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{bar.get_height():.3f}", ha="center", va="bottom",
                    fontsize=12, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=13)
    ax.set_ylim(0, 1.05)
    _style_axis_for_poster(ax, "Model Performance (Poster Summary)", ylabel="Score")
    ax.legend(loc="upper right", framealpha=0.95)

    # Visually de-emphasize OBC in case it is kept on the poster for context.
    for idx in [2]:
        ax.get_xticklabels()[idx].set_color("#90A4AE")

    ax.annotate("Primary result", xy=(x[0], max(auc_vals[0], f1_vals[0]) + 0.03),
                xytext=(x[0] - 0.35, 1.0), arrowprops=dict(arrowstyle="->", lw=1.5, color="#37474F"),
                fontsize=11, color="#37474F", fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "08_model_comparison")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 9: XGBoost Feature Importance (Poster Quality)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_feature_importance_poster():
    """Clean poster-quality feature importance for ADCS packet."""
    print("[9/9] Feature Importance (Poster Quality)...")

    import joblib

    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    xgb_path = os.path.join(models_dir, "xgb_adcs_packet.joblib")

    if not os.path.exists(xgb_path):
        print("    Skipping — ADCS model not found")
        return

    bundle = joblib.load(xgb_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    importances = model.feature_importances_

    # Top 15 features
    top_n = 15
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_cols[i].replace("ADCS_", "").replace("_", " ").title()
                    for i in indices]
    top_scores = importances[indices]

    fig, ax = plt.subplots(figsize=(10, 7))

    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))[::-1]
    bars = ax.barh(range(top_n), top_scores[::-1], color=colors, edgecolor="white", height=0.7)

    ax.set_yticks(range(top_n))
    ax.set_yticklabels(top_features[::-1], fontsize=12)
    ax.set_xlabel("Feature Importance (Gain)", fontsize=14)
    ax.set_title("Top 15 Most Important Features — ADCS Packet (XGBoost)",
                 fontsize=17, pad=15)

    # Add value labels
    for i, (bar, score) in enumerate(zip(bars, top_scores[::-1])):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{score:.3f}", va="center", fontsize=11, fontweight="bold")

    fig.tight_layout()
    save_fig(fig, "09_feature_importance_poster")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 10: Pipeline Architecture Diagram
# ═══════════════════════════════════════════════════════════════════════════════

def plot_pipeline_architecture():
    """Poster figure 2: simplified box-and-arrow ML pipeline diagram."""
    print("[10/12] Pipeline Architecture Diagram...")

    fig, ax = plt.subplots(figsize=(7.5, 12.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 20)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    # ── Define pipeline stages ──────────────────────────────────────────────
    stages = [
        {"label": "Raw Telemetry\n(Excel, CCSDS packets)",
         "color": "#E3F2FD", "edge": "#1565C0", "y": 18.5},
        {"label": "Packet Filtering\n(ADCS / EPS / OBC)",
         "color": "#E3F2FD", "edge": "#1565C0", "y": 16.5},
        {"label": "Feature Engineering\nencode + indicators + rolling + log1p + impute",
         "color": "#FFF3E0", "edge": "#E65100", "y": 14.5},
        {"label": "Train / Validation / Test\n60 / 15 / 25 chronological split",
         "color": "#FFF3E0", "edge": "#E65100", "y": 12.1},
        {"label": "XGBoost + Isolation Forest\nper packet type",
         "color": "#E8F5E9", "edge": "#2E7D32", "y": 9.1},
        {"label": "Thresholded File-Level Scoring\n% anomalous rows per subsystem",
         "color": "#F3E5F5", "edge": "#6A1B9A", "y": 6.1},
        {"label": "Tiered Alert Output\nHIGH / WARNING / ADVISORY / NOMINAL",
         "color": "#FFF9C4", "edge": "#F57F17", "y": 3.3},
    ]

    # Draw stages
    box_w, box_h = 7.5, 1.4
    for stage in stages:
        x0 = 5 - box_w / 2
        y0 = stage["y"] - box_h / 2
        box = FancyBboxPatch(
            (x0, y0), box_w, box_h,
            boxstyle="round,pad=0.15",
            facecolor=stage["color"],
            edgecolor=stage["edge"],
            linewidth=2,
        )
        ax.add_patch(box)
        ax.text(5, stage["y"], stage["label"],
                ha="center", va="center", fontsize=11, fontweight="bold",
                color="#212121")

    # Arrows between stages
    for i in range(len(stages) - 1):
        y_from = stages[i]["y"] - box_h / 2 - 0.05
        y_to = stages[i + 1]["y"] + box_h / 2 + 0.05
        ax.annotate(
            "", xy=(5, y_to), xytext=(5, y_from),
            arrowprops=dict(arrowstyle="-|>", color="#616161", lw=2),
        )

    ax.set_title("Machine Learning Pipeline: Raw Telemetry → Poster Alert", fontsize=18, pad=15, fontweight="bold")
    save_fig(fig, "10_pipeline_architecture")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 11: Anomaly Probability Timeline (XGBoost confidence over time)
# ═══════════════════════════════════════════════════════════════════════════════

def plot_anomaly_probability_timeline(df_all):
    """
    Show XGBoost anomaly probability for every row in the turntable anomaly
    file, plotted over time. Highlights where the model is most/least confident.
    """
    print("[11/12] Anomaly Probability Timeline...")

    import joblib

    models_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
    xgb_path = os.path.join(models_dir, "xgb_adcs_packet.joblib")
    if not os.path.exists(xgb_path):
        print("    Skipping — ADCS model not found")
        return

    bundle = joblib.load(xgb_path)

    # Score the turntable anomaly file AND the baseline file
    packets = ["ADCS_PACKET"]

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=False)

    files_info = [
        {
            "label": "Baseline (Normal) Session",
            "session": "baseline",
            "color_fill": "#BBDEFB",
            "color_line": "#1565C0",
        },
        {
            "label": "Turntable (Anomaly) Session",
            "session": "turntable_anomaly",
            "color_fill": "#FFCDD2",
            "color_line": "#C62828",
        },
    ]

    for ax, info in zip(axes, files_info):
        df_pkt = get_packet_df(df_all, "ADCS_PACKET")
        df_session = df_pkt[df_pkt["session"] == info["session"]].copy()

        X, _, _, _, _ = prepare_for_training(
            df_session,
            packet_type="ADCS_PACKET",
            baseline_values=bundle["baseline_values"],
            imputer=bundle["imputer"],
            label_encoders=bundle.get("label_encoders"),
            feature_cols_order=bundle["feature_cols"],
            is_training=False,
        )

        xgb_threshold = bundle.get("threshold", 0.5)
        probs = bundle["model"].predict_proba(X)[:, 1]
        x_axis = np.arange(len(probs))

        ax.fill_between(x_axis, probs, alpha=0.3, color=info["color_fill"])
        ax.plot(x_axis, probs, color=info["color_line"], linewidth=0.8, alpha=0.8)
        ax.axhline(y=xgb_threshold, color="#616161", linestyle="--", linewidth=1, alpha=0.7,
                   label=f"Threshold ({xgb_threshold:.2f})")

        pct_anomaly = (probs >= xgb_threshold).mean() * 100
        ax.set_ylabel("P(Anomaly)", fontsize=13)
        ax.set_title(f"{info['label']}  —  {pct_anomaly:.1f}% of rows flagged anomalous",
                     fontsize=14)
        ax.set_ylim(-0.05, 1.05)
        ax.legend(loc="upper right", fontsize=11)

    axes[-1].set_xlabel("Sample Index (5 Hz)", fontsize=13)
    fig.suptitle("XGBoost Anomaly Confidence Over Time (ADCS Packet)",
                 fontsize=19, y=1.02)
    fig.tight_layout()
    save_fig(fig, "11_anomaly_probability_timeline")


def plot_file_level_alert_summary():
    """Poster figure 4: compact baseline vs anomaly alert summary."""
    print("[12/12] File-Level Alert Summary...")

    df = pd.DataFrame(FILE_LEVEL_ALERT_SUMMARY)
    fig, ax = plt.subplots(figsize=(10, 5.8))

    x = np.arange(len(df))
    width = 0.32
    bars1 = ax.bar(x - width / 2, df["adcs"], width, label="ADCS XGBoost", color="#0D47A1", edgecolor="white")
    bars2 = ax.bar(x + width / 2, df["eps"], width, label="EPS XGBoost", color="#EF6C00", edgecolor="white")

    alert_colors = {"HIGH": "#C62828", "WARNING": "#F9A825", "ADVISORY": "#8E24AA", "NOMINAL": "#2E7D32"}
    for i, row in df.iterrows():
        top = max(row["adcs"], row["eps"])
        ax.text(x[i], top + 5, row["alert"], ha="center", va="bottom",
                fontsize=12, fontweight="bold", color=alert_colors.get(row["alert"], "#37474F"))

    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                    f"{bar.get_height():.1f}%", ha="center", va="bottom",
                    fontsize=11, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["file"], fontsize=13)
    ax.set_ylim(0, 115)
    _style_axis_for_poster(ax, "File-Level Alert Summary", ylabel="Rows Flagged Anomalous (%)")
    ax.legend(loc="upper left", framealpha=0.95)
    fig.tight_layout()
    save_fig(fig, "12_file_level_alert_summary")


# ═══════════════════════════════════════════════════════════════════════════════
#  VISUAL 12: Anomaly Breakdown — Which Features Triggered Detection
# ═══════════════════════════════════════════════════════════════════════════════

def plot_anomaly_feature_breakdown(df_all):
    """
    For the turntable anomaly session, show the top features that deviate
    most from baseline, giving insight into WHAT the model detected.
    """
    print("[12/12] Anomaly Feature Breakdown...")

    df_adcs = get_packet_df(df_all, "ADCS_PACKET")

    # Compute mean values per session for key numeric features
    feature_cols = [c for c in df_adcs.columns
                    if c not in ("label", "session", "PACKET_TIMESECONDS", "PACKET")
                    and pd.api.types.is_numeric_dtype(df_adcs[c])]

    baseline = df_adcs[df_adcs["session"] == "baseline"]
    turntable = df_adcs[df_adcs["session"] == "turntable_anomaly"]
    actuator = df_adcs[df_adcs["session"] == "actuator_anomaly"]

    # Compute standardised deviation from baseline mean
    baseline_mean = baseline[feature_cols].mean()
    baseline_std = baseline[feature_cols].std().replace(0, 1)  # avoid /0

    turntable_deviation = ((turntable[feature_cols].mean() - baseline_mean) / baseline_std).abs()
    actuator_deviation = ((actuator[feature_cols].mean() - baseline_mean) / baseline_std).abs()

    # Top 12 features by deviation for each anomaly type
    top_n = 10

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Turntable
    top_turntable = turntable_deviation.nlargest(top_n)
    labels_t = [c.replace("ADCS_", "").replace("_", " ").title() for c in top_turntable.index]
    colors_t = plt.cm.Oranges(np.linspace(0.4, 0.85, top_n))[::-1]
    ax1.barh(range(top_n), top_turntable.values[::-1], color=colors_t, edgecolor="white", height=0.7)
    ax1.set_yticks(range(top_n))
    ax1.set_yticklabels(labels_t[::-1], fontsize=11)
    ax1.set_xlabel("Std. Deviations from Baseline", fontsize=13)
    ax1.set_title("Turntable Anomaly\n(Physical Disturbance)", fontsize=15, color="#E65100")

    for i, val in enumerate(top_turntable.values[::-1]):
        ax1.text(val + 0.1, i, f"{val:.1f}σ", va="center", fontsize=10, fontweight="bold")

    # Actuator / OBC corruption
    top_actuator = actuator_deviation.nlargest(top_n)
    labels_a = [c.replace("ADCS_", "").replace("_", " ").title() for c in top_actuator.index]
    colors_a = plt.cm.Reds(np.linspace(0.4, 0.85, top_n))[::-1]
    ax2.barh(range(top_n), top_actuator.values[::-1], color=colors_a, edgecolor="white", height=0.7)
    ax2.set_yticks(range(top_n))
    ax2.set_yticklabels(labels_a[::-1], fontsize=11)
    ax2.set_xlabel("Std. Deviations from Baseline", fontsize=13)
    ax2.set_title("OBC Corruption Anomaly\n(Memory Register Corruption)", fontsize=15, color="#C62828")

    for i, val in enumerate(top_actuator.values[::-1]):
        ax2.text(val + 0.1, i, f"{val:.1f}σ", va="center", fontsize=10, fontweight="bold")

    fig.suptitle("Anomaly Breakdown: Which Features Deviate Most from Normal?",
                 fontsize=19, y=1.03)
    fig.tight_layout()
    save_fig(fig, "12_anomaly_feature_breakdown")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Generating Poster Visuals")
    print("=" * 60)

    set_poster_style()

    print("\nLoading data...")
    df_all = load_all_telemetry(verbose=True)

    plot_data_sparsity(df_all)
    plot_class_distribution(df_all)
    plot_time_series(df_all)
    plot_feature_distributions(df_all)
    plot_corruption_transform(df_all)
    plot_combined_roc(df_all)
    plot_tsne_pca(df_all)
    plot_model_comparison()
    plot_feature_importance_poster()
    plot_pipeline_architecture()
    plot_anomaly_probability_timeline(df_all)
    plot_file_level_alert_summary()
    plot_anomaly_feature_breakdown(df_all)

    print(f"\n{'=' * 60}")
    print(f"  All poster visuals saved to: {POSTER_DIR}")
    print(f"{'=' * 60}\n")

    # Print recommended poster layout
    print("RECOMMENDED POSTER LAYOUT:")
    print("─" * 50)
    print("")
    print("  LEFT SIDE (Model Design & Architecture):")
    print("    • 10_pipeline_architecture")
    print("    • 08_model_comparison")
    print("    • 09_feature_importance_poster")
    print("")
    print("  TOP CENTER (Intro / Data):")
    print("    • 02_class_distribution")
    print("    • 01_data_sparsity_heatmap")
    print("")
    print("  MIDDLE CENTER (Analysis / Features):")
    print("    • 03_time_series_adcs")
    print("    • 04_feature_distributions_violin")
    print("    • 05_corruption_log1p_transform")
    print("")
    print("  RIGHT SIDE (Anomaly Detection Insights):")
    print("    • 11_anomaly_probability_timeline")
    print("    • 12_file_level_alert_summary")
    print("    • 12_anomaly_feature_breakdown")
    print("")
    print("  BOTTOM CENTER (Results):")
    print("    • 07_tsne_pca_scatter")
    print("    • 06_combined_roc_curves")


if __name__ == "__main__":
    main()
