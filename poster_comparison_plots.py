"""
Poster Comparison Plots: Baseline vs Anomalous Telemetry
---------------------------------------------------------
4-panel layout:
  Top row:    Solar Angle distribution  |  Wheel Speed distribution
  Bottom row: Solar Angle over time     |  Wheel Speed over time
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from parse_telemetry import load_telemetry

matplotlib.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "#fafafa",
    "axes.grid": True,
    "grid.alpha": 0.2,
    "grid.linewidth": 0.5,
    "font.family": "sans-serif",
    "font.size": 11,
})

DATA = Path("data/telemetry")
SCENARIOS = {
    "1 Hz Baseline": DATA / "baseline/1hz_reaction_wheel_tlm.xlsx",
    "5 Hz Baseline": DATA / "baseline/5hz_Baseline-Data-Collection_tlm.xlsx",
    "OBC Anomaly":   DATA / "anomalous/Actuator-Data-Collection-OBC-Anomalies_tlm.xlsx",
}

COLORS = {
    "1 Hz Baseline": "#1976D2",
    "5 Hz Baseline": "#388E3C",
    "OBC Anomaly":   "#D32F2F",
}
FILL = {
    "1 Hz Baseline": "#64B5F6",
    "5 Hz Baseline": "#81C784",
    "OBC Anomaly":   "#EF9A9A",
}

# ── Load data ─────────────────────────────────────────────────────────
print("Loading telemetry files...")
scenarios = {}
for label, fpath in SCENARIOS.items():
    print(f"  {fpath.name}")
    pkts = load_telemetry(fpath)
    for name, df in pkts.items():
        if "PACKET_TIMESECONDS" in df.columns:
            t = pd.to_numeric(df["PACKET_TIMESECONDS"], errors="coerce")
            df["elapsed_s"] = t - t.iloc[0]
    scenarios[label] = pkts


def get_series(pkt_type, col_name):
    """Return {label: (elapsed_s, values)} for each scenario."""
    out = {}
    for label, pkts in scenarios.items():
        df = pkts.get(pkt_type)
        if df is not None and col_name in df.columns:
            vals = pd.to_numeric(df[col_name], errors="coerce")
            out[label] = (df["elapsed_s"].values, vals.values)
    return out


def kde_curve(vals, n_pts=500, bw=0.25, pad_frac=0.08):
    clean = vals[np.isfinite(vals)]
    if len(clean) < 5 or np.std(clean) == 0:
        return None, None
    kde = gaussian_kde(clean, bw_method=bw)
    lo, hi = clean.min(), clean.max()
    pad = (hi - lo) * pad_frac or 1
    xs = np.linspace(lo - pad, hi + pad, n_pts)
    return xs, kde(xs)


# ── Build 2x2 figure ─────────────────────────────────────────────────
SIGNALS = [
    ("ADCS_PACKET", "ADCS_SOLAR_ANGLE",  "Solar Angle", "deg"),
    ("ADCS_PACKET", "ADCS_WHEEL_SPEED",  "Wheel Speed", "RPM"),
]

# Clip distribution x-axis to normal operating range so shapes are visible
# (the time series below will show the full range with anomaly spikes)
DIST_XLIM = {
    "ADCS_SOLAR_ANGLE": (-10, 400),
    "ADCS_WHEEL_SPEED": (-500, 10000),
}

fig, axes = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle("ESAT Telemetry: 1 Hz Baseline vs 5 Hz Baseline vs OBC Anomaly",
             fontsize=16, fontweight="bold", y=1.01)

ordered = ["1 Hz Baseline", "5 Hz Baseline", "OBC Anomaly"]

for col_idx, (pkt, col, display, unit) in enumerate(SIGNALS):
    series = get_series(pkt, col)

    # ── Top row: distributions ────────────────────────────────────
    ax_dist = axes[0, col_idx]
    for label in ordered:
        if label not in series:
            continue
        _, vals = series[label]
        clean = vals[np.isfinite(vals)]
        ax_dist.hist(clean, bins=70, alpha=0.3, color=FILL[label],
                     density=True, edgecolor="none")
        xs, ys = kde_curve(clean)
        if xs is not None:
            ax_dist.plot(xs, ys, color=COLORS[label], linewidth=2.2, label=label)
            ax_dist.fill_between(xs, ys, alpha=0.07, color=COLORS[label])

    ax_dist.set_xlabel(f"{display} ({unit})", fontsize=11)
    ax_dist.set_ylabel("Density", fontsize=10)
    ax_dist.set_title(f"{display} Distribution", fontsize=13, fontweight="bold")
    ax_dist.legend(fontsize=9, framealpha=0.9)
    if col in DIST_XLIM:
        ax_dist.set_xlim(DIST_XLIM[col])

    # ── Bottom row: time series overlay ───────────────────────────
    ax_ts = axes[1, col_idx]
    for label in ordered:
        if label not in series:
            continue
        t, vals = series[label]
        ax_ts.plot(t, vals, color=COLORS[label], linewidth=0.8,
                   alpha=0.85, label=label)

    ax_ts.set_xlabel("Elapsed Time (s)", fontsize=11)
    ax_ts.set_ylabel(f"{display} ({unit})", fontsize=10)
    ax_ts.set_title(f"{display} Over Time", fontsize=13, fontweight="bold")
    ax_ts.legend(fontsize=9, framealpha=0.9)

fig.tight_layout()
fig.savefig("poster_final.png", dpi=200, bbox_inches="tight")
print("  Saved poster_final.png")

plt.show()
print("Done!")
