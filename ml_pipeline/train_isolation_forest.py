"""
train_isolation_forest.py
=========================
Trains an Isolation Forest anomaly detector for each packet type.

Unlike XGBoost, Isolation Forest is an UNSUPERVISED model — it is trained
ONLY on normal (baseline) data and learns what "normal" looks like. At
inference time, any sample that deviates significantly from the normal
distribution receives a high anomaly score, regardless of whether that
anomaly type was seen during training.

Methodology
-----------
- 60/15/25 per-session chronological split (train / val / test)
- IF is trained ONLY on normal rows from the train split
- Anomaly-score threshold is tuned on the VALIDATION set (not test)
- Test set used ONLY for final evaluation (never seen during tuning)
- Label encoders are persisted for inference consistency

Usage
-----
    python train_isolation_forest.py
    python train_isolation_forest.py --packet ADCS_PACKET
"""

import os
import sys
import argparse
import json
import joblib
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    accuracy_score,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ml_pipeline.data_loader import load_all_telemetry, get_packet_df, PACKET_FEATURE_MAP
from ml_pipeline.feature_engineering import (
    prepare_for_training,
    time_based_split,
)

warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot helpers
# ═══════════════════════════════════════════════════════════════════════════════

def plot_score_distribution(scores_normal, scores_anomaly, threshold, packet_type, split_name="test"):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores_normal, bins=60, alpha=0.6, color="steelblue", label="Normal")
    ax.hist(scores_anomaly, bins=60, alpha=0.6, color="crimson", label="Anomaly")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1.5, label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("IF Score (lower = more anomalous)")
    ax.set_ylabel("Count")
    ax.set_title(f"IF Score Distribution — {packet_type} ({split_name})")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, f"if_scores_{packet_type.lower()}_{split_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()


def plot_confusion_matrix(cm, packet_type, split_name="test"):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Oranges",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"], ax=ax)
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title(f"IF Confusion — {packet_type} ({split_name})")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, f"if_confusion_{packet_type.lower()}_{split_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()


def plot_roc_curve(y_true, scores, packet_type, split_name="test"):
    fpr, tpr, _ = roc_curve(y_true, -scores)  # negate: lower = more anomalous
    auc = roc_auc_score(y_true, -scores)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "navy", lw=1, ls="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"IF ROC — {packet_type} ({split_name})")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(OUTPUTS_DIR, f"if_roc_{packet_type.lower()}_{split_name}.png")
    plt.savefig(path, dpi=120)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  Threshold tuning & evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def find_best_threshold(y_true, scores):
    """Find the IF score threshold that maximises F2 on the given split.
    F2 weights recall 2x more than precision — prefer catching anomalies.
    scores: lower = more anomalous (standard score_samples convention)."""
    thresholds = np.linspace(scores.min(), scores.max(), 500)
    best_score, best_t = 0.0, thresholds[0]
    for t in thresholds:
        preds = (scores < t).astype(int)
        if preds.sum() > 0:
            f = fbeta_score(y_true, preds, beta=2, zero_division=0)
            if f > best_score:
                best_score, best_t = f, t
    return best_t, best_score


def evaluate_split(y_true, scores, threshold, split_name, packet_type):
    """Evaluate and print metrics for a given split."""
    y_pred = (scores < threshold).astype(int)
    auc = roc_auc_score(y_true, -scores) if len(np.unique(y_true)) > 1 else 0.5
    f1  = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    acc  = accuracy_score(y_true, y_pred)
    cm   = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n  -- {split_name.upper()} ({len(y_true)} rows, threshold={threshold:.4f}) --")
    print(f"  AUC={auc:.4f}  F1={f1:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  Acc={acc:.4f}")
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    return {"auc": round(auc, 4), "f1": round(f1, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "accuracy": round(acc, 4),
            "threshold": round(float(threshold), 6), "n_rows": len(y_true)}


# ═══════════════════════════════════════════════════════════════════════════════
#  Main training pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def train_packet_model(df_all, packet_type):
    print(f"\n{'='*60}")
    print(f"  Training Isolation Forest — {packet_type}")
    print(f"{'='*60}")

    df_pkt = get_packet_df(df_all, packet_type, include_synthetic=True)

    # ── Three-way chronological split ────────────────────────────────────────
    df_train_raw, df_val_raw, df_test_raw = time_based_split(df_pkt)

    # Train ONLY on normal data from the train split (unsupervised)
    df_train_normal = df_train_raw[df_train_raw["label"] == 0].copy()
    print(f"  Train normal: {len(df_train_normal)}  Val: {len(df_val_raw)}  Test: {len(df_test_raw)}")

    # ── Preprocess: fit on normal train data ─────────────────────────────────
    X_train, _, feature_cols, artefacts, imputer = prepare_for_training(
        df_train_normal, packet_type=packet_type, is_training=True
    )

    inf_kw = dict(
        packet_type=packet_type,
        baseline_values=artefacts["baseline_values"],
        imputer=imputer,
        label_encoders=artefacts.get("label_encoders"),
        feature_cols_order=feature_cols,
        is_training=False,
    )
    X_val,  y_val,  _, _, _ = prepare_for_training(df_val_raw,  **inf_kw)
    X_test, y_test, _, _, _ = prepare_for_training(df_test_raw, **inf_kw)

    print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # ── Train Isolation Forest ───────────────────────────────────────────────
    model = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train)

    # ── Tune threshold on VALIDATION set (not test!) ─────────────────────────
    val_scores = model.score_samples(X_val)
    best_threshold, _ = find_best_threshold(y_val, val_scores)
    print(f"  Optimal threshold (from val): {best_threshold:.4f}")

    # ── Evaluate both splits ─────────────────────────────────────────────────
    val_metrics  = evaluate_split(y_val,  val_scores, best_threshold, "validation", packet_type)
    test_scores  = model.score_samples(X_test)
    test_metrics = evaluate_split(y_test, test_scores, best_threshold, "test", packet_type)

    # ── Plots (on test set) ──────────────────────────────────────────────────
    scores_normal  = test_scores[y_test == 0]
    scores_anomaly = test_scores[y_test == 1]
    plot_score_distribution(scores_normal, scores_anomaly, best_threshold, packet_type)
    cm_test = confusion_matrix(y_test, (test_scores < best_threshold).astype(int), labels=[0, 1])
    plot_confusion_matrix(cm_test, packet_type)
    if len(np.unique(y_test)) > 1:
        plot_roc_curve(y_test, test_scores, packet_type)

    # ── Save model artefacts ─────────────────────────────────────────────────
    model_path = os.path.join(MODELS_DIR, f"if_{packet_type.lower()}.joblib")
    meta_path  = os.path.join(MODELS_DIR, f"if_{packet_type.lower()}_meta.json")

    joblib.dump({
        "model": model,
        "imputer": imputer,
        "baseline_values": artefacts["baseline_values"],
        "label_encoders": artefacts.get("label_encoders", {}),
        "feature_cols": feature_cols,
        "threshold": best_threshold,
        "packet_type": packet_type,
    }, model_path)

    meta = {
        "packet_type": packet_type,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "threshold": round(float(best_threshold), 6),
        "train_rows_normal": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  Saved model -> {model_path}")
    print(f"  Saved meta  -> {meta_path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Train Isolation Forest anomaly detection")
    parser.add_argument("--packet", type=str, default=None)
    args = parser.parse_args()

    print("\nLoading all telemetry data...")
    df_all = load_all_telemetry(verbose=True)

    packets = [args.packet] if args.packet else list(PACKET_FEATURE_MAP.keys())

    all_metrics = {}
    for pkt in packets:
        all_metrics[pkt] = train_packet_model(df_all, pkt)

    print("\n\n" + "=" * 70)
    print("  SUMMARY — Isolation Forest Training Complete")
    print("=" * 70)
    print(f"  {'PACKET':<20} {'Thresh':>8} {'Val F1':>7} {'Test AUC':>9} {'Test F1':>8} {'Test Prec':>10} {'Test Rec':>9}")
    print("-" * 70)
    for pkt, m in all_metrics.items():
        vm, tm = m.get("val_metrics", {}), m.get("test_metrics", {})
        print(f"  {pkt:<20} {m.get('threshold',0):>8.4f} "
              f"{vm.get('f1',0):>7.4f} {tm.get('auc',0):>9.4f} "
              f"{tm.get('f1',0):>8.4f} {tm.get('precision',0):>10.4f} {tm.get('recall',0):>9.4f}")
    print("=" * 70)

    summary_path = os.path.join(OUTPUTS_DIR, "if_training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  Full summary saved -> {summary_path}")


if __name__ == "__main__":
    main()
