"""
train_xgboost.py
================
Trains an XGBoost binary classifier for CubeSAT anomaly detection.

One model is trained per packet type (ADCS, EPS, OBC). Models and their
preprocessing artefacts (imputer, baseline values, label encoders, feature
list) are saved to ml_pipeline/models/ for use during live inference.

Methodology
-----------
- 60/15/25 per-session chronological split (train / val / test)
- Validation set used for early stopping (prevents overfitting)
- Optimal decision threshold chosen on validation set (not test)
- Test set used ONLY for final evaluation (never seen during training)
- All preprocessing artefacts fitted on train only

Usage
-----
    python train_xgboost.py                        # train all packet types
    python train_xgboost.py --packet ADCS_PACKET   # train one packet type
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

from xgboost import XGBClassifier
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
from ml_pipeline.feature_engineering import prepare_for_training, time_based_split

warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
#  Plot helpers
# ═══════════════════════════════════════════════════════════════════════════════

def plot_confusion_matrix(cm, packet_type, split_name="test"):
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Normal", "Anomaly"],
                yticklabels=["Normal", "Anomaly"], ax=ax)
    ax.set_ylabel("True Label"); ax.set_xlabel("Predicted Label")
    ax.set_title(f"XGBoost Confusion — {packet_type} ({split_name})")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, f"xgb_confusion_{packet_type.lower()}_{split_name}.png"), dpi=120)
    plt.close()


def plot_feature_importance(model, feature_cols, packet_type, top_n=20):
    imp = model.feature_importances_
    idx = np.argsort(imp)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, max(4, top_n * 0.35)))
    ax.barh([feature_cols[i] for i in idx][::-1], imp[idx][::-1], color="steelblue")
    ax.set_xlabel("Importance (gain)")
    ax.set_title(f"XGBoost Feature Importance — {packet_type}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, f"xgb_importance_{packet_type.lower()}.png"), dpi=120)
    plt.close()


def plot_roc_curve(y_true, y_prob, packet_type, split_name="test"):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, color="darkorange", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "navy", lw=1, ls="--")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"XGBoost ROC — {packet_type} ({split_name})")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUTS_DIR, f"xgb_roc_{packet_type.lower()}_{split_name}.png"), dpi=120)
    plt.close()


# ═══════════════════════════════════════════════════════════════════════════════
#  Threshold & evaluation
# ═══════════════════════════════════════════════════════════════════════════════

def find_best_threshold(y_true, y_prob):
    """Find the decision threshold that maximises F2 on the given set.
    F2 weights recall 2x more than precision — we prefer catching anomalies
    even at the cost of some false positives."""
    thresholds = np.linspace(0.05, 0.9, 171)
    best_score, best_t = 0.0, 0.5
    for t in thresholds:
        f = fbeta_score(y_true, (y_prob >= t).astype(int), beta=2, zero_division=0)
        if f > best_score:
            best_score, best_t = f, t
    return best_t, best_score


def evaluate_split(y_true, y_prob, threshold, split_name, packet_type):
    """Evaluate and print metrics for a given split."""
    y_pred = (y_prob >= threshold).astype(int)
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.5
    f1  = f1_score(y_true, y_pred, zero_division=0)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec  = recall_score(y_true, y_pred, zero_division=0)
    acc  = accuracy_score(y_true, y_pred)
    cm   = confusion_matrix(y_true, y_pred, labels=[0, 1])

    print(f"\n  -- {split_name.upper()} ({len(y_true)} rows, threshold={threshold:.3f}) --")
    print(f"  AUC={auc:.4f}  F1={f1:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  Acc={acc:.4f}")
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"  TN={tn}  FP={fp}  FN={fn}  TP={tp}")

    return {"auc": round(auc, 4), "f1": round(f1, 4), "precision": round(prec, 4),
            "recall": round(rec, 4), "accuracy": round(acc, 4),
            "threshold": round(threshold, 4), "n_rows": len(y_true)}


# ═══════════════════════════════════════════════════════════════════════════════
#  Main training pipeline
# ═══════════════════════════════════════════════════════════════════════════════

def train_packet_model(df_all, packet_type):
    print(f"\n{'='*60}")
    print(f"  Training XGBoost — {packet_type}")
    print(f"{'='*60}")

    # 1. Filter to packet (include synthetic stall data for ADCS)
    df_pkt = get_packet_df(df_all, packet_type, include_synthetic=True)
    print(f"  Shape: {df_pkt.shape}  Labels: {df_pkt['label'].value_counts().to_dict()}")

    # 2. Three-way chronological split
    df_train, df_val, df_test = time_based_split(df_pkt)

    # 3. Preprocess: fit on train, transform val & test
    X_train, y_train, feature_cols, artefacts, imputer = prepare_for_training(
        df_train, packet_type=packet_type, is_training=True
    )
    inf_kw = dict(
        packet_type=packet_type,
        baseline_values=artefacts["baseline_values"],
        imputer=imputer,
        label_encoders=artefacts.get("label_encoders"),
        feature_cols_order=feature_cols,
        is_training=False,
    )
    X_val,  y_val,  _, _, _ = prepare_for_training(df_val,  **inf_kw)
    X_test, y_test, _, _, _ = prepare_for_training(df_test, **inf_kw)

    print(f"  Train: {X_train.shape}  Val: {X_val.shape}  Test: {X_test.shape}")

    # 4. Class weight — boost for ADCS to prioritize catching stalls
    n_neg, n_pos = (y_train == 0).sum(), (y_train == 1).sum()
    spw = n_neg / n_pos if n_pos > 0 else 1.0
    if packet_type == "ADCS_PACKET":
        spw *= 1.5  # extra penalty for missing anomalies

    # 5. Train with EARLY STOPPING on validation (not test!)
    model = XGBClassifier(
        n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        scale_pos_weight=spw, use_label_encoder=False,
        eval_metric="logloss", early_stopping_rounds=30,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    print(f"  Best iteration: {model.best_iteration} / 500")

    # 6. Find optimal threshold on VALIDATION set
    val_probs = model.predict_proba(X_val)[:, 1]
    best_thresh, _ = find_best_threshold(y_val, val_probs)
    print(f"  Optimal threshold (from val): {best_thresh:.3f}")

    # 7. Evaluate both splits
    val_metrics  = evaluate_split(y_val,  val_probs, best_thresh, "validation", packet_type)
    test_probs   = model.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_split(y_test, test_probs, best_thresh, "test", packet_type)

    # 8. Plots (on test set)
    y_test_pred = (test_probs >= best_thresh).astype(int)
    cm_test = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    plot_confusion_matrix(cm_test, packet_type, "test")
    plot_feature_importance(model, feature_cols, packet_type)
    if len(np.unique(y_test)) > 1:
        plot_roc_curve(y_test, test_probs, packet_type, "test")

    # 9. Save everything
    model_path = os.path.join(MODELS_DIR, f"xgb_{packet_type.lower()}.joblib")
    meta_path  = os.path.join(MODELS_DIR, f"xgb_{packet_type.lower()}_meta.json")

    joblib.dump({
        "model": model,
        "imputer": imputer,
        "baseline_values": artefacts["baseline_values"],
        "label_encoders": artefacts.get("label_encoders", {}),
        "feature_cols": feature_cols,
        "packet_type": packet_type,
        "threshold": best_thresh,
    }, model_path)

    meta = {
        "packet_type": packet_type,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
        "threshold": round(best_thresh, 4),
        "best_iteration": int(model.best_iteration),
        "scale_pos_weight": round(spw, 4),
        "train_rows": int(len(X_train)),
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
    parser = argparse.ArgumentParser(description="Train XGBoost anomaly detection")
    parser.add_argument("--packet", type=str, default=None)
    args = parser.parse_args()

    print("\nLoading all telemetry data...")
    df_all = load_all_telemetry(verbose=True)

    packets = [args.packet] if args.packet else list(PACKET_FEATURE_MAP.keys())

    all_metrics = {}
    for pkt in packets:
        all_metrics[pkt] = train_packet_model(df_all, pkt)

    print("\n\n" + "=" * 70)
    print("  SUMMARY — XGBoost Training Complete")
    print("=" * 70)
    print(f"  {'PACKET':<20} {'Thresh':>7} {'Val F1':>7} {'Test AUC':>9} {'Test F1':>8} {'Test Prec':>10} {'Test Rec':>9}")
    print("-" * 70)
    for pkt, m in all_metrics.items():
        vm, tm = m.get("val_metrics", {}), m.get("test_metrics", {})
        print(f"  {pkt:<20} {m.get('threshold',0.5):>7.3f} "
              f"{vm.get('f1',0):>7.4f} {tm.get('auc',0):>9.4f} "
              f"{tm.get('f1',0):>8.4f} {tm.get('precision',0):>10.4f} {tm.get('recall',0):>9.4f}")
    print("=" * 70)

    summary_path = os.path.join(OUTPUTS_DIR, "xgb_training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    print(f"\n  Full summary saved -> {summary_path}")


if __name__ == "__main__":
    main()
