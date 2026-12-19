"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/evaluation.py
Description: Rigorous academic evaluation comparing:
  1. Isolation Forest (Primary)
  2. Local Outlier Factor (LOF)
  3. One-Class SVM
Computes Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC, and PR-AUC.
Ground-truth label 'isFraud' is strictly reserved for this post-hoc evaluation.
"""

import os
import logging
from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)
import joblib
from src.train_models import AnomalyModelWrapper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def evaluate_models(
    dataset_path: str = "data/processed/dataset_engineered_scaled.parquet",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Evaluates all trained anomaly detection models against ground-truth labels.
    Generates genuine statistical metrics, curves, and confusion matrices.
    """
    logger.info("=== STARTING PHASE 5: MODEL EVALUATION ===")

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Processed dataset not found: {dataset_path}")

    df = pd.read_parquet(dataset_path)
    if "_ground_truth_isFraud" not in df.columns:
        raise ValueError("Ground-truth column '_ground_truth_isFraud' missing from dataset.")

    y_true = df["_ground_truth_isFraud"].to_numpy().astype(int)
    feature_cols = [c for c in df.columns if not c.startswith("_ground_truth")]
    X = df[feature_cols].copy()

    logger.info("Evaluating on %d records with %d ground-truth anomalies (%.2f%%)",
                len(y_true), int(y_true.sum()), (y_true.sum() / len(y_true)) * 100)

    model_files = {
        "Isolation Forest": os.path.join(models_dir, "isolation_forest.joblib"),
        "Local Outlier Factor": os.path.join(models_dir, "local_outlier_factor.joblib"),
        "One-Class SVM": os.path.join(models_dir, "one_class_svm.joblib"),
    }

    results: Dict[str, Any] = {}

    for name, filepath in model_files.items():
        if not os.path.exists(filepath):
            logger.warning("Model file for %s not found at %s. Skipping.", name, filepath)
            continue

        wrapper = AnomalyModelWrapper.load(filepath)
        scores = wrapper.predict_anomaly_score(X)
        # Decision boundary: score >= 0.50 corresponds to anomalous classification
        preds = (scores >= 0.50).astype(int)

        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_true, scores))
        pr_auc = float(average_precision_score(y_true, scores))
        cm = confusion_matrix(y_true, preds).tolist()  # [[TN, FP], [FN, TP]]

        # Compute ROC and PR curve coordinate points (sampled for lightweight UI rendering)
        fpr, tpr, _ = roc_curve(y_true, scores)
        pr_p, pr_r, _ = precision_recall_curve(y_true, scores)

        # Downsample curves to 100 points for efficient Plotly visualization in Streamlit
        step_roc = max(1, len(fpr) // 100)
        step_pr = max(1, len(pr_p) // 100)

        results[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "confusion_matrix": {
                "tn": cm[0][0],
                "fp": cm[0][1],
                "fn": cm[1][0],
                "tp": cm[1][1],
            },
            "roc_curve": {
                "fpr": fpr[::step_roc].tolist(),
                "tpr": tpr[::step_roc].tolist(),
            },
            "pr_curve": {
                "precision": pr_p[::step_pr].tolist(),
                "recall": pr_r[::step_pr].tolist(),
            },
        }

        logger.info(
            "[%s] Precision: %.4f | Recall: %.4f | F1: %.4f | ROC-AUC: %.4f | PR-AUC: %.4f",
            name, prec, rec, f1, roc_auc, pr_auc
        )

    # Persist evaluation metrics for Streamlit app
    out_path = os.path.join(models_dir, "evaluation_results.joblib")
    joblib.dump(results, out_path)
    logger.info("Saved complete evaluation results to %s", out_path)

    logger.info("=== PHASE 5 COMPLETED SUCCESSFULLY ===")
    return results


if __name__ == "__main__":
    evaluation_summary = evaluate_models()
    print("\n--- PHASE 5 EVALUATION SUMMARY ---")
    for model_name, metrics in evaluation_summary.items():
        print(f"\nModel: {model_name}")
        print(f"  ROC-AUC : {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC  : {metrics['pr_auc']:.4f}")
        print(f"  F1-Score: {metrics['f1_score']:.4f}")
        print(f"  Recall  : {metrics['recall']:.4f}")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Confusion Matrix: TN={metrics['confusion_matrix']['tn']}, FP={metrics['confusion_matrix']['fp']}, FN={metrics['confusion_matrix']['fn']}, TP={metrics['confusion_matrix']['tp']}")
