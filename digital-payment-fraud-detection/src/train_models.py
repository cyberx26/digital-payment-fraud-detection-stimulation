"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/train_models.py
Description: Model training and common prediction interface for:
  1. Isolation Forest (Primary model - Phase 3)
  2. Local Outlier Factor (LOF - Phase 4)
  3. One-Class SVM (Phase 4)
Provides strictly calibrated [0, 1] Anomaly Scores, standardized Risk Levels,
and Action Statuses ('NORMAL', 'SUSPICIOUS', 'HIGH RISK (REQUIRES VERIFICATION)').
"""

import os
import time
import warnings
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class AnomalyModelWrapper:
    """
    Unified production interface encapsulating anomaly detection models.
    Guarantees consistent scoring, calibrated [0, 1] anomaly scores,
    standardized Risk Levels, and Action Statuses across all models.
    """
    __module__ = "src.train_models"

    def __init__(
        self,
        estimator: Any,
        model_name: str,
        feature_names: List[str],
        z_nominal_ref: float = 1.0,
        z_outlier_ref: float = 1.0,
    ):
        self.estimator = estimator
        self.model_name = model_name
        self.feature_names = feature_names
        # Empirical reference thresholds for boundary-aligned calibration
        self.z_nominal_ref = max(1e-5, float(z_nominal_ref))
        self.z_outlier_ref = max(1e-5, float(z_outlier_ref))

    def _ensure_df(self, X: Union[pd.DataFrame, np.ndarray, Dict[str, Any]]) -> pd.DataFrame:
        """Convert input safely to DataFrame with matching feature names."""
        if isinstance(X, pd.DataFrame):
            # Select or align features
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                X_copy = X.copy()
                for c in missing:
                    X_copy[c] = 0.0
                return X_copy[self.feature_names]
            return X[self.feature_names]
        elif isinstance(X, dict):
            row = {col: X.get(col, 0.0) for col in self.feature_names}
            return pd.DataFrame([row])
        else:
            X_arr = np.asarray(X)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(1, -1)
            return pd.DataFrame(X_arr, columns=self.feature_names)

    def raw_decision_function(self, X: Union[pd.DataFrame, np.ndarray, Dict[str, Any]]) -> np.ndarray:
        """
        Extract raw decision function.
        In scikit-learn anomaly detectors:
          - Positive values denote nominal inliers
          - Negative values denote anomalous outliers
        """
        df_in = self._ensure_df(X)

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            if hasattr(self.estimator, "decision_function"):
                return self.estimator.decision_function(df_in)
            elif hasattr(self.estimator, "score_samples"):
                return self.estimator.score_samples(df_in)
            else:
                raise NotImplementedError(f"Estimator {self.model_name} does not implement scoring.")

    def calibrate_scores(self, raw_scores: np.ndarray) -> np.ndarray:
        """
        Transform raw decision function values into calibrated Anomaly Scores [0.0, 1.0].
        Continuous piecewise mapping aligned with native model decision boundary (z = 0):
          - z > 0 (Inlier): S = 0.50 * (1.0 - min(1.0, z / z_nominal_ref))  --> S in [0.00, 0.50) [LOW / NORMAL]
          - z = 0 (Boundary): S = 0.50
          - z < 0 (Outlier): S = 0.50 + 0.50 * min(1.0, |z| / z_outlier_ref) --> S in [0.50, 1.00] [SUSPICIOUS / HIGH RISK]
        """
        raw = np.asarray(raw_scores, dtype=float)
        scores = np.zeros_like(raw)

        # Inlier region (z >= 0)
        inlier_mask = raw >= 0
        if np.any(inlier_mask):
            scores[inlier_mask] = 0.50 * (1.0 - np.clip(raw[inlier_mask] / self.z_nominal_ref, 0.0, 1.0))

        # Outlier region (z < 0)
        outlier_mask = ~inlier_mask
        if np.any(outlier_mask):
            abs_z = np.abs(raw[outlier_mask])
            scores[outlier_mask] = 0.50 + 0.50 * np.clip(abs_z / self.z_outlier_ref, 0.0, 1.0)

        return np.round(np.clip(scores, 0.0, 1.0), 4)

    def predict_anomaly_score(self, X: Union[pd.DataFrame, np.ndarray, Dict[str, Any]]) -> np.ndarray:
        """Return array of calibrated Anomaly Scores strictly in range [0.0, 1.0]."""
        raw = self.raw_decision_function(X)
        return self.calibrate_scores(raw)

    @staticmethod
    def map_score_to_risk_level(scores: Union[float, np.ndarray]) -> Union[str, np.ndarray]:
        """
        Map calibrated score to Risk Level:
          - Score < 0.50 -> 'LOW'
          - 0.50 <= Score < 0.75 -> 'MEDIUM'
          - Score >= 0.75 -> 'HIGH'
        """
        if np.isscalar(scores):
            s = float(scores)
            if s < 0.50:
                return "LOW"
            elif s < 0.75:
                return "MEDIUM"
            return "HIGH"

        scores_arr = np.asarray(scores)
        conditions = [scores_arr < 0.50, (scores_arr >= 0.50) & (scores_arr < 0.75), scores_arr >= 0.75]
        choices = ["LOW", "MEDIUM", "HIGH"]
        return np.select(conditions, choices, default="HIGH")

    @staticmethod
    def map_risk_to_action_status(risk_levels: Union[str, np.ndarray]) -> Union[str, np.ndarray]:
        """
        Map Risk Level to Action Status:
          - 'LOW' -> 'NORMAL'
          - 'MEDIUM' -> 'SUSPICIOUS'
          - 'HIGH' -> 'HIGH RISK (REQUIRES VERIFICATION)'
        """
        status_map = {
            "LOW": "NORMAL",
            "MEDIUM": "SUSPICIOUS",
            "HIGH": "HIGH RISK (REQUIRES VERIFICATION)",
        }
        if isinstance(risk_levels, str):
            return status_map.get(risk_levels, "HIGH RISK (REQUIRES VERIFICATION)")

        return np.array([status_map.get(str(r), "HIGH RISK (REQUIRES VERIFICATION)") for r in risk_levels])

    @staticmethod
    def get_action_recommendation(risk_level: str) -> str:
        """Contextual operational guidance for analyst or automated queue."""
        if risk_level == "LOW":
            return "Transaction behavior is consistent with historical baselines. Recommended Action: Auto-Approve."
        elif risk_level == "MEDIUM":
            return "Multivariate statistical deviation detected. Recommended Action: Flag for Analyst Review Queue."
        else:
            return (
                "Severe structural anomaly detected. Recommended Action: "
                "Hold funds & trigger Step-Up Multi-Factor Identity Verification."
            )

    def predict_record(self, X_single: Union[pd.DataFrame, np.ndarray, Dict[str, Any]]) -> Dict[str, Any]:
        """
        Predict for a single transaction record.
        Returns a rich analytical dictionary formatted for UI display and alerting.
        """
        df_in = self._ensure_df(X_single)
        raw_val = float(self.raw_decision_function(df_in)[0])
        score = float(self.predict_anomaly_score(df_in)[0])
        risk = str(self.map_score_to_risk_level(score))
        status = str(self.map_risk_to_action_status(risk))
        recommendation = self.get_action_recommendation(risk)

        return {
            "model_name": self.model_name,
            "raw_decision_score": round(raw_val, 4),
            "anomaly_score": round(score, 4),
            "risk_level": risk,
            "action_status": status,
            "is_anomaly": bool(score >= 0.50),
            "recommendation": recommendation,
        }

    def predict_dataframe(self, X_df: pd.DataFrame) -> pd.DataFrame:
        """
        Batch prediction: returns a DataFrame enriched with score, risk level,
        and action status columns.
        """
        df_in = self._ensure_df(X_df)
        raw_vals = self.raw_decision_function(df_in)
        scores = self.calibrate_scores(raw_vals)
        risks = self.map_score_to_risk_level(scores)
        statuses = self.map_risk_to_action_status(risks)

        result_df = X_df.copy()
        result_df["raw_decision_score"] = np.round(raw_vals, 4)
        result_df["anomaly_score"] = scores
        result_df["risk_level"] = risks
        result_df["action_status"] = statuses
        result_df["is_anomaly"] = scores >= 0.50
        return result_df

    def save(self, filepath: str) -> None:
        """Serialize wrapper to disk with Joblib."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info("Saved %s wrapper to %s", self.model_name, filepath)

    @classmethod
    def load(cls, filepath: str) -> "AnomalyModelWrapper":
        """Load serialized AnomalyModelWrapper."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        wrapper = joblib.load(filepath)
        logger.info("Loaded model wrapper: %s from %s", wrapper.model_name, filepath)
        return wrapper


def compute_calibration_references(raw_scores: np.ndarray) -> Tuple[float, float]:
    """Compute robust nominal and outlier reference parameters."""
    raw = np.asarray(raw_scores, dtype=float)
    pos = raw[raw > 0]
    neg = raw[raw <= 0]
    z_nom = float(np.percentile(pos, 90)) if len(pos) > 0 else 1.0
    z_out = float(np.percentile(np.abs(neg), 90)) if len(neg) > 0 else 1.0
    z_nom = max(1e-4, z_nom)
    z_out = max(1e-4, z_out)
    return z_nom, z_out


def train_isolation_forest(
    X_train: pd.DataFrame,
    contamination: float = 0.015,
    random_state: int = 42,
) -> AnomalyModelWrapper:
    """
    Train Isolation Forest (Primary Model - Phase 3).
    Constructs an ensemble of isolation trees to isolate anomalous observations.
    """
    logger.info("Training Isolation Forest on %d records (contamination=%.3f)...", len(X_train), contamination)
    t0 = time.time()

    model = IsolationForest(
        n_estimators=150,
        max_samples=0.8,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train)

    # Compute raw decision function on training distribution for score calibration
    raw_scores = model.decision_function(X_train)
    z_nom, z_out = compute_calibration_references(raw_scores)

    elapsed = time.time() - t0
    logger.info("Isolation Forest trained in %.2f seconds. z_nom=%.4f, z_out=%.4f", elapsed, z_nom, z_out)

    wrapper = AnomalyModelWrapper(
        estimator=model,
        model_name="Isolation Forest",
        feature_names=list(X_train.columns),
        z_nominal_ref=z_nom,
        z_outlier_ref=z_out,
    )
    return wrapper


def train_local_outlier_factor(
    X_train: pd.DataFrame,
    contamination: float = 0.015,
    max_train_samples: int = 6000,
    random_state: int = 42,
) -> AnomalyModelWrapper:
    """
    Train Local Outlier Factor (LOF - Phase 4).
    Uses novelty=True to enable inference on unseen streaming transactions.
    Trained on representative nominal subsample for rapid neighbor query indexing.
    """
    logger.info(
        "Training Local Outlier Factor (LOF) with novelty=True on %d samples (contamination=%.3f)...",
        min(len(X_train), max_train_samples),
        contamination,
    )
    t0 = time.time()

    if len(X_train) > max_train_samples:
        train_subset = X_train.sample(n=max_train_samples, random_state=random_state)
    else:
        train_subset = X_train

    model = LocalOutlierFactor(
        n_neighbors=30,
        contamination=contamination,
        novelty=True,
        metric="minkowski",
        p=2,
        n_jobs=-1,
    )
    model.fit(train_subset)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        raw_scores = model.decision_function(train_subset)

    z_nom, z_out = compute_calibration_references(raw_scores)

    elapsed = time.time() - t0
    logger.info("Local Outlier Factor trained in %.2f seconds. z_nom=%.4f, z_out=%.4f", elapsed, z_nom, z_out)

    wrapper = AnomalyModelWrapper(
        estimator=model,
        model_name="Local Outlier Factor",
        feature_names=list(X_train.columns),
        z_nominal_ref=z_nom,
        z_outlier_ref=z_out,
    )
    return wrapper


def train_one_class_svm(
    X_train: pd.DataFrame,
    nu: float = 0.015,
    max_train_samples: int = 6000,
    random_state: int = 42,
) -> AnomalyModelWrapper:
    """
    Train One-Class SVM (Phase 4).
    Computes an optimal non-linear hyper-boundary enclosing nominal transaction space.
    Uses RBF kernel with gamma='auto' tuned for standardized multivariate distributions.
    """
    logger.info(
        "Training One-Class SVM (RBF kernel, gamma='auto', nu=%.3f) on %d samples...",
        nu,
        min(len(X_train), max_train_samples),
    )
    t0 = time.time()

    if len(X_train) > max_train_samples:
        train_subset = X_train.sample(n=max_train_samples, random_state=random_state)
    else:
        train_subset = X_train

    model = OneClassSVM(
        kernel="rbf",
        nu=nu,
        gamma="auto",
    )
    model.fit(train_subset)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        raw_scores = model.decision_function(train_subset)

    z_nom, z_out = compute_calibration_references(raw_scores)

    elapsed = time.time() - t0
    logger.info("One-Class SVM trained in %.2f seconds. z_nom=%.4f, z_out=%.4f", elapsed, z_nom, z_out)

    wrapper = AnomalyModelWrapper(
        estimator=model,
        model_name="One-Class SVM",
        feature_names=list(X_train.columns),
        z_nominal_ref=z_nom,
        z_outlier_ref=z_out,
    )
    return wrapper


def train_and_save_all_models(
    dataset_path: str = "data/processed/dataset_engineered_scaled.parquet",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Trains all three anomaly detection models (Phases 3 & 4), serializes them,
    and runs self-verification against simulated sample transactions.
    """
    logger.info("=== STARTING MODEL TRAINING PIPELINE (PHASES 3 & 4) ===")
    os.makedirs(models_dir, exist_ok=True)

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Processed dataset not found at: {dataset_path}. Run Phase 2 first.")

    df_full = pd.read_parquet(dataset_path)
    # Strictly isolate features from ground truth label
    feature_cols = [c for c in df_full.columns if not c.startswith("_ground_truth")]
    X_train = df_full[feature_cols].copy()

    logger.info("Training features matrix: %d rows x %d features", X_train.shape[0], X_train.shape[1])

    # 1. Phase 3: Isolation Forest (Primary)
    iso_forest = train_isolation_forest(X_train, contamination=0.015, random_state=42)
    iso_path = os.path.join(models_dir, "isolation_forest.joblib")
    iso_forest.save(iso_path)

    # 2. Phase 4: Local Outlier Factor (Novelty detection)
    lof_model = train_local_outlier_factor(X_train, contamination=0.015, random_state=42)
    lof_path = os.path.join(models_dir, "local_outlier_factor.joblib")
    lof_model.save(lof_path)

    # 3. Phase 4: One-Class SVM
    ocsvm_model = train_one_class_svm(X_train, nu=0.015, random_state=42)
    ocsvm_path = os.path.join(models_dir, "one_class_svm.joblib")
    ocsvm_model.save(ocsvm_path)

    # 4. Multi-Model Verification Test on Sample Inlier & Outlier
    logger.info("--- Performing Verification Across All 3 Models ---")
    test_sample_inlier = X_train.iloc[0:1]
    test_sample_outlier = X_train.copy()
    # Artificially alter the outlier row features to simulate extreme account draining & burst
    test_sample_outlier.iloc[0, test_sample_outlier.columns.get_loc("amount")] = 15.0
    test_sample_outlier.iloc[0, test_sample_outlier.columns.get_loc("amount_to_oldbalance_orig_ratio")] = 10.0
    test_sample_outlier.iloc[0, test_sample_outlier.columns.get_loc("orig_balance_discrepancy")] = 12.0
    outlier_row = test_sample_outlier.iloc[0:1]

    verification_results = {}
    for name, wrapper in [
        ("Isolation Forest", iso_forest),
        ("Local Outlier Factor", lof_model),
        ("One-Class SVM", ocsvm_model),
    ]:
        res_inlier = wrapper.predict_record(test_sample_inlier)
        res_outlier = wrapper.predict_record(outlier_row)

        assert 0.0 <= res_inlier["anomaly_score"] <= 1.0, f"{name}: Inlier score out of bounds!"
        assert 0.0 <= res_outlier["anomaly_score"] <= 1.0, f"{name}: Outlier score out of bounds!"
        assert res_outlier["anomaly_score"] >= res_inlier["anomaly_score"], f"{name}: Anomaly score inversion!"

        verification_results[name] = {
            "inlier_score": res_inlier["anomaly_score"],
            "inlier_risk": res_inlier["risk_level"],
            "inlier_action": res_inlier["action_status"],
            "outlier_score": res_outlier["anomaly_score"],
            "outlier_risk": res_outlier["risk_level"],
            "outlier_action": res_outlier["action_status"],
        }
        logger.info(
            "[%s] Nominal: score=%.3f (%s) -> %s | Outlier: score=%.3f (%s) -> Action: %s",
            name,
            res_inlier["anomaly_score"],
            res_inlier["risk_level"],
            res_inlier["action_status"],
            res_outlier["anomaly_score"],
            res_outlier["risk_level"],
            res_outlier["action_status"],
        )

    # 5. Save Model Registry
    registry = {
        "models": ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"],
        "primary_model": "Isolation Forest",
        "feature_names": feature_cols,
        "n_features": len(feature_cols),
        "trained_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "verification_results": verification_results,
    }
    registry_path = os.path.join(models_dir, "model_registry.joblib")
    joblib.dump(registry, registry_path)
    logger.info("Saved model registry metadata to %s", registry_path)

    summary = {
        "status": "SUCCESS",
        "models_trained": list(verification_results.keys()),
        "feature_count": len(feature_cols),
        "artifacts_saved": [iso_path, lof_path, ocsvm_path, registry_path],
        "verification_results": verification_results,
    }

    logger.info("=== PHASES 3 & 4 COMPLETED SUCCESSFULLY ===")
    return summary


if __name__ == "__main__":
    summary = train_and_save_all_models()
    print("\n--- MODEL TRAINING EXECUTION SUMMARY (PHASES 3 & 4) ---")
    for k, v in summary.items():
        print(f"  {k}: {v}")
