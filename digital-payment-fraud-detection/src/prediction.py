"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/prediction.py
Description: End-to-end production prediction pipeline.
Connects: Raw Transaction Input -> Feature Engineering -> Preprocessor -> Anomaly Model -> Calibrated Score & Risk Stratification.
Supports single live transactions, streaming simulation, and CSV batch processing.
"""

import os
import uuid
import time
import logging
from typing import Dict, Any, Optional, List, Union
import numpy as np
import pandas as pd
import joblib

from src.preprocessing import TransactionPreprocessor
from src.feature_engineering import FeatureEngineer
from src.train_models import AnomalyModelWrapper

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


class TransactionPredictionPipeline:
    """
    Production-ready end-to-end inference engine.
    Ensures identical transformation pipeline across batch training, single form checks,
    and high-throughput simulated streaming.
    """

    def __init__(self, models_dir: str = "models"):
        self.models_dir = models_dir
        self.feature_engineer: Optional[FeatureEngineer] = None
        self.preprocessor: Optional[TransactionPreprocessor] = None
        self.models: Dict[str, AnomalyModelWrapper] = {}
        self.primary_model_name: str = "Isolation Forest"
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        """Load feature engineer, preprocessor, and all available model wrappers."""
        fe_path = os.path.join(self.models_dir, "feature_engineer.joblib")
        prep_path = os.path.join(self.models_dir, "preprocessor.joblib")

        if not os.path.exists(fe_path) or not os.path.exists(prep_path):
            raise FileNotFoundError(
                f"Required pipeline artifacts not found in {self.models_dir}. "
                "Ensure Phases 1 to 4 have been run."
            )

        self.feature_engineer = FeatureEngineer.load(fe_path)
        self.preprocessor = TransactionPreprocessor.load(prep_path)

        # Load models
        model_names = {
            "Isolation Forest": "isolation_forest.joblib",
            "Local Outlier Factor": "local_outlier_factor.joblib",
            "One-Class SVM": "one_class_svm.joblib",
        }

        for display_name, filename in model_names.items():
            path = os.path.join(self.models_dir, filename)
            if os.path.exists(path):
                self.models[display_name] = AnomalyModelWrapper.load(path)
            else:
                logger.warning("Model file %s not found. Model %s unavailable.", path, display_name)

        if self.primary_model_name not in self.models and len(self.models) > 0:
            self.primary_model_name = list(self.models.keys())[0]

        logger.info(
            "TransactionPredictionPipeline loaded with %d models. Primary: %s",
            len(self.models),
            self.primary_model_name,
        )

    def get_available_models(self) -> List[str]:
        """Return list of loaded model names."""
        return list(self.models.keys())

    def validate_and_format_transaction(self, tx: Dict[str, Any]) -> pd.DataFrame:
        """
        Validate incoming raw transaction dictionary and cast to canonical schema.
        Handles missing inputs gracefully with sensible defaults.
        """
        raw = dict(tx)

        # Validate / assign transaction ID and timestamp
        tx_id = str(raw.get("transaction_id", f"TX-{uuid.uuid4().hex[:8].upper()}"))
        raw["transaction_id"] = tx_id

        # Defaults for financial fields
        step = int(raw.get("step", 1))
        tx_type = str(raw.get("type", "PAYMENT")).strip().upper()
        if tx_type not in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
            tx_type = "PAYMENT"

        amount = max(0.0, float(raw.get("amount", 100.0)))
        old_orig = max(0.0, float(raw.get("oldbalanceOrg", amount)))
        new_orig = max(0.0, float(raw.get("newbalanceOrig", max(0.0, old_orig - amount))))
        old_dest = max(0.0, float(raw.get("oldbalanceDest", 0.0)))
        new_dest = max(0.0, float(raw.get("newbalanceDest", old_dest + (amount if tx_type in ["TRANSFER", "CASH_OUT"] else 0.0))))

        df = pd.DataFrame(
            [
                {
                    "step": step,
                    "type": tx_type,
                    "amount": amount,
                    "oldbalanceOrg": old_orig,
                    "newbalanceOrig": new_orig,
                    "oldbalanceDest": old_dest,
                    "newbalanceDest": new_dest,
                    "transaction_id": tx_id,
                    "nameOrig": raw.get("nameOrig", "C_SIMULATED"),
                    "nameDest": raw.get("nameDest", "M_SIMULATED" if tx_type == "PAYMENT" else "C_SIMULATED"),
                }
            ]
        )
        return df

    def predict_single_transaction(
        self,
        tx: Dict[str, Any],
        model_name: Optional[str] = None,
        custom_frequency: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Execute full inference pipeline on a single incoming transaction.

        Returns:
            Dict containing:
              - transaction_id
              - timestamp
              - amount, type
              - anomaly_score [0, 1]
              - risk_level ('LOW', 'MEDIUM', 'HIGH')
              - action_status ('NORMAL', 'SUSPICIOUS', 'HIGH RISK (REQUIRES VERIFICATION)')
              - recommendation
              - engineered_features (dict for explainability)
        """
        selected_model = model_name if (model_name and model_name in self.models) else self.primary_model_name
        wrapper = self.models.get(selected_model)
        if wrapper is None:
            raise ValueError(f"Model '{selected_model}' is not available.")

        # 1. Format & validate
        raw_df = self.validate_and_format_transaction(tx)

        # 2. Domain Feature Engineering
        freq_val = custom_frequency if custom_frequency is not None else tx.get("orig_tx_frequency", 1)
        engineered_df = self.feature_engineer.transform(raw_df, custom_frequency=freq_val)

        # 3. Preprocessor (Scaling & One-Hot Encoding)
        scaled_df = self.preprocessor.transform(engineered_df)

        # 4. Model Scoring
        pred_dict = wrapper.predict_record(scaled_df)

        # 5. Assemble rich operational record
        result = {
            "transaction_id": str(raw_df["transaction_id"].iloc[0]),
            "timestamp": tx.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S")),
            "step": int(raw_df["step"].iloc[0]),
            "type": str(raw_df["type"].iloc[0]),
            "amount": float(raw_df["amount"].iloc[0]),
            "oldbalanceOrg": float(raw_df["oldbalanceOrg"].iloc[0]),
            "newbalanceOrig": float(raw_df["newbalanceOrig"].iloc[0]),
            "oldbalanceDest": float(raw_df["oldbalanceDest"].iloc[0]),
            "newbalanceDest": float(raw_df["newbalanceDest"].iloc[0]),
            "model_name": selected_model,
            "anomaly_score": pred_dict["anomaly_score"],
            "raw_decision_score": pred_dict["raw_decision_score"],
            "risk_level": pred_dict["risk_level"],
            "action_status": pred_dict["action_status"],
            "is_anomaly": pred_dict["is_anomaly"],
            "recommendation": pred_dict["recommendation"],
            "engineered_features": {
                col: round(float(engineered_df[col].iloc[0]), 4)
                for col in engineered_df.columns
                if col != "type"
            },
        }
        return result

    def predict_batch(
        self,
        df: pd.DataFrame,
        model_name: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Score a batch DataFrame (e.g. from CSV upload).
        Never modifies original columns; appends score and risk classification columns.
        """
        selected_model = model_name if (model_name and model_name in self.models) else self.primary_model_name
        wrapper = self.models.get(selected_model)
        if wrapper is None:
            raise ValueError(f"Model '{selected_model}' is not available.")

        df_in = df.copy()

        # Generate unique transaction_id if absent
        if "transaction_id" not in df_in.columns:
            df_in["transaction_id"] = [f"TX-{uuid.uuid4().hex[:8].upper()}" for _ in range(len(df_in))]

        # Feature Engineering
        engineered_df = self.feature_engineer.transform(df_in)

        # Scaling & Encoding
        scaled_df = self.preprocessor.transform(engineered_df)

        # Batch scoring
        scored_df = wrapper.predict_dataframe(scaled_df)

        # Merge prediction columns onto input DataFrame
        output_df = df_in.copy()
        output_df["anomaly_score"] = scored_df["anomaly_score"].values
        output_df["risk_level"] = scored_df["risk_level"].values
        output_df["action_status"] = scored_df["action_status"].values
        output_df["is_anomaly"] = scored_df["is_anomaly"].values
        output_df["model_evaluated"] = selected_model

        return output_df

    @staticmethod
    def get_demo_sample(sample_type: str = "normal") -> Dict[str, Any]:
        """
        Provides calibrated demonstration transaction payloads for live presentation.
        """
        if sample_type.lower() == "suspicious":
            # Realistic illicit account takeover & cash drain:
            # Transfer entire account balance (₹85,000) at 3 AM to newly created destination
            return {
                "step": 27,  # 3 AM (27 % 24 = 3)
                "type": "TRANSFER",
                "amount": 85000.0,
                "oldbalanceOrg": 85000.0,
                "newbalanceOrig": 0.0,  # Entire balance drained
                "oldbalanceDest": 0.0,  # Unreconciled destination mule
                "newbalanceDest": 85000.0,
                "orig_tx_frequency": 6,  # Burst velocity
            }
        else:
            # Nominal everyday retail merchant payment:
            # ₹850 grocery / merchant payment at 2 PM with healthy residual balance
            return {
                "step": 38,  # 2 PM (38 % 24 = 14)
                "type": "PAYMENT",
                "amount": 850.0,
                "oldbalanceOrg": 24500.0,
                "newbalanceOrig": 23650.0,  # Legitimate debit
                "oldbalanceDest": 0.0,
                "newbalanceDest": 0.0,  # Standard retail merchant account in PaySim
                "orig_tx_frequency": 1,
            }


if __name__ == "__main__":
    pipeline = TransactionPredictionPipeline()
    print("Available models:", pipeline.get_available_models())

    print("\n--- Testing Single Normal Transaction ---")
    normal_sample = pipeline.get_demo_sample("normal")
    res_normal = pipeline.predict_single_transaction(normal_sample)
    print(f"Normal TX -> Score: {res_normal['anomaly_score']} | Risk: {res_normal['risk_level']} | Status: {res_normal['action_status']}")

    print("\n--- Testing Single Suspicious Transaction ---")
    suspicious_sample = pipeline.get_demo_sample("suspicious")
    res_susp = pipeline.predict_single_transaction(suspicious_sample)
    print(f"Suspicious TX -> Score: {res_susp['anomaly_score']} | Risk: {res_susp['risk_level']} | Status: {res_susp['action_status']}")
