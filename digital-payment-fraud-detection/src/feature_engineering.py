"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/feature_engineering.py
Description: Domain-informed feature engineering for financial transaction
anomaly detection. Computes balance dynamics, discrepancies, ratios, velocity,
and type-specific behavioral deviations. Fully compatible with both batch
training data and single live transaction inference.
"""

import os
import logging
from typing import Dict, List, Optional, Any, Union
import numpy as np
import pandas as pd
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Detailed documentation of why each feature is used
FEATURE_DOCUMENTATION: Dict[str, str] = {
    "amount": (
        "Primary financial value. Extreme values or unusual micro-transactions "
        "often indicate potential illicit behavior or automated testing."
    ),
    "step_hour": (
        "Temporal diurnal cycle (step % 24). Financial behavior follows human circadian "
        "rhythms; transactions executed during off-peak hours (e.g., 2 AM - 5 AM) possess "
        "higher anomalous priors."
    ),
    "orig_balance_change": (
        "Calculated as (oldbalanceOrg - newbalanceOrig). Measures the exact debit impact "
        "on sender funds."
    ),
    "dest_balance_change": (
        "Calculated as (newbalanceDest - oldbalanceDest). Measures the net inflow received "
        "by the beneficiary account."
    ),
    "orig_balance_discrepancy": (
        "Calculated as abs((oldbalanceOrg - newbalanceOrig) - amount). In consistent banking "
        "operations, debit equals transfer amount. Significant discrepancy exposes "
        "synthetic balances, unauthorized overdraft, or balance manipulation."
    ),
    "dest_balance_discrepancy": (
        "Calculated as abs((newbalanceDest - oldbalanceDest) - amount). For merchant or mule "
        "accounts, unexpected balance jumps or leaks reveal non-reconciled intermediary flows."
    ),
    "amount_to_oldbalance_orig_ratio": (
        "Calculated as amount / (oldbalanceOrg + 1.0). Ratios approaching or exceeding 1.0 "
        "are characteristic of total account draining (account takeover) where the attacker "
        "empties the entire balance in one execution."
    ),
    "dest_inflow_ratio": (
        "Calculated as amount / (newbalanceDest + 1.0). Measures sudden balance multiplication "
        "on newly opened or dormant recipient accounts."
    ),
    "orig_tx_frequency": (
        "Transaction velocity indicator. High frequency in a short temporal window "
        "indicates automated bot siphoning or card testing."
    ),
    "amount_deviation_from_type_median": (
        "Standardized behavioral deviation from median transaction amount within the specific "
        "payment category: abs(amount - median) / (IQR + 1.0). Highlights transactions that "
        "are extreme outliers for their respective payment rail."
    ),
    "type": (
        "Categorical transaction rail (PAYMENT, TRANSFER, CASH_OUT, CASH_IN, DEBIT). Certain rails "
        "(e.g., TRANSFER and CASH_OUT) exhibit structurally higher vulnerability."
    ),
}


class FeatureEngineer:
    """
    Domain-informed feature engineering pipeline for digital payment transactions.
    Tracks baseline statistics per transaction category to ensure consistent
    and deterministic transformations during live single-transaction scoring.
    """
    __module__ = "src.feature_engineering"

    def __init__(self):
        # Baseline reference statistics computed during fit()
        self.type_amount_medians: Dict[str, float] = {}
        self.type_amount_iqrs: Dict[str, float] = {}
        self.account_frequencies: Dict[str, int] = {}
        self.global_amount_median: float = 1000.0
        self.global_amount_iqr: float = 5000.0
        self.is_fitted: bool = False

    def fit(self, df: pd.DataFrame) -> "FeatureEngineer":
        """
        Compute category-level baselines (median, IQR) and frequency baselines
        from historical/training transactions.
        """
        logger.info("Fitting FeatureEngineer on %d transactions...", len(df))
        data = df.copy()

        # Compute global amount median and IQR
        if "amount" in data.columns and len(data) > 0:
            amounts = pd.to_numeric(data["amount"], errors="coerce").fillna(0.0)
            self.global_amount_median = float(amounts.median())
            q75, q25 = np.percentile(amounts, [75, 25])
            self.global_amount_iqr = float(max(1.0, q75 - q25))

        # Compute category-level amount statistics
        if "type" in data.columns and "amount" in data.columns:
            for tx_type, group in data.groupby("type"):
                grp_amounts = pd.to_numeric(group["amount"], errors="coerce").fillna(0.0)
                med = float(grp_amounts.median())
                q75, q25 = np.percentile(grp_amounts, [75, 25])
                iqr = float(max(1.0, q75 - q25))
                self.type_amount_medians[str(tx_type)] = med
                self.type_amount_iqrs[str(tx_type)] = iqr

        # Compute originator account frequency baseline if nameOrig is present
        if "nameOrig" in data.columns:
            freq_counts = data["nameOrig"].value_counts().to_dict()
            self.account_frequencies = {str(k): int(v) for k, v in freq_counts.items()}

        self.is_fitted = True
        logger.info(
            "FeatureEngineer fitted successfully. Computed baselines for %d transaction types.",
            len(self.type_amount_medians),
        )
        return self

    def transform(
        self,
        df: pd.DataFrame,
        custom_frequency: Optional[Union[int, List[int]]] = None,
    ) -> pd.DataFrame:
        """
        Transform raw transaction fields into engineered features.
        Supports both full historical batch DataFrames and single-record DataFrames.

        Parameters:
            df (pd.DataFrame): Raw transaction DataFrame.
            custom_frequency (int or list, optional): Frequency override for single live simulation.

        Returns:
            pd.DataFrame: Engineered feature DataFrame ready for scaling & encoding.
        """
        if not self.is_fitted:
            # If not yet fitted, compute on-the-fly fit
            logger.warning("FeatureEngineer not fitted prior to transform. Running auto-fit...")
            self.fit(df)

        data = df.copy()
        n_rows = len(data)

        # 1. Base numeric columns with safe casting
        step = pd.to_numeric(data.get("step", 1), errors="coerce").fillna(1.0).to_numpy()
        amount = pd.to_numeric(data.get("amount", 0.0), errors="coerce").fillna(0.0).to_numpy()
        old_orig = pd.to_numeric(data.get("oldbalanceOrg", 0.0), errors="coerce").fillna(0.0).to_numpy()
        new_orig = pd.to_numeric(data.get("newbalanceOrig", 0.0), errors="coerce").fillna(0.0).to_numpy()
        old_dest = pd.to_numeric(data.get("oldbalanceDest", 0.0), errors="coerce").fillna(0.0).to_numpy()
        new_dest = pd.to_numeric(data.get("newbalanceDest", 0.0), errors="coerce").fillna(0.0).to_numpy()
        tx_types = data.get("type", pd.Series(["TRANSFER"] * n_rows)).astype(str).to_numpy()

        # Feature 1: step_hour (Diurnal hour 0 to 23)
        step_hour = np.mod(step.astype(int), 24)

        # Feature 2: orig_balance_change (Sender balance difference)
        orig_balance_change = old_orig - new_orig

        # Feature 3: dest_balance_change (Receiver balance difference)
        dest_balance_change = new_dest - old_dest

        # Feature 4: orig_balance_discrepancy (Deviation from expected debit)
        orig_balance_discrepancy = np.abs(orig_balance_change - amount)

        # Feature 5: dest_balance_discrepancy (Deviation from expected credit)
        dest_balance_discrepancy = np.abs(dest_balance_change - amount)

        # Feature 6: amount_to_oldbalance_orig_ratio (Drainage ratio)
        amount_to_oldbalance_orig_ratio = amount / (old_orig + 1.0)
        amount_to_oldbalance_orig_ratio = np.clip(amount_to_oldbalance_orig_ratio, 0.0, 100.0)

        # Feature 7: dest_inflow_ratio (Sudden multiplication ratio)
        dest_inflow_ratio = amount / (new_dest + 1.0)
        dest_inflow_ratio = np.clip(dest_inflow_ratio, 0.0, 100.0)

        # Feature 8: orig_tx_frequency (Transaction velocity)
        if custom_frequency is not None:
            if isinstance(custom_frequency, (int, float)):
                orig_tx_frequency = np.full(n_rows, float(custom_frequency))
            else:
                orig_tx_frequency = np.array(custom_frequency, dtype=float)
        elif "nameOrig" in data.columns and bool(self.account_frequencies):
            names = data["nameOrig"].astype(str)
            orig_tx_frequency = names.map(self.account_frequencies).fillna(1.0).to_numpy(dtype=float)
        elif "orig_tx_frequency" in data.columns:
            orig_tx_frequency = pd.to_numeric(data["orig_tx_frequency"], errors="coerce").fillna(1.0).to_numpy()
        else:
            orig_tx_frequency = np.ones(n_rows, dtype=float)

        # Feature 9: amount_deviation_from_type_median (Behavioral outlier score per category)
        amount_deviation = np.zeros(n_rows, dtype=float)
        for i in range(n_rows):
            t = tx_types[i]
            med = self.type_amount_medians.get(t, self.global_amount_median)
            iqr = self.type_amount_iqrs.get(t, self.global_amount_iqr)
            dev = np.abs(amount[i] - med) / (iqr + 1.0)
            amount_deviation[i] = min(dev, 500.0)  # Safe ceiling to prevent overflow

        # Assemble engineered feature DataFrame
        features_dict = {
            "amount": amount,
            "step_hour": step_hour,
            "orig_balance_change": orig_balance_change,
            "dest_balance_change": dest_balance_change,
            "orig_balance_discrepancy": orig_balance_discrepancy,
            "dest_balance_discrepancy": dest_balance_discrepancy,
            "amount_to_oldbalance_orig_ratio": amount_to_oldbalance_orig_ratio,
            "dest_inflow_ratio": dest_inflow_ratio,
            "orig_tx_frequency": orig_tx_frequency,
            "amount_deviation_from_type_median": amount_deviation,
            "type": tx_types,
        }

        engineered_df = pd.DataFrame(features_dict, index=data.index)

        # Ensure absolutely no NaN or Inf in output
        engineered_df = engineered_df.fillna(0.0)
        return engineered_df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fit baselines and transform transactions in a single operation."""
        return self.fit(df).transform(df)

    def save(self, filepath: str) -> None:
        """Serialize fitted FeatureEngineer state using joblib."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info("Saved FeatureEngineer to %s", filepath)

    @classmethod
    def load(cls, filepath: str) -> "FeatureEngineer":
        """Load serialized FeatureEngineer."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"FeatureEngineer file not found: {filepath}")
        obj = joblib.load(filepath)
        logger.info("Loaded FeatureEngineer from %s", filepath)
        return obj

    @staticmethod
    def get_feature_explanations() -> Dict[str, str]:
        """Return human-readable rationale for every engineered feature."""
        return FEATURE_DOCUMENTATION.copy()


def run_phase_2_pipeline(
    raw_csv: str = "data/raw/synthetic_paysim.csv",
    output_dir: str = "data/processed",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Executes and validates Phase 2:
    1. Loads raw cleaned transactions
    2. Fits and executes FeatureEngineer
    3. Fits TransactionPreprocessor on the engineered feature matrix
    4. Validates absence of NaNs / Infs and verifies single-transaction inference
    5. Saves feature artifacts and engineered dataset sample
    """
    logger.info("=== STARTING PHASE 2: FEATURE ENGINEERING ===")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load raw data
    if not os.path.exists(raw_csv):
        from src.preprocessing import load_dataset
        df, _ = load_dataset()
    else:
        df = pd.read_csv(raw_csv)
    logger.info("Loaded raw dataset: %s rows, %s columns", len(df), len(df.columns))

    # 2. Extract ground truth to verify leakage prevention
    from src.preprocessing import clean_data, split_features_and_ground_truth, TransactionPreprocessor
    df_clean = clean_data(df)
    features_raw, y_truth, dropped = split_features_and_ground_truth(df_clean)

    # 3. Fit Feature Engineer
    fe = FeatureEngineer()
    engineered_df = fe.fit_transform(features_raw)
    logger.info("Engineered features generated. Shape: %s", engineered_df.shape)

    # 4. Fit Preprocessor on engineered features
    preprocessor = TransactionPreprocessor(scaler_type="robust")
    scaled_df = preprocessor.fit_transform(engineered_df)
    logger.info("Preprocessed & scaled matrix shape: %s", scaled_df.shape)

    # 5. Test single transaction transformation (simulating live stream transaction)
    sample_tx = pd.DataFrame([
        {
            "step": 42,
            "type": "TRANSFER",
            "amount": 85000.0,
            "oldbalanceOrg": 85000.0,
            "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0,
            "newbalanceDest": 85000.0,
        }
    ])
    single_engineered = fe.transform(sample_tx, custom_frequency=5)
    single_scaled = preprocessor.transform(single_engineered)

    assert not single_scaled.isna().any().any(), "Single-transaction scaled output contains NaN!"
    assert np.isfinite(single_scaled.to_numpy()).all(), "Single-transaction scaled output contains Inf!"
    assert single_scaled.shape[1] == scaled_df.shape[1], "Dimension mismatch between batch and single record!"

    # 6. Save artifacts
    fe_path = os.path.join(models_dir, "feature_engineer.joblib")
    fe.save(fe_path)

    prep_path = os.path.join(models_dir, "preprocessor.joblib")
    preprocessor.save(prep_path)

    # Save sample engineered dataset to data/processed
    engineered_sample_path = os.path.join(output_dir, "engineered_features_sample.csv")
    engineered_df.head(100).to_csv(engineered_sample_path, index=False)
    logger.info("Saved sample engineered features to: %s", engineered_sample_path)

    # Save full processed dataset with ground truth attached for modeling in Phase 3-5
    full_processed_path = os.path.join(output_dir, "dataset_engineered_scaled.parquet")
    scaled_df_with_target = scaled_df.copy()
    if y_truth is not None:
        scaled_df_with_target["_ground_truth_isFraud"] = y_truth.values
    scaled_df_with_target.to_parquet(full_processed_path, index=False)
    logger.info("Saved full engineered and scaled dataset to: %s", full_processed_path)

    summary = {
        "status": "SUCCESS",
        "raw_samples": len(df),
        "engineered_feature_count": engineered_df.shape[1],
        "final_scaled_feature_count": scaled_df.shape[1],
        "final_feature_names": preprocessor.feature_names,
        "single_tx_test_shape": list(single_scaled.shape),
        "artifacts_saved": [fe_path, prep_path, engineered_sample_path, full_processed_path],
    }

    logger.info("=== PHASE 2 COMPLETED SUCCESSFULLY ===")
    return summary


if __name__ == "__main__":
    summary_result = run_phase_2_pipeline()
    print("\n--- PHASE 2 EXECUTION SUMMARY ---")
    for k, v in summary_result.items():
        print(f"  {k}: {v}")
