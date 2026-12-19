"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/preprocessing.py
Description: Data loading, dataset generation (PaySim benchmark schema),
cleaning, validation, categorical encoding, scaling, and leakage prevention.
"""

import os
import glob
import logging
from typing import Tuple, Optional, List, Dict, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, RobustScaler
import joblib

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Expected PaySim schema definition
PAYSIM_RAW_COLUMNS = [
    "step",
    "type",
    "amount",
    "nameOrig",
    "oldbalanceOrg",
    "newbalanceOrig",
    "nameDest",
    "oldbalanceDest",
    "newbalanceDest",
    "isFraud",
    "isFlaggedFraud",
]

KNOWN_TRANSACTION_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]


def generate_synthetic_paysim(
    n_samples: int = 25000,
    fraud_ratio: float = 0.015,
    random_state: int = 42,
    output_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Generate an academic synthetic benchmark dataset following the exact PaySim schema.
    Clearly labelled as simulated financial log data for anomaly detection research.

    Parameters:
        n_samples (int): Total transactions to generate.
        fraud_ratio (float): Ratio of labeled anomalies (default ~1.5%).
        random_state (int): Seed for strict reproducibility.
        output_path (str, optional): Target CSV path to save data.

    Returns:
        pd.DataFrame: Simulated PaySim benchmark dataframe.
    """
    logger.info(
        "Generating synthetic PaySim-schema benchmark dataset: "
        "%d samples, %.2f%% anomaly ratio (seed=%d)...",
        n_samples,
        fraud_ratio * 100,
        random_state,
    )
    rng = np.random.default_rng(random_state)

    n_fraud = int(n_samples * fraud_ratio)
    n_normal = n_samples - n_fraud

    # 1. Normal Transactions
    # Distribution of types based on empirical PaySim mobile money traffic
    normal_types = rng.choice(
        KNOWN_TRANSACTION_TYPES,
        size=n_normal,
        p=[0.21, 0.35, 0.02, 0.34, 0.08],
    )
    # Temporal distribution: step across 1 to 720 hours (30 simulated days)
    normal_steps = rng.integers(1, 721, size=n_normal)

    # Realistic amounts based on transaction types
    normal_amounts = np.zeros(n_normal)
    oldbalance_orig = np.zeros(n_normal)
    newbalance_orig = np.zeros(n_normal)
    oldbalance_dest = np.zeros(n_normal)
    newbalance_dest = np.zeros(n_normal)

    for i in range(n_normal):
        tx_type = normal_types[i]
        if tx_type == "PAYMENT":
            # Retail payments: smaller typical amounts (e.g., 50 to 5,000)
            amt = float(np.round(rng.lognormal(mean=6.5, sigma=1.0), 2))
            amt = max(10.0, min(amt, 25000.0))
            bal_orig = float(np.round(amt + rng.uniform(500, 50000), 2))
            bal_orig_new = max(0.0, float(np.round(bal_orig - amt, 2)))
            bal_dest = 0.0  # Merchants in PaySim often record 0 balance history
            bal_dest_new = 0.0
        elif tx_type == "CASH_OUT":
            # Cash withdrawals: moderate amounts
            amt = float(np.round(rng.lognormal(mean=9.5, sigma=1.1), 2))
            amt = max(100.0, min(amt, 300000.0))
            bal_orig = float(np.round(amt + rng.uniform(0, 150000), 2))
            bal_orig_new = max(0.0, float(np.round(bal_orig - amt, 2)))
            bal_dest = float(np.round(rng.uniform(1000, 200000), 2))
            bal_dest_new = float(np.round(bal_dest + amt, 2))
        elif tx_type == "TRANSFER":
            # Peer-to-peer / inter-account transfer
            amt = float(np.round(rng.lognormal(mean=10.2, sigma=1.2), 2))
            amt = max(200.0, min(amt, 500000.0))
            bal_orig = float(np.round(amt + rng.uniform(0, 200000), 2))
            bal_orig_new = max(0.0, float(np.round(bal_orig - amt, 2)))
            bal_dest = float(np.round(rng.uniform(0, 100000), 2))
            bal_dest_new = float(np.round(bal_dest + amt, 2))
        elif tx_type == "CASH_IN":
            # Depositing cash into account
            amt = float(np.round(rng.lognormal(mean=9.0, sigma=1.0), 2))
            amt = max(100.0, min(amt, 200000.0))
            bal_orig = float(np.round(rng.uniform(500, 250000), 2))
            bal_orig_new = float(np.round(bal_orig + amt, 2))
            bal_dest = float(np.round(rng.uniform(10000, 500000), 2))
            bal_dest_new = max(0.0, float(np.round(bal_dest - amt, 2)))
        else:  # DEBIT
            amt = float(np.round(rng.lognormal(mean=7.0, sigma=0.9), 2))
            amt = max(50.0, min(amt, 40000.0))
            bal_orig = float(np.round(amt + rng.uniform(1000, 80000), 2))
            bal_orig_new = max(0.0, float(np.round(bal_orig - amt, 2)))
            bal_dest = float(np.round(rng.uniform(1000, 50000), 2))
            bal_dest_new = float(np.round(bal_dest + amt, 2))

        normal_amounts[i] = amt
        oldbalance_orig[i] = bal_orig
        newbalance_orig[i] = bal_orig_new
        oldbalance_dest[i] = bal_dest
        newbalance_dest[i] = bal_dest_new

    # 2. Anomalous Transactions (Simulated illicit patterns matching PaySim behavior)
    # Fraud in PaySim primarily occurs in TRANSFER and CASH_OUT (account draining & mule cashing)
    fraud_types = rng.choice(["TRANSFER", "CASH_OUT"], size=n_fraud, p=[0.5, 0.5])
    # Fraud steps: skewed toward off-peak hours (e.g., late nights / early mornings)
    fraud_steps = rng.integers(1, 721, size=n_fraud)

    fraud_amounts = np.zeros(n_fraud)
    f_oldbalance_orig = np.zeros(n_fraud)
    f_newbalance_orig = np.zeros(n_fraud)
    f_oldbalance_dest = np.zeros(n_fraud)
    f_newbalance_dest = np.zeros(n_fraud)

    for i in range(n_fraud):
        # Case A: Complete account takeover and drain (oldbalanceOrg == amount, newbalanceOrig == 0)
        # Case B: Discrepant balance transfer (balance not decreasing properly or destination newly opened)
        # Case C: Abnormally huge transaction velocity/amount spike
        pattern = rng.choice(["drain", "inconsistent_dest", "huge_spike"], p=[0.50, 0.35, 0.15])
        if pattern == "drain":
            amt = float(np.round(rng.uniform(150000, 1500000), 2))
            bal_orig = amt  # Account completely emptied
            bal_orig_new = 0.0
            bal_dest = 0.0  # Fresh mule account
            bal_dest_new = amt if fraud_types[i] == "TRANSFER" else 0.0
        elif pattern == "inconsistent_dest":
            amt = float(np.round(rng.uniform(80000, 800000), 2))
            bal_orig = float(np.round(amt * rng.uniform(1.0, 1.2), 2))
            bal_orig_new = max(0.0, float(np.round(bal_orig - amt, 2)))
            bal_dest = 0.0
            # Discrepancy: recipient balance does NOT reflect credited amount (mule leak / laundering)
            bal_dest_new = float(np.round(rng.uniform(0, 1000), 2))
        else:  # huge_spike
            amt = float(np.round(rng.uniform(1000000, 5000000), 2))
            bal_orig = float(np.round(rng.uniform(50000, 200000), 2))  # overdraft or invalid balance
            bal_orig_new = 0.0
            bal_dest = float(np.round(rng.uniform(0, 50000), 2))
            bal_dest_new = float(np.round(bal_dest + amt, 2))

        fraud_amounts[i] = amt
        f_oldbalance_orig[i] = bal_orig
        f_newbalance_orig[i] = bal_orig_new
        f_oldbalance_dest[i] = bal_dest
        f_newbalance_dest[i] = bal_dest_new

    # Combine Normal and Anomalous records
    steps = np.concatenate([normal_steps, fraud_steps])
    types = np.concatenate([normal_types, fraud_types])
    amounts = np.concatenate([normal_amounts, fraud_amounts])
    old_orig = np.concatenate([oldbalance_orig, f_oldbalance_orig])
    new_orig = np.concatenate([newbalance_orig, f_newbalance_orig])
    old_dest = np.concatenate([oldbalance_dest, f_oldbalance_dest])
    new_dest = np.concatenate([newbalance_dest, f_newbalance_dest])
    is_fraud = np.concatenate([np.zeros(n_normal, dtype=int), np.ones(n_fraud, dtype=int)])
    is_flagged = np.where((amounts > 200000) & (is_fraud == 1), 1, 0)

    # Generate synthetic origin and destination account IDs
    name_orig = [f"C{rng.integers(10000000, 99999999)}" for _ in range(n_samples)]
    name_dest = [
        (f"M{rng.integers(10000000, 99999999)}" if types[i] == "PAYMENT" else f"C{rng.integers(10000000, 99999999)}")
        for i in range(n_samples)
    ]

    df = pd.DataFrame(
        {
            "step": steps,
            "type": types,
            "amount": amounts,
            "nameOrig": name_orig,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "nameDest": name_dest,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": is_fraud,
            "isFlaggedFraud": is_flagged,
        }
    )

    # Shuffle to simulate streaming arrival order
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    if output_path:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        df.to_csv(output_path, index=False)
        logger.info("Saved synthetic PaySim dataset to %s (%d rows)", output_path, len(df))

    return df


def load_dataset(raw_dir: str = "data/raw") -> Tuple[pd.DataFrame, str]:
    """
    Search for existing PaySim CSV in `data/raw`. If absent, automatically generates
    and persists an academic synthetic PaySim benchmark dataset.

    Returns:
        Tuple[pd.DataFrame, str]: Loaded DataFrame and source description.
    """
    os.makedirs(raw_dir, exist_ok=True)
    csv_candidates = glob.glob(os.path.join(raw_dir, "*.csv"))

    # Priority 1: Check for existing raw PaySim files
    for candidate in csv_candidates:
        try:
            sample_df = pd.read_csv(candidate, nrows=5)
            # Check required PaySim columns
            if all(col in sample_df.columns for col in ["amount", "type", "oldbalanceOrg", "newbalanceOrig"]):
                logger.info("Found compatible PaySim dataset at: %s", candidate)
                full_df = pd.read_csv(candidate)
                return full_df, f"Public/User PaySim Dataset ({os.path.basename(candidate)})"
        except Exception as e:
            logger.warning("Could not read candidate %s: %s", candidate, e)

    # Priority 2: Generate reproducible synthetic benchmark dataset
    synthetic_target = os.path.join(raw_dir, "synthetic_paysim.csv")
    df = generate_synthetic_paysim(
        n_samples=25000,
        fraud_ratio=0.015,
        random_state=42,
        output_path=synthetic_target,
    )
    return df, "Synthetic PaySim-Schema Benchmark (Academic Simulation)"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform thorough data cleaning:
    - Drop duplicate transactions
    - Validate nulls and impute/drop safely
    - Enforce numeric datatypes
    - Filter invalid negative balance/amounts
    """
    initial_len = len(df)
    cleaned = df.copy()

    # Drop complete duplicates
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    if len(cleaned) < initial_len:
        logger.info("Dropped %d duplicate rows", initial_len - len(cleaned))

    # Numeric columns
    num_cols = ["step", "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
    for col in num_cols:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            # Impute any null with column median or zero
            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].fillna(0.0)
            # Clip negative amounts/balances which can be recording glitches
            cleaned[col] = cleaned[col].clip(lower=0.0)

    # String / categorical columns
    if "type" in cleaned.columns:
        cleaned["type"] = cleaned["type"].astype(str).str.strip().str.upper()
        # Keep valid types only
        cleaned = cleaned[cleaned["type"].isin(KNOWN_TRANSACTION_TYPES)].reset_index(drop=True)

    # Ground truth validation if present
    if "isFraud" in cleaned.columns:
        cleaned["isFraud"] = pd.to_numeric(cleaned["isFraud"], errors="coerce").fillna(0).astype(int)

    logger.info("Data cleaned successfully: %d rows retained from %d original rows", len(cleaned), initial_len)
    return cleaned


def split_features_and_ground_truth(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[pd.Series], List[str]]:
    """
    Strict Leakage Prevention:
    Extracts features while strictly isolating the ground truth label `isFraud`
    and auxiliary operational column `isFlaggedFraud`.

    Identifiers `nameOrig` and `nameDest` are dropped from the direct modeling feature matrix
    to prevent overfitting to individual account hash strings.

    Returns:
        Tuple[pd.DataFrame, Optional[pd.Series], List[str]]:
            - df_features: DataFrame of candidate modeling features
            - y_ground_truth: Ground truth fraud series (for evaluation only)
            - dropped_cols: List of excluded columns
    """
    dropped_cols = []
    y_ground_truth = None

    if "isFraud" in df.columns:
        y_ground_truth = df["isFraud"].copy()
        dropped_cols.append("isFraud")

    if "isFlaggedFraud" in df.columns:
        dropped_cols.append("isFlaggedFraud")

    # High cardinality identifier columns not suitable for generic anomaly models
    id_cols = [col for col in ["nameOrig", "nameDest"] if col in df.columns]
    dropped_cols.extend(id_cols)

    df_features = df.drop(columns=[col for col in dropped_cols if col in df.columns]).copy()
    logger.info("Features separated from target. Dropped columns to prevent leakage: %s", dropped_cols)
    return df_features, y_ground_truth, dropped_cols


class TransactionPreprocessor:
    """
    Production-grade scikit-learn compatible preprocessor for financial transactions.
    Handles categorical encoding (One-Hot) and scaling (RobustScaler).
    Guarantees consistent columns and absence of NaN / Inf during live scoring.
    """
    __module__ = "src.preprocessing"

    def __init__(self, scaler_type: str = "robust"):
        self.scaler_type = scaler_type
        self.encoder = OneHotEncoder(
            categories=[KNOWN_TRANSACTION_TYPES],
            sparse_output=False,
            handle_unknown="ignore",
        )
        self.scaler = RobustScaler()
        self.numeric_cols: List[str] = []
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(self, df_features: pd.DataFrame) -> "TransactionPreprocessor":
        """
        Fit categorical encoder and numerical scaler on training data.
        """
        features = df_features.copy()

        # Identify numeric columns (excluding 'type')
        self.numeric_cols = [col for col in features.columns if col != "type" and np.issubdtype(features[col].dtype, np.number)]

        # Fit encoder on transaction type
        if "type" in features.columns:
            self.encoder.fit(features[["type"]])
            encoded_type_names = [f"type_{t}" for t in KNOWN_TRANSACTION_TYPES]
        else:
            encoded_type_names = []

        # Fit scaler on numeric features
        if self.numeric_cols:
            self.scaler.fit(features[self.numeric_cols])

        self.feature_names = self.numeric_cols + encoded_type_names
        self.is_fitted = True
        logger.info(
            "TransactionPreprocessor fitted on %d numeric and %d encoded features.",
            len(self.numeric_cols),
            len(encoded_type_names),
        )
        return self

    def transform(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """
        Transform incoming transactions into scaled numeric representation.
        Ensures identical pipeline during training and single-transaction live scoring.
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor must be fitted before transforming transactions.")

        features = df_features.copy()

        # 1. Scale numeric columns
        numeric_data = np.zeros((len(features), len(self.numeric_cols)))
        if self.numeric_cols:
            # Impute any missing or invalid numeric entries
            for i, col in enumerate(self.numeric_cols):
                if col in features.columns:
                    val = pd.to_numeric(features[col], errors="coerce").fillna(0.0).to_numpy()
                    # Replace infinities
                    val = np.nan_to_num(val, nan=0.0, posinf=1e9, neginf=-1e9)
                    numeric_data[:, i] = val
                else:
                    numeric_data[:, i] = 0.0

            numeric_df = pd.DataFrame(numeric_data, columns=self.numeric_cols, index=features.index)
            scaled_numeric = self.scaler.transform(numeric_df)
        else:
            scaled_numeric = np.empty((len(features), 0))

        # 2. Encode categorical 'type'
        if "type" in features.columns:
            type_vals = features[["type"]].astype(str).fillna("TRANSFER")
            encoded_type = self.encoder.transform(type_vals)
            encoded_type_names = [f"type_{t}" for t in KNOWN_TRANSACTION_TYPES]
        else:
            # Default zero vector if type is omitted
            encoded_type = np.zeros((len(features), len(KNOWN_TRANSACTION_TYPES)))
            encoded_type_names = [f"type_{t}" for t in KNOWN_TRANSACTION_TYPES]

        combined = np.hstack([scaled_numeric, encoded_type])
        output_df = pd.DataFrame(combined, columns=self.feature_names, index=features.index)

        # Sanity check: Ensure absolutely no NaNs or Infs
        if output_df.isna().any().any():
            output_df = output_df.fillna(0.0)

        return output_df

    def fit_transform(self, df_features: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df_features).transform(df_features)

    def save(self, filepath: str) -> None:
        """Serialize preprocessor state with joblib."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)
        logger.info("Saved fitted preprocessor to %s", filepath)

    @classmethod
    def load(cls, filepath: str) -> "TransactionPreprocessor":
        """Load serialized preprocessor state."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Preprocessor file not found at: {filepath}")
        obj = joblib.load(filepath)
        logger.info("Loaded preprocessor from %s", filepath)
        return obj


def run_phase_1_pipeline(
    raw_dir: str = "data/raw",
    processed_dir: str = "data/processed",
    models_dir: str = "models",
) -> Dict[str, Any]:
    """
    Executes and validates Phase 1:
    1. Dataset loading / generation
    2. Data cleaning & validation
    3. Target leakage separation
    4. Preprocessor fit & transform
    5. Persistence of preprocessed samples and pipeline artifact
    """
    logger.info("=== STARTING PHASE 1: DATASET LOADING & PREPROCESSING ===")
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load or generate
    raw_df, source_desc = load_dataset(raw_dir)
    logger.info("Data source: %s | Raw shape: %s", source_desc, raw_df.shape)

    # 2. Clean
    cleaned_df = clean_data(raw_df)

    # 3. Leakage prevention
    features_df, y_truth, dropped_cols = split_features_and_ground_truth(cleaned_df)
    logger.info("Modeling features shape: %s", features_df.shape)
    if y_truth is not None:
        fraud_count = int(y_truth.sum())
        logger.info("Ground-truth fraud records: %d (%.2f%%)", fraud_count, (fraud_count / len(y_truth)) * 100)

    # 4. Preprocessor
    preprocessor = TransactionPreprocessor(scaler_type="robust")
    transformed_df = preprocessor.fit_transform(features_df)
    logger.info("Transformed feature matrix shape: %s", transformed_df.shape)

    # 5. Save artifacts
    preprocessor_path = os.path.join(models_dir, "preprocessor.joblib")
    preprocessor.save(preprocessor_path)

    # Save processed preview
    processed_preview_path = os.path.join(processed_dir, "cleaned_features_sample.csv")
    transformed_df.head(100).to_csv(processed_preview_path, index=False)
    logger.info("Saved sample preprocessed features to: %s", processed_preview_path)

    summary = {
        "status": "SUCCESS",
        "data_source": source_desc,
        "raw_rows": len(raw_df),
        "cleaned_rows": len(cleaned_df),
        "feature_count": transformed_df.shape[1],
        "feature_names": preprocessor.feature_names,
        "ground_truth_available": y_truth is not None,
        "preprocessor_saved": os.path.exists(preprocessor_path),
        "preview_saved": os.path.exists(processed_preview_path),
    }

    logger.info("=== PHASE 1 COMPLETED SUCCESSFULLY ===")
    return summary


if __name__ == "__main__":
    summary_result = run_phase_1_pipeline()
    print("\n--- PHASE 1 EXECUTION SUMMARY ---")
    for k, v in summary_result.items():
        print(f"  {k}: {v}")
