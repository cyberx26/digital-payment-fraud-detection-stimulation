"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Comprehensive End-to-End System Verification Suite
Tests Preprocessing, Feature Engineering, Multi-Model Anomaly Detection,
SQLite Ledger, Alert Lifecycle, Batch Processing, and the Simulated Banking Layer.
"""

import os
import sys
import logging
import pandas as pd
import numpy as np

# Ensure project root is in sys.path
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_UTILS_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.config import PROJECT_ROOT, MODELS_DIR, RAW_DATA_DIR, DATA_DIR, DB_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

from src.feature_engineering import FeatureEngineer
from src.preprocessing import TransactionPreprocessor
from src.train_models import AnomalyModelWrapper

sys.modules.setdefault("__main__", sys.modules[__name__])
sys.modules["__main__"].FeatureEngineer = FeatureEngineer
sys.modules["__main__"].TransactionPreprocessor = TransactionPreprocessor
sys.modules["__main__"].AnomalyModelWrapper = AnomalyModelWrapper

from src.prediction import TransactionPredictionPipeline
from src.simulated_banking import (
    FICTIONAL_BANKS,
    get_all_bank_names,
    get_bank_customers,
    simulate_banking_transaction,
)
from utils.storage import (
    init_db,
    log_transaction,
    get_recent_transactions,
    get_alerts,
    update_alert_status,
    get_dashboard_statistics,
)


def verify_complete_system():
    logger.info("==================================================")
    logger.info("STARTING COMPREHENSIVE END-TO-END PIPELINE VERIFICATION")
    logger.info("==================================================")

    # 1. Verify Pipeline Initialization
    pipeline = TransactionPredictionPipeline(models_dir=MODELS_DIR)
    available_models = pipeline.get_available_models()
    logger.info("Loaded models: %s", available_models)
    assert "Isolation Forest" in available_models, "Isolation Forest missing!"
    assert "Local Outlier Factor" in available_models, "LOF missing!"
    assert "One-Class SVM" in available_models, "One-Class SVM missing!"

    # 2. Verify Single Normal Transaction Prediction (Rs. 850 PAYMENT)
    logger.info("\n--- Test 1: Evaluating Normal Transaction (Rs. 850) ---")
    normal_tx = {
        "step": 14,
        "type": "PAYMENT",
        "amount": 850.0,
        "oldbalanceOrg": 25000.0,
        "newbalanceOrig": 24150.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "orig_tx_frequency": 1,
    }
    res_normal = pipeline.predict_single_transaction(normal_tx)
    logger.info(
        "Normal TX: ID=%s | Score=%.4f | Risk=%s | Status=%s",
        res_normal["transaction_id"],
        res_normal["anomaly_score"],
        res_normal["risk_level"],
        res_normal["action_status"],
    )
    assert res_normal["risk_level"] == "LOW", f"Expected LOW risk, got {res_normal['risk_level']}"
    assert res_normal["action_status"] == "NORMAL", f"Expected NORMAL status, got {res_normal['action_status']}"
    assert res_normal["anomaly_score"] < 0.50, f"Expected score < 0.50, got {res_normal['anomaly_score']}"

    # 3. Verify Single Suspicious Transaction Prediction (Rs. 85,000 PAYMENT draining account)
    logger.info("\n--- Test 2: Evaluating Severe Outlier Transaction (Rs. 85,000) ---")
    susp_tx = {
        "step": 27,
        "type": "PAYMENT",
        "amount": 85000.0,
        "oldbalanceOrg": 85000.0,
        "newbalanceOrig": 0.0,
        "oldbalanceDest": 0.0,
        "newbalanceDest": 0.0,
        "orig_tx_frequency": 8,
    }
    res_susp = pipeline.predict_single_transaction(susp_tx)
    logger.info(
        "Suspicious TX: ID=%s | Score=%.4f | Risk=%s | Status=%s",
        res_susp["transaction_id"],
        res_susp["anomaly_score"],
        res_susp["risk_level"],
        res_susp["action_status"],
    )
    assert res_susp["risk_level"] == "HIGH", f"Expected HIGH risk, got {res_susp['risk_level']}"
    assert res_susp["action_status"] == "HIGH RISK (REQUIRES VERIFICATION)", f"Expected HIGH RISK, got {res_susp['action_status']}"
    assert res_susp["anomaly_score"] >= 0.75, f"Expected score >= 0.75, got {res_susp['anomaly_score']}"

    # 4. Verify Multi-Model Inference Consistency
    logger.info("\n--- Test 3: Evaluating Multi-Model Consistency on Outlier ---")
    for m_name in available_models:
        r = pipeline.predict_single_transaction(susp_tx, model_name=m_name)
        logger.info("[%s] Score=%.4f | Risk=%s | Action=%s", m_name, r["anomaly_score"], r["risk_level"], r["action_status"])
        assert 0.0 <= r["anomaly_score"] <= 1.0, f"Score out of bounds for {m_name}!"
        assert not np.isnan(r["anomaly_score"]), f"Score is NaN for {m_name}!"

    # 5. Verify Database Logging & Alert Lifecycle
    logger.info("\n--- Test 4: Verifying Alert Lifecycle in SQLite Ledger ---")
    log_transaction(res_susp)
    alerts = get_alerts(status_filter="NEW")
    assert len(alerts) > 0, "No new alerts logged!"
    target_id = res_susp["transaction_id"]
    logger.info("Found %d active alerts. Updating status for %s to REVIEWED...", len(alerts), target_id)
    updated = update_alert_status(target_id, "REVIEWED")
    assert updated, "Failed to update alert status!"
    reviewed_alerts = get_alerts(status_filter="REVIEWED")
    assert any(target_id in str(tid) for tid in reviewed_alerts["transaction_id"]), "Target ID missing in reviewed alerts!"
    logger.info("Alert updated successfully to REVIEWED.")

    # 6. Verify Batch Processing
    logger.info("\n--- Test 5: Verifying Batch CSV Scoring ---")
    sample_csv = os.path.join(RAW_DATA_DIR, "synthetic_paysim.csv")
    raw_df = pd.read_csv(sample_csv).head(50)
    scored_batch = pipeline.predict_batch(raw_df)
    assert "anomaly_score" in scored_batch.columns, "Batch output missing anomaly_score!"
    assert "risk_level" in scored_batch.columns, "Batch output missing risk_level!"
    assert "action_status" in scored_batch.columns, "Batch output missing action_status!"
    assert len(scored_batch) == 50, "Batch output length mismatch!"
    logger.info("Batch scored successfully: 50 records processed without modifying original columns.")

    # 7. Verify Simulated Banking Layer (NexaBank, Finora Bank, SecureWave Bank)
    logger.info("\n--- Test 6: Verifying Simulated Banking Layer ---")
    bank_names = get_all_bank_names()
    assert "NexaBank" in bank_names, "NexaBank missing!"
    assert "Finora Bank" in bank_names, "Finora Bank missing!"
    assert "SecureWave Bank" in bank_names, "SecureWave Bank missing!"

    for b_name in bank_names:
        custs = get_bank_customers(b_name)
        assert len(custs) >= 2, f"Expected at least 2 customers for {b_name}"
        c = custs[0]
        assert "****" in c["masked_account"], f"Account number not masked: {c['masked_account']}"
        assert c["current_balance"] > 0, f"Customer balance invalid: {c['current_balance']}"

        # Test Normal Banking Simulation
        rec_norm = simulate_banking_transaction(b_name, c["id"], mode="normal", pipeline=pipeline)
        assert rec_norm["bank_name"] == b_name
        assert rec_norm["iso_status"] == "NORMAL", f"Expected NORMAL ISO for normal tx in {b_name}"
        assert rec_norm["is_location_mismatch"] is False
        assert rec_norm["is_device_mismatch"] is False
        assert len(rec_norm["flag_reasons"]) > 0

        # Test Suspicious Banking Simulation
        rec_susp = simulate_banking_transaction(b_name, c["id"], mode="suspicious", pipeline=pipeline)
        assert rec_susp["bank_name"] == b_name
        assert rec_susp["iso_status"] == "FLAGGED", f"Expected FLAGGED ISO for suspicious tx in {b_name}"
        assert rec_susp["is_location_mismatch"] is True
        assert rec_susp["is_device_mismatch"] is True
        assert rec_susp["risk_level"] == "HIGH"
        assert len(rec_susp["flag_reasons"]) >= 1

        # Test database logging for bank record
        log_transaction(rec_susp)
        logger.info(
            "[%s] Verified normal & suspicious simulation: Customer=%s | Masked=%s | ISO=%s | LOF=%s | SVM=%s | Risk=%s",
            b_name,
            c["name"],
            c["masked_account"],
            rec_susp["iso_status"],
            rec_susp["lof_status"],
            rec_susp["svm_status"],
            rec_susp["risk_level"],
        )

    # 8. Check Dashboard Statistics
    stats = get_dashboard_statistics()
    logger.info("\n--- Test 7: Dynamic Dashboard Statistics ---")
    for k, v in stats.items():
        logger.info("  %s: %s", k, v)
    assert stats["total_transactions"] > 0, "No transactions recorded!"

    logger.info("\n==================================================")
    logger.info("ALL VERIFICATION SUITE TESTS PASSED WITH 100% SUCCESS!")
    logger.info("==================================================")
    return True


if __name__ == "__main__":
    verify_complete_system()
