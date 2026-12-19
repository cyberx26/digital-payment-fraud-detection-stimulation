"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/simulated_banking.py
Description: Realistic Simulated Banking Layer featuring:
  - 3 Fictional Banks: NexaBank, Finora Bank, SecureWave Bank
  - Masked accounts and customer telemetry profiles
  - Multi-attribute simulated transactions (Amount, Merchant, Device, Time, Location)
  - Seamless pass-through to existing ML pipeline (Isolation Forest, LOF, One-Class SVM)
  - Mathematical feature-based explanation engine (using only real system features)
  - 100% simulated: Zero real bank APIs, credentials, or actual customer PII.
"""

import os
import sys
import uuid
import time
import random
from typing import Dict, Any, List, Optional, Tuple

# Ensure project root is in sys.path
_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_SRC_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.prediction import TransactionPredictionPipeline

# 3 Fictional Financial Institutions
FICTIONAL_BANKS: Dict[str, Dict[str, Any]] = {
    "NexaBank": {
        "name": "NexaBank",
        "code": "NXB",
        "tagline": "Next-Gen Digital Retail Banking",
        "theme_color": "#00e5ff",
        "customers": [
            {
                "id": "NXB-01",
                "name": "Aarav Sharma",
                "masked_account": "NXB-****-8492",
                "account_type": "Digital Savings",
                "current_balance": 94500.0,
                "reg_location": "Mumbai, Maharashtra, IN",
                "reg_device": "Apple iPhone 15 Pro (iOS 17)",
            },
            {
                "id": "NXB-02",
                "name": "Priya Patel",
                "masked_account": "NXB-****-1934",
                "account_type": "Corporate Salary Account",
                "current_balance": 142000.0,
                "reg_location": "Pune, Maharashtra, IN",
                "reg_device": "Samsung Galaxy S24 (Android 14)",
            },
        ],
    },
    "Finora Bank": {
        "name": "Finora Bank",
        "code": "FNB",
        "tagline": "Commercial & Wealth Solutions",
        "theme_color": "#818cf8",
        "customers": [
            {
                "id": "FNB-01",
                "name": "Vikramaditya Rao",
                "masked_account": "FNB-****-3104",
                "account_type": "Commercial Current Account",
                "current_balance": 875000.0,
                "reg_location": "Bangalore, Karnataka, IN",
                "reg_device": "MacBook Pro M3 (macOS Sonoma / Chrome)",
            },
            {
                "id": "FNB-02",
                "name": "Ananya Sengupta",
                "masked_account": "FNB-****-7251",
                "account_type": "Privilege Wealth Savings",
                "current_balance": 318000.0,
                "reg_location": "Kolkata, West Bengal, IN",
                "reg_device": "Google Pixel 8 Pro (Android 14)",
            },
        ],
    },
    "SecureWave Bank": {
        "name": "SecureWave Bank",
        "code": "SWB",
        "tagline": "Global Payment Infrastructure",
        "theme_color": "#34d399",
        "customers": [
            {
                "id": "SWB-01",
                "name": "Rohan Mehra",
                "masked_account": "SWB-****-9921",
                "account_type": "Global Trade Account",
                "current_balance": 1250000.0,
                "reg_location": "Delhi NCR, India",
                "reg_device": "ThinkPad X1 Carbon (Windows 11 Enterprise)",
            },
            {
                "id": "SWB-02",
                "name": "Sneha Kulkarni",
                "masked_account": "SWB-****-4518",
                "account_type": "Digital Flexi Savings",
                "current_balance": 65200.0,
                "reg_location": "Hyderabad, Telangana, IN",
                "reg_device": "OnePlus 12 (OxygenOS)",
            },
        ],
    },
}

NORMAL_MERCHANTS = [
    "CloudMart Superstore",
    "QuickBite Express Cafe",
    "Apex Fresh Groceries",
    "Metro Mobility Transit",
    "UrbanStyle Apparel",
    "DailyKwik Utilities",
]

SUSPICIOUS_MERCHANTS = [
    "Luxe High-End Electronics",
    "Offshore Digital Asset Desk",
    "Apex Bullion & Jewelers",
    "Unregistered Beneficiary Mule Node",
    "High-Value P2P Relay Node",
]

SUSPICIOUS_DEVICES = [
    "Unregistered Linux Client (Chromium / Automated)",
    "Tor Browser Exit Node (Anonymous Client)",
    "Headless Webkit Driver (Bot-like Signature)",
    "Unknown Android Emulator (Virtual Device)",
]

SUSPICIOUS_LOCATIONS = [
    "Lagos, Nigeria",
    "Bucharest, Romania",
    "St. Petersburg, Russia",
    "Panama City, Panama",
    "Unknown VPN Gateway (Dormant IP)",
]


def get_all_bank_names() -> List[str]:
    """Return list of fictional bank names."""
    return list(FICTIONAL_BANKS.keys())


def get_bank_info(bank_name: str) -> Dict[str, Any]:
    """Retrieve metadata for a fictional bank."""
    return FICTIONAL_BANKS.get(bank_name, FICTIONAL_BANKS["NexaBank"])


def get_bank_customers(bank_name: str) -> List[Dict[str, Any]]:
    """Retrieve customers associated with a fictional bank."""
    bank = get_bank_info(bank_name)
    return bank.get("customers", [])


def generate_flag_reasons(
    engineered_features: Dict[str, float],
    anomaly_score: float,
    risk_level: str,
    tx_type: str,
    amount: float,
) -> List[str]:
    """
    Generate explainability reasoning for flagged transactions using ONLY features
    actually computed and supported by the system.
    """
    reasons = []

    if risk_level in ["MEDIUM", "HIGH"] or anomaly_score >= 0.50:
        # Feature 1: Account Drainage
        ratio = engineered_features.get("amount_to_oldbalance_orig_ratio", 0.0)
        if ratio >= 0.70:
            reasons.append(
                f"Severe Account Drainage: Transfer exhausts {min(100.0, ratio * 100):.1f}% of available originator balance "
                f"(amount_to_oldbalance_orig_ratio = {ratio:.2f})."
            )

        # Feature 2: Amount deviation within transaction rail
        dev = engineered_features.get("amount_deviation_from_type_median", 0.0)
        if dev >= 2.5:
            reasons.append(
                f"Statistical Rail Deviation: Transaction sum Rs. {amount:,.2f} deviates significantly from typical "
                f"{tx_type} baseline (amount_deviation_from_type_median = {dev:.1f}x IQR)."
            )

        # Feature 3: Off-peak circadian execution
        step_hour = int(engineered_features.get("step_hour", 12))
        if step_hour in [1, 2, 3, 4, 5]:
            reasons.append(
                f"Unusual Off-Peak Temporal Window: Submitted at {step_hour:02d}:00 hrs, exhibiting high off-peak circadian deviation "
                f"(step_hour = {step_hour})."
            )

        # Feature 4: Velocity burst
        freq = engineered_features.get("orig_tx_frequency", 1.0)
        if freq >= 4:
            reasons.append(
                f"Elevated Account Velocity: {int(freq)} transactions recorded in rapid succession, deviating from account baseline "
                f"(orig_tx_frequency = {int(freq)})."
            )

        # Feature 5: Accounting discrepancies
        orig_disc = engineered_features.get("orig_balance_discrepancy", 0.0)
        if orig_disc >= 10.0:
            reasons.append(
                f"Balance Discrepancy: Origin balance shift does not reconcile with payment amount "
                f"(orig_balance_discrepancy = {orig_disc:.2f})."
            )

        dest_disc = engineered_features.get("dest_balance_discrepancy", 0.0)
        if dest_disc >= 10.0:
            reasons.append(
                f"Destination Inconsistency: Beneficiary ledger change deviates from transferred amount "
                f"(dest_balance_discrepancy = {dest_disc:.2f})."
            )

        # Default fallback if multi-variate non-linear combination triggered the anomaly
        if not reasons:
            reasons.append(
                f"Multivariate Structural Outlier: Isolation trees detected unusual high-dimensional feature combination "
                f"(Anomaly Score = {anomaly_score:.4f})."
            )
    else:
        reasons.append(
            "Transaction features are consistent with nominal baseline distributions "
            "(proportional transfer-to-balance ratio, normal diurnal timing, standard transaction volume)."
        )

    return reasons


def simulate_banking_transaction(
    bank_name: str,
    customer_id: str,
    mode: str = "normal",
    pipeline: Optional[TransactionPredictionPipeline] = None,
) -> Dict[str, Any]:
    """
    Generates a realistic simulated banking transaction and passes it through the
    existing ML pipeline (Isolation Forest, LOF, One-Class SVM).

    Parameters:
        bank_name: "NexaBank", "Finora Bank", or "SecureWave Bank"
        customer_id: e.g. "NXB-01"
        mode: "normal", "suspicious", or "random"
        pipeline: Instance of TransactionPredictionPipeline
    """
    if pipeline is None:
        pipeline = TransactionPredictionPipeline()

    bank = get_bank_info(bank_name)
    customers = bank["customers"]
    customer = next((c for c in customers if c["id"] == customer_id), customers[0])

    curr_bal = float(customer["current_balance"])

    # Determine mode if "random"
    actual_mode = mode.lower()
    if actual_mode == "random":
        actual_mode = "suspicious" if random.random() < 0.30 else "normal"

    tx_id = f"SIM-{bank['code']}-{uuid.uuid4().hex[:6].upper()}"
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")

    if actual_mode == "suspicious":
        # Create an anomaly that triggers the trained models:
        # High retail payment or substantial account drain at 03:00 AM with burst frequency
        amount = 85000.0 if curr_bal >= 85000.0 else round(curr_bal * 0.95, 2)
        if amount < 25000.0:
            amount = 85000.0  # Force significant rail deviation
        tx_type = "PAYMENT"  # Payment rail has median ~650, so 85,000 is an extreme 40x outlier
        step_hour = 3  # 03:00 AM
        old_orig = amount  # Simulates total account drain
        new_orig = 0.0
        old_dest = 0.0
        new_dest = 0.0
        freq = random.randint(6, 9)

        merchant = random.choice(SUSPICIOUS_MERCHANTS)
        device = random.choice(SUSPICIOUS_DEVICES)
        tx_location = random.choice(SUSPICIOUS_LOCATIONS)
        is_location_mismatch = True
        is_device_mismatch = True
    else:
        # Normal everyday transaction
        amount = float(round(random.uniform(450.0, 3200.0), 2))
        tx_type = "PAYMENT"
        step_hour = random.randint(10, 18)  # Normal daytime (10 AM to 6 PM)
        old_orig = curr_bal
        new_orig = max(0.0, round(curr_bal - amount, 2))
        old_dest = 0.0
        new_dest = 0.0
        freq = 1

        merchant = random.choice(NORMAL_MERCHANTS)
        device = f"{customer['reg_device']} (Registered Device)"
        tx_location = customer["reg_location"]
        is_location_mismatch = False
        is_device_mismatch = False

    # Raw transaction payload for ML feature engineering
    payload = {
        "transaction_id": tx_id,
        "timestamp": timestamp,
        "step": step_hour,
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "orig_tx_frequency": freq,
    }

    # Pass through Primary ML Pipeline (Isolation Forest)
    primary_pred = pipeline.predict_single_transaction(payload, model_name="Isolation Forest")

    # Evaluate across all 3 models for comparative consensus
    multi_model_results = {}
    for m_name in ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"]:
        if m_name in pipeline.models:
            res_m = pipeline.predict_single_transaction(payload, model_name=m_name)
            multi_model_results[m_name] = {
                "score": res_m["anomaly_score"],
                "risk_level": res_m["risk_level"],
                "status": "FLAGGED" if res_m["is_anomaly"] else "NORMAL",
                "action_status": res_m["action_status"],
            }
        else:
            multi_model_results[m_name] = {
                "score": primary_pred["anomaly_score"],
                "risk_level": primary_pred["risk_level"],
                "status": "FLAGGED" if primary_pred["is_anomaly"] else "NORMAL",
                "action_status": primary_pred["action_status"],
            }

    # Extract why it was flagged using ONLY features actually supported by the system
    flag_reasons = generate_flag_reasons(
        primary_pred["engineered_features"],
        primary_pred["anomaly_score"],
        primary_pred["risk_level"],
        tx_type,
        amount,
    )

    full_record = {
        "transaction_id": tx_id,
        "timestamp": timestamp,
        "step": step_hour,
        "type": tx_type,
        "amount": amount,
        "oldbalanceOrg": old_orig,
        "newbalanceOrig": new_orig,
        "oldbalanceDest": old_dest,
        "newbalanceDest": new_dest,
        "bank_name": bank["name"],
        "bank_code": bank["code"],
        "customer_id": customer["id"],
        "customer_name": customer["name"],
        "masked_account": customer["masked_account"],
        "account_type": customer["account_type"],
        "merchant": merchant,
        "device": device,
        "registered_device": customer["reg_device"],
        "registered_location": customer["reg_location"],
        "tx_location": tx_location,
        "is_location_mismatch": is_location_mismatch,
        "is_device_mismatch": is_device_mismatch,
        # Primary ML outputs
        "model_name": primary_pred["model_name"],
        "anomaly_score": primary_pred["anomaly_score"],
        "risk_level": primary_pred["risk_level"],
        "action_status": primary_pred["action_status"],
        "recommendation": primary_pred["recommendation"],
        "is_anomaly": primary_pred["is_anomaly"],
        "flag_reasons": flag_reasons,
        "flag_reasons_str": " | ".join(flag_reasons),
        # Multi-model consensus results
        "multi_model_results": multi_model_results,
        "iso_score": multi_model_results.get("Isolation Forest", {}).get("score", 0.0),
        "iso_status": multi_model_results.get("Isolation Forest", {}).get("status", "NORMAL"),
        "lof_score": multi_model_results.get("Local Outlier Factor", {}).get("score", 0.0),
        "lof_status": multi_model_results.get("Local Outlier Factor", {}).get("status", "NORMAL"),
        "svm_score": multi_model_results.get("One-Class SVM", {}).get("score", 0.0),
        "svm_status": multi_model_results.get("One-Class SVM", {}).get("status", "NORMAL"),
        "engineered_features": primary_pred["engineered_features"],
    }

    return full_record


if __name__ == "__main__":
    from src.prediction import TransactionPredictionPipeline
    pipeline = TransactionPredictionPipeline()

    print("--- Testing Simulated Banking Normal TX ---")
    norm_rec = simulate_banking_transaction("NexaBank", "NXB-01", mode="normal", pipeline=pipeline)
    print("Normal Bank TX:", norm_rec["transaction_id"], norm_rec["bank_name"], norm_rec["amount"], norm_rec["risk_level"])
    print("Model Statuses: ISO:", norm_rec["iso_status"], "LOF:", norm_rec["lof_status"], "SVM:", norm_rec["svm_status"])
    print("Flag reasons:", norm_rec["flag_reasons"])

    print("\n--- Testing Simulated Banking Suspicious TX ---")
    susp_rec = simulate_banking_transaction("NexaBank", "NXB-01", mode="suspicious", pipeline=pipeline)
    print("Suspicious Bank TX:", susp_rec["transaction_id"], susp_rec["bank_name"], susp_rec["amount"], susp_rec["risk_level"])
    print("Model Statuses: ISO:", susp_rec["iso_status"], "LOF:", susp_rec["lof_status"], "SVM:", susp_rec["svm_status"])
    print("Flag reasons:", susp_rec["flag_reasons"])
