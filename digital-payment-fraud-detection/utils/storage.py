"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: utils/storage.py
Description: SQLite-based persistent storage for transaction logs, live monitoring streams,
Alert Center management, and simulated banking layer telemetry (NexaBank, Finora, SecureWave).
"""

import os
import sys
import random
import sqlite3
import time
import logging
from typing import Dict, Any, List, Optional
import pandas as pd

# Ensure project root is in sys.path
_UTILS_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_UTILS_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.config import DB_PATH, RAW_DATA_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def get_db_connection() -> sqlite3.Connection:
    """Establish connection to local SQLite database with timeout protection."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Initialize database tables with indexes and schema migration for simulated banking."""
    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                step INTEGER NOT NULL,
                type TEXT NOT NULL,
                amount REAL NOT NULL,
                oldbalanceOrg REAL NOT NULL,
                newbalanceOrig REAL NOT NULL,
                oldbalanceDest REAL NOT NULL,
                newbalanceDest REAL NOT NULL,
                model_name TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                risk_level TEXT NOT NULL,
                action_status TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                is_alert INTEGER NOT NULL,
                alert_status TEXT NOT NULL,
                created_at REAL NOT NULL,
                bank_name TEXT,
                customer_name TEXT,
                masked_account TEXT,
                merchant TEXT,
                device TEXT,
                registered_location TEXT,
                tx_location TEXT,
                flag_reason TEXT,
                iso_score REAL,
                iso_status TEXT,
                lof_score REAL,
                lof_status TEXT,
                svm_score REAL,
                svm_status TEXT
            )
            """
        )

        # Dynamic schema migration for existing SQLite databases
        existing_cols = [row[1] for row in cursor.execute("PRAGMA table_info(transactions)").fetchall()]
        banking_cols = [
            ("bank_name", "TEXT"),
            ("customer_name", "TEXT"),
            ("masked_account", "TEXT"),
            ("merchant", "TEXT"),
            ("device", "TEXT"),
            ("registered_location", "TEXT"),
            ("tx_location", "TEXT"),
            ("flag_reason", "TEXT"),
            ("iso_score", "REAL"),
            ("iso_status", "TEXT"),
            ("lof_score", "REAL"),
            ("lof_status", "TEXT"),
            ("svm_score", "REAL"),
            ("svm_status", "TEXT"),
        ]
        for col_name, col_type in banking_cols:
            if col_name not in existing_cols:
                try:
                    cursor.execute(f"ALTER TABLE transactions ADD COLUMN {col_name} {col_type}")
                except Exception as e:
                    logger.debug("Column %s already present or failed: %s", col_name, e)

        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_timestamp ON transactions(timestamp)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_risk ON transactions(risk_level)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_alert ON transactions(is_alert, alert_status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_tx_bank ON transactions(bank_name)")
        conn.commit()
    logger.info("Initialized transactions database at %s", DB_PATH)


def log_transaction(tx_result: Dict[str, Any]) -> bool:
    """
    Persist scored transaction result to database including simulated banking metadata.
    High-risk transactions automatically create an active Alert.
    """
    init_db()
    risk = tx_result.get("risk_level", "LOW")
    is_alert = 1 if risk == "HIGH" else 0
    alert_status = "NEW" if is_alert else "NONE"
    created_at = time.time()

    bank_name = tx_result.get("bank_name", "NexaBank")
    cust_name = tx_result.get("customer_name", "Simulated Account Holder")
    masked_acc = tx_result.get("masked_account", "NXB-****-8492")
    merchant = tx_result.get("merchant", "CloudMart Superstore")
    device = tx_result.get("device", "Registered Device")
    reg_loc = tx_result.get("registered_location", "Mumbai, Maharashtra, IN")
    tx_loc = tx_result.get("tx_location", reg_loc)
    flag_reason = tx_result.get("flag_reasons_str", tx_result.get("flag_reason", ""))

    iso_score = float(tx_result.get("iso_score", tx_result.get("anomaly_score", 0.0)))
    iso_status = str(tx_result.get("iso_status", "FLAGGED" if iso_score >= 0.50 else "NORMAL"))
    lof_score = float(tx_result.get("lof_score", 0.0))
    lof_status = str(tx_result.get("lof_status", "FLAGGED" if lof_score >= 0.50 else "NORMAL"))
    svm_score = float(tx_result.get("svm_score", 0.0))
    svm_status = str(tx_result.get("svm_status", "FLAGGED" if svm_score >= 0.50 else "NORMAL"))

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT OR REPLACE INTO transactions (
                transaction_id, timestamp, step, type, amount,
                oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest,
                model_name, anomaly_score, risk_level, action_status,
                recommendation, is_alert, alert_status, created_at,
                bank_name, customer_name, masked_account, merchant,
                device, registered_location, tx_location, flag_reason,
                iso_score, iso_status, lof_score, lof_status, svm_score, svm_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(tx_result.get("transaction_id")),
                str(tx_result.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S"))),
                int(tx_result.get("step", 1)),
                str(tx_result.get("type", "PAYMENT")),
                float(tx_result.get("amount", 0.0)),
                float(tx_result.get("oldbalanceOrg", 0.0)),
                float(tx_result.get("newbalanceOrig", 0.0)),
                float(tx_result.get("oldbalanceDest", 0.0)),
                float(tx_result.get("newbalanceDest", 0.0)),
                str(tx_result.get("model_name", "Isolation Forest")),
                float(tx_result.get("anomaly_score", 0.0)),
                str(risk),
                str(tx_result.get("action_status", "NORMAL")),
                str(tx_result.get("recommendation", "")),
                is_alert,
                alert_status,
                created_at,
                bank_name,
                cust_name,
                masked_acc,
                merchant,
                device,
                reg_loc,
                tx_loc,
                flag_reason,
                iso_score,
                iso_status,
                lof_score,
                lof_status,
                svm_score,
                svm_status,
            ),
        )
        conn.commit()
    return True


def get_recent_transactions(limit: int = 100, bank_filter: Optional[str] = None) -> pd.DataFrame:
    """Retrieve most recent transactions in reverse chronological order, optionally by bank."""
    init_db()
    with get_db_connection() as conn:
        if bank_filter and bank_filter.upper() != "ALL":
            df = pd.read_sql_query(
                "SELECT * FROM transactions WHERE bank_name = ? ORDER BY created_at DESC LIMIT ?",
                conn,
                params=(bank_filter, limit),
            )
        else:
            df = pd.read_sql_query(
                "SELECT * FROM transactions ORDER BY created_at DESC LIMIT ?",
                conn,
                params=(limit,),
            )
    return df


def get_alerts(status_filter: Optional[str] = None, bank_filter: Optional[str] = None) -> pd.DataFrame:
    """Retrieve all high-risk alerts, optionally filtered by status and bank."""
    init_db()
    with get_db_connection() as conn:
        conditions = ["is_alert = 1"]
        params = []
        if status_filter and status_filter.upper() != "ALL":
            conditions.append("alert_status = ?")
            params.append(status_filter.upper())
        if bank_filter and bank_filter.upper() != "ALL":
            conditions.append("bank_name = ?")
            params.append(bank_filter)

        where_clause = " AND ".join(conditions)
        query = f"SELECT * FROM transactions WHERE {where_clause} ORDER BY created_at DESC"
        df = pd.read_sql_query(query, conn, params=tuple(params))
    return df


def update_alert_status(transaction_id: str, new_status: str) -> bool:
    """Update status of an alert ('REVIEWED', 'DISMISSED', or 'NEW')."""
    init_db()
    valid_statuses = ["NEW", "REVIEWED", "DISMISSED"]
    if new_status.upper() not in valid_statuses:
        raise ValueError(f"Invalid alert status: {new_status}. Must be one of {valid_statuses}")

    with get_db_connection() as conn:
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE transactions SET alert_status = ? WHERE transaction_id = ? AND is_alert = 1",
            (new_status.upper(), str(transaction_id)),
        )
        conn.commit()
        return cursor.rowcount > 0


def get_dashboard_statistics(bank_filter: Optional[str] = None) -> Dict[str, Any]:
    """
    Calculate dynamic dashboard KPI metrics strictly from database records.
    Never hardcoded.
    """
    init_db()
    with get_db_connection() as conn:
        cursor = conn.cursor()

        bank_clause = " WHERE bank_name = ?" if (bank_filter and bank_filter.upper() != "ALL") else ""
        bank_param = (bank_filter,) if bank_clause else ()

        def q(sql: str, params=()) -> Any:
            cursor.execute(sql, params)
            return cursor.fetchone()[0]

        total_tx = q(f"SELECT COUNT(*) FROM transactions{bank_clause}", bank_param)
        low_risk = q(f"SELECT COUNT(*) FROM transactions WHERE risk_level = 'LOW'{' AND bank_name = ?' if bank_clause else ''}", bank_param)
        med_risk = q(f"SELECT COUNT(*) FROM transactions WHERE risk_level = 'MEDIUM'{' AND bank_name = ?' if bank_clause else ''}", bank_param)
        high_risk = q(f"SELECT COUNT(*) FROM transactions WHERE risk_level = 'HIGH'{' AND bank_name = ?' if bank_clause else ''}", bank_param)
        active_alerts = q(f"SELECT COUNT(*) FROM transactions WHERE is_alert = 1 AND alert_status = 'NEW'{' AND bank_name = ?' if bank_clause else ''}", bank_param)

        avg_score = q(f"SELECT AVG(anomaly_score) FROM transactions{bank_clause}", bank_param)
        avg_score = float(avg_score) if avg_score is not None else 0.0

        total_volume = q(f"SELECT SUM(amount) FROM transactions{bank_clause}", bank_param)
        total_volume = float(total_volume) if total_volume is not None else 0.0

    return {
        "total_transactions": total_tx,
        "normal_count": low_risk,
        "suspicious_count": med_risk,
        "high_risk_count": high_risk,
        "active_alerts": active_alerts,
        "avg_anomaly_score": round(avg_score, 4),
        "total_volume": round(total_volume, 2),
    }


def seed_demo_baseline_if_empty(pipeline: Any, n_samples: int = 40) -> None:
    """
    Pre-populates the database with real simulated banking transactions scored through
    the ML pipeline, providing a functional historical dashboard on startup.
    """
    init_db()
    stats = get_dashboard_statistics()
    if stats["total_transactions"] >= 20:
        return

    logger.info("Seeding initial historical banking transactions scored through model...")
    from src.simulated_banking import simulate_banking_transaction, FICTIONAL_BANKS

    banks = list(FICTIONAL_BANKS.keys())
    for i in range(n_samples):
        b_name = random.choice(banks)
        custs = FICTIONAL_BANKS[b_name]["customers"]
        c_id = random.choice(custs)["id"]
        # Mostly normal, few suspicious
        mode = "suspicious" if i in [5, 14, 22] else "normal"
        record = simulate_banking_transaction(b_name, c_id, mode=mode, pipeline=pipeline)
        log_transaction(record)

    logger.info("Seeded %d scored banking transactions into SQLite database.", n_samples)


def reset_database(pipeline: Any = None) -> None:
    """Wipes transaction database and reseeds baseline."""
    if os.path.exists(DB_PATH):
        try:
            os.remove(DB_PATH)
            logger.info("Database wiped.")
        except Exception as e:
            logger.warning("Could not delete DB file directly: %s", e)
    init_db()
    if pipeline:
        seed_demo_baseline_if_empty(pipeline, n_samples=30)
