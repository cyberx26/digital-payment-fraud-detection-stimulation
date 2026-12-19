"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Streamlit Application: app/app.py
Cybersecurity / Financial Intelligence Theme
Integrated Realistic Simulated Banking Layer:
  - 3 Fictional Banks: NexaBank, Finora Bank, SecureWave Bank
  - Masked customer accounts & telemetry profiles (Registered vs Tx Device & Location)
  - Multi-model consensus: Isolation Forest, Local Outlier Factor, One-Class SVM
  - Feature-level explainability audit based strictly on supported system features
  - Full 8-Page Operations Suite
"""

import os
import sys

# Ensure project root is in sys.path before any local imports
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.abspath(os.path.join(_APP_DIR, ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
  
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROJECT_ROOT, MODELS_DIR, DATA_DIR, RAW_DATA_DIR, DB_PATH

import time
import io
import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

# Ensure unpickling compatibility under Streamlit runtime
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
    get_bank_info,
    get_bank_customers,
    simulate_banking_transaction,
)
from utils.storage import (
    log_transaction,
    get_recent_transactions,
    get_alerts,
    update_alert_status,
    get_dashboard_statistics,
    seed_demo_baseline_if_empty,
    reset_database,
)

# Page configuration
st.set_page_config(
    page_title="FinDefend AI | Banking Cyber-Telemetry",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Cybersecurity / Fintech Dark CSS
CUSTOM_CSS = """
<style>
    /* Dark Cybersecurity Base */
    .stApp {
        background-color: #0b0f19;
        color: #e2e8f0;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", sans-serif;
    }
    
    /* Academic Banner */
    .academic-banner {
        background: linear-gradient(90deg, #1e1b4b 0%, #0f172a 100%);
        border: 1px solid #4338ca;
        padding: 8px 16px;
        border-radius: 8px;
        font-size: 0.82rem;
        color: #a5b4fc;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 1.2rem;
    }
    .academic-badge {
        background-color: #4338ca;
        color: #ffffff;
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.72rem;
        letter-spacing: 0.05em;
    }

    /* Metric Cards */
    .metric-card {
        background: #111827;
        border: 1px solid #1f2937;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.4);
    }
    .metric-title {
        color: #94a3b8;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #f8fafc;
        font-size: 1.6rem;
        font-weight: 700;
    }
    .metric-sub {
        font-size: 0.72rem;
        color: #64748b;
        margin-top: 4px;
    }

    /* Status Badges */
    .badge-normal {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid #059669;
        padding: 2px 8px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
    }
    .badge-flagged {
        background-color: rgba(239, 68, 68, 0.2);
        color: #f87171;
        border: 1px solid #dc2626;
        padding: 2px 8px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 700;
    }
    .badge-suspicious {
        background-color: rgba(245, 158, 11, 0.15);
        color: #fbbf24;
        border: 1px solid #d97706;
        padding: 2px 8px;
        border-radius: 9999px;
        font-size: 0.72rem;
        font-weight: 600;
    }

    /* Bank Profile Card */
    .bank-card {
        background: #111827;
        border: 1px solid #1f293d;
        border-left: 5px solid #00e5ff;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 1rem;
    }
    
    /* Telemetry Intercept Box */
    .intercept-box {
        background: #111827;
        border: 1px solid #374151;
        border-radius: 10px;
        padding: 16px 20px;
        margin-bottom: 1.2rem;
    }

    .telemetry-row {
        display: flex;
        justify-content: space-between;
        margin-bottom: 6px;
        font-size: 0.85rem;
    }
    .telemetry-label {
        color: #94a3b8;
    }
    .telemetry-val {
        color: #f8fafc;
        font-weight: 600;
    }
    .telemetry-mismatch {
        color: #f87171;
        font-weight: 700;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_pipeline():
    """Load and cache the transaction inference engine."""
    try:
        pipe = TransactionPredictionPipeline(models_dir=MODELS_DIR)
        seed_demo_baseline_if_empty(pipe, n_samples=35)
        return pipe
    except Exception as e:
        st.error(f"Error loading prediction pipeline: {e}")
        return None


pipeline = load_pipeline()

# Session State Initialization
if "live_sim_running" not in st.session_state:
    st.session_state.live_sim_running = False
if "latest_analyzed_tx" not in st.session_state:
    st.session_state.latest_analyzed_tx = None
if "demo_call_prompt" not in st.session_state:
    st.session_state.demo_call_prompt = None
if "selected_page" not in st.session_state:
    st.session_state.selected_page = "📊 Overview Dashboard"
if "selected_bank" not in st.session_state:
    st.session_state.selected_bank = "NexaBank"
if "selected_customer" not in st.session_state:
    st.session_state.selected_customer = "NXB-01"

# ==============================================================================
# SIDEBAR: BANKING & DEMO CONTROLS
# ==============================================================================
with st.sidebar:
    st.markdown("### 🛡️ FinDefend AI")
    st.caption("Banking Anomaly Telemetry & Detection")
    st.markdown("---")

    # 1. Fictional Bank Selector
    st.markdown("#### 🏦 Fictional Bank Entity")
    bank_options = get_all_bank_names()
    chosen_bank = st.selectbox(
        "Select Active Bank:",
        options=bank_options,
        index=bank_options.index(st.session_state.selected_bank) if st.session_state.selected_bank in bank_options else 0,
        help="Simulated institutions for live demonstration.",
    )
    st.session_state.selected_bank = chosen_bank
    bank_info = get_bank_info(chosen_bank)

    # 2. Customer / Account Selector
    customers = get_bank_customers(chosen_bank)
    cust_labels = {c["id"]: f"{c['name']} ({c['masked_account']})" for c in customers}
    cust_ids = [c["id"] for c in customers]
    default_cust_idx = cust_ids.index(st.session_state.selected_customer) if st.session_state.selected_customer in cust_ids else 0

    chosen_cust_id = st.selectbox(
        "Select Customer Account:",
        options=cust_ids,
        index=default_cust_idx,
        format_func=lambda x: cust_labels.get(x, x),
    )
    st.session_state.selected_customer = chosen_cust_id
    curr_cust = next((c for c in customers if c["id"] == chosen_cust_id), customers[0])

    # Display selected customer telemetry preview in sidebar
    st.markdown(
        f"""
        <div style="background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:10px; font-size:0.75rem; margin-top:4px;">
            <div><span style="color:#94a3b8;">Account:</span> <strong style="color:#e2e8f0;">{curr_cust['masked_account']}</strong></div>
            <div><span style="color:#94a3b8;">Type:</span> {curr_cust['account_type']}</div>
            <div><span style="color:#94a3b8;">Balance:</span> <strong style="color:#38bdf8;">₹{curr_cust['current_balance']:,.2f}</strong></div>
            <div><span style="color:#94a3b8;">Reg Location:</span> {curr_cust['reg_location']}</div>
            <div><span style="color:#94a3b8;">Reg Device:</span> {curr_cust['reg_device']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.markdown("#### ⚡ Simulation Trigger Buttons")

    # Primary Action Button
    if st.button("⚡ Simulate Incoming Transaction", use_container_width=True, type="primary"):
        if pipeline:
            rec = simulate_banking_transaction(chosen_bank, chosen_cust_id, mode="random", pipeline=pipeline)
            log_transaction(rec)
            st.session_state.latest_analyzed_tx = rec
            if rec["risk_level"] == "HIGH":
                st.session_state.demo_call_prompt = rec
            else:
                st.session_state.demo_call_prompt = None
            st.rerun()

    c_b1, c_b2 = st.columns(2)
    with c_b1:
        if st.button("✅ Normal TX", use_container_width=True, help="Simulate everyday retail purchase (₹450 - ₹3,200)"):
            if pipeline:
                rec = simulate_banking_transaction(chosen_bank, chosen_cust_id, mode="normal", pipeline=pipeline)
                log_transaction(rec)
                st.session_state.latest_analyzed_tx = rec
                st.session_state.demo_call_prompt = None
                st.rerun()
    with c_b2:
        if st.button("🚨 Suspicious TX", use_container_width=True, help="Simulate account drain & rail deviation (₹85,000)"):
            if pipeline:
                rec = simulate_banking_transaction(chosen_bank, chosen_cust_id, mode="suspicious", pipeline=pipeline)
                log_transaction(rec)
                st.session_state.latest_analyzed_tx = rec
                st.session_state.demo_call_prompt = rec
                st.rerun()

    if st.button("🎲 Random Transaction", use_container_width=True):
        if pipeline:
            rec = simulate_banking_transaction(chosen_bank, chosen_cust_id, mode="random", pipeline=pipeline)
            log_transaction(rec)
            st.session_state.latest_analyzed_tx = rec
            if rec["risk_level"] == "HIGH":
                st.session_state.demo_call_prompt = rec
            else:
                st.session_state.demo_call_prompt = None
            st.rerun()

    # Stream toggle button
    sim_label = "⏹️ Stop Stream" if st.session_state.live_sim_running else "▶️ Live Stream Feed"
    if st.button(sim_label, use_container_width=True):
        st.session_state.live_sim_running = not st.session_state.live_sim_running
        st.rerun()

    if st.button("🔄 Reset Demo Data", use_container_width=True):
        if pipeline:
            reset_database(pipeline)
            st.session_state.latest_analyzed_tx = None
            st.session_state.demo_call_prompt = None
            st.success("Demo baseline reset successfully.")
            st.rerun()

    st.markdown("---")
    pages = [
        "📊 Overview Dashboard",
        "⚡ Live Transaction Monitor",
        "🔍 Check Transaction",
        "🚨 Alert Center",
        "📈 Analytics",
        "📁 Batch Analysis",
        "🧠 Model Performance",
        "ℹ️ About Project",
    ]
    selected_page = st.radio("Navigation", pages, index=pages.index(st.session_state.selected_page))
    st.session_state.selected_page = selected_page

    st.markdown("---")
    st.caption("🔒 All Data 100% Simulated")
    st.caption("No real banks, credentials or card APIs")

# Academic Header Banner
st.markdown(
    """
    <div class="academic-banner">
        <div>
            <span class="academic-badge">ACADEMIC DEMONSTRATION</span>
            &nbsp; <strong>SIMULATED TRANSACTIONS ONLY</strong> — An anomaly represents structural statistical deviation, NOT proven fraud.
        </div>
        <div style="font-size:0.75rem; color:#cbd5e1;">Zero real credentials, cards, or live network calls</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# LATEST TRANSACTION TELEMETRY CARD (Visible on all pages when triggered)
# ==============================================================================
if st.session_state.latest_analyzed_tx:
    tx = st.session_state.latest_analyzed_tx
    score = tx["anomaly_score"]
    risk = tx["risk_level"]
    status = tx["action_status"]

    border_color = "#ef4444" if risk == "HIGH" else ("#f59e0b" if risk == "MEDIUM" else "#10b981")

    with st.container():
        st.markdown(
            f"""
            <div style="background:#111827; border:1px solid #1f293d; border-left:6px solid {border_color}; border-radius:8px; padding:14px 18px; margin-bottom:1.2rem;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <span style="font-weight:700; color:{border_color}; font-size:1.1rem;">
                            {'🚨 HIGH RISK INTERCEPT' if risk == 'HIGH' else ('⚠️ SUSPICIOUS BEHAVIOR FLAGGED' if risk == 'MEDIUM' else '✅ TRANSACTION NORMAL')}
                        </span>
                        &nbsp; <code>{tx['transaction_id']}</code> &nbsp; <span style="font-size:0.8rem; color:#94a3b8;">({tx.get('bank_name', 'NexaBank')})</span>
                    </div>
                    <div>
                        <span class="{'badge-flagged' if risk == 'HIGH' else ('badge-suspicious' if risk == 'MEDIUM' else 'badge-normal')}">{status}</span>
                    </div>
                </div>
                <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap:12px; margin-top:10px; font-size:0.85rem;">
                    <div><span style="color:#94a3b8;">Account:</span> <strong>{tx.get('masked_account', 'NXB-****-8492')}</strong></div>
                    <div><span style="color:#94a3b8;">Amount:</span> <strong style="color:#f8fafc;">₹{tx['amount']:,.2f}</strong> ({tx['type']})</div>
                    <div><span style="color:#94a3b8;">Merchant:</span> {tx.get('merchant', 'CloudMart')}</div>
                    <div><span style="color:#94a3b8;">Consensus Score:</span> <strong style="color:{border_color};">{score:.4f}</strong></div>
                </div>
                <div style="display:grid; grid-template-columns: repeat(2, 1fr); gap:12px; margin-top:8px; font-size:0.82rem; border-top:1px solid #1f2937; padding-top:6px;">
                    <div>
                        <span style="color:#94a3b8;">Device Telemetry:</span> 
                        <span class="{'telemetry-mismatch' if tx.get('is_device_mismatch') else 'telemetry-val'}">
                            {tx.get('device', 'Registered Device')}
                        </span>
                    </div>
                    <div>
                        <span style="color:#94a3b8;">Location Telemetry:</span> 
                        <span class="{'telemetry-mismatch' if tx.get('is_location_mismatch') else 'telemetry-val'}">
                            Reg: {tx.get('registered_location', 'Mumbai')} ➔ Tx: {tx.get('tx_location', 'Mumbai')}
                        </span>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Multi-Model Consensus Cards & Mathematical Feature Explanation
        with st.expander("🔬 View Multi-Model Consensus & Feature-Level Explanation", expanded=(risk in ["MEDIUM", "HIGH"])):
            c_iso, c_lof, c_svm = st.columns(3)
            with c_iso:
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:10px; text-align:center;">
                        <div style="color:#94a3b8; font-size:0.75rem; text-transform:uppercase;">Isolation Forest (Primary)</div>
                        <div style="font-size:1.4rem; font-weight:700; color:#38bdf8;">{tx.get('iso_score', score):.4f}</div>
                        <div><span class="{'badge-flagged' if tx.get('iso_status') == 'FLAGGED' else 'badge-normal'}">{tx.get('iso_status', 'NORMAL')}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_lof:
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:10px; text-align:center;">
                        <div style="color:#94a3b8; font-size:0.75rem; text-transform:uppercase;">Local Outlier Factor (LOF)</div>
                        <div style="font-size:1.4rem; font-weight:700; color:#818cf8;">{tx.get('lof_score', score):.4f}</div>
                        <div><span class="{'badge-flagged' if tx.get('lof_status') == 'FLAGGED' else 'badge-normal'}">{tx.get('lof_status', 'NORMAL')}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_svm:
                st.markdown(
                    f"""
                    <div style="background:#0f172a; border:1px solid #1e293b; border-radius:6px; padding:10px; text-align:center;">
                        <div style="color:#94a3b8; font-size:0.75rem; text-transform:uppercase;">One-Class SVM</div>
                        <div style="font-size:1.4rem; font-weight:700; color:#34d399;">{tx.get('svm_score', score):.4f}</div>
                        <div><span class="{'badge-flagged' if tx.get('svm_status') == 'FLAGGED' else 'badge-normal'}">{tx.get('svm_status', 'NORMAL')}</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown("##### 📌 Why was this transaction evaluated with this score?")
            st.caption("Explanation derived strictly from system-engineered mathematical feature vectors:")
            reasons = tx.get("flag_reasons", [])
            for r in reasons:
                st.markdown(f"- {r}")

            st.markdown("##### 📐 Raw Mathematical Feature Vector:")
            st.json(tx.get("engineered_features", {}))

# Optional Visual Simulation Call Prompt (purely visual representation)
if st.session_state.demo_call_prompt:
    p_tx = st.session_state.demo_call_prompt
    with st.expander("📞 SIMULATED VERIFICATION CALL (Visual Demo Component Only — No Real Phone/Network Interaction)", expanded=True):
        st.markdown(
            f"""
            <div style="background:#1e1b4b; border:1px dashed #818cf8; border-radius:8px; padding:12px; font-size:0.85rem;">
                <div style="color:#a5b4fc; font-weight:700; margin-bottom:4px;">📲 INCOMING VERIFICATION DIALOGUE SIMULATION</div>
                <p style="margin:0; color:#e2e8f0;">
                    <em>Automated security prompt initiated for intercepted transaction:</em><br>
                    <strong>ID:</strong> {p_tx['transaction_id']} &nbsp;|&nbsp; <strong>Bank:</strong> {p_tx.get('bank_name', 'NexaBank')}<br>
                    <strong>Amount:</strong> ₹{p_tx['amount']:,.2f} &nbsp;|&nbsp; <strong>Merchant:</strong> {p_tx.get('merchant', 'Unknown')}<br>
                    <strong>Consensus Score:</strong> {p_tx['anomaly_score']:.4f} &nbsp;|&nbsp; <strong>Status:</strong> REQUIRES VERIFICATION
                </p>
                <div style="margin-top:6px; font-size:0.75rem; color:#94a3b8;">
                    *Notice: This dialog simulates how an institution's secondary authentication queue receives high-risk alerts. No actual telephony is triggered.*
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_sim1, c_sim2, _ = st.columns([1, 1, 3])
        with c_sim1:
            if st.button("✅ Authorize (Visual Only)", use_container_width=True):
                update_alert_status(p_tx["transaction_id"], "REVIEWED")
                st.session_state.demo_call_prompt = None
                st.success("Simulated transaction marked as verified.")
                st.rerun()
        with c_sim2:
            if st.button("❌ Reject / Block (Visual Only)", use_container_width=True):
                update_alert_status(p_tx["transaction_id"], "DISMISSED")
                st.session_state.demo_call_prompt = None
                st.info("Simulated transaction blocked.")
                st.rerun()


# ==============================================================================
# PAGE 1: OVERVIEW DASHBOARD
# ==============================================================================
def render_overview_dashboard():
    st.subheader("📊 Payment Traffic & Anomaly Overview")
    st.caption("Live operational telemetry across all simulated banking entities.")

    # Bank Filter for Dashboard
    col_bf, _ = st.columns([2, 3])
    with col_bf:
        bank_filter = st.selectbox(
            "Filter Overview by Banking Entity:",
            ["ALL"] + get_all_bank_names(),
            index=0,
        )

    stats = get_dashboard_statistics(bank_filter=bank_filter)

    # Dynamic KPI Metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Total Evaluated</div>
                <div class="metric-value">{stats['total_transactions']:,}</div>
                <div class="metric-sub">Processed Transactions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Normal Verified</div>
                <div class="metric-value" style="color:#34d399;">{stats['normal_count']:,}</div>
                <div class="metric-sub">Score &lt; 0.50 (Low Risk)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Suspicious</div>
                <div class="metric-value" style="color:#fbbf24;">{stats['suspicious_count']:,}</div>
                <div class="metric-sub">0.50 ≤ Score &lt; 0.75</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">High Risk Intercepts</div>
                <div class="metric-value" style="color:#f87171;">{stats['high_risk_count']:,}</div>
                <div class="metric-sub">Score ≥ 0.75 (Alert Created)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col5:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-title">Active Alerts</div>
                <div class="metric-value" style="color:#38bdf8;">{stats['active_alerts']:,}</div>
                <div class="metric-sub">Pending Review Queue</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    df_tx = get_recent_transactions(limit=150, bank_filter=bank_filter)

    if len(df_tx) > 0:
        c_left, c_right = st.columns([1, 1])

        with c_left:
            risk_counts = df_tx["risk_level"].value_counts().reset_index()
            risk_counts.columns = ["Risk Level", "Count"]
            color_map = {"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"}
            fig_pie = px.pie(
                risk_counts,
                names="Risk Level",
                values="Count",
                title="Risk Stratification Distribution",
                color="Risk Level",
                color_discrete_map=color_map,
                hole=0.45,
            )
            fig_pie.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, use_container_width=True)

        with c_right:
            fig_hist = px.histogram(
                df_tx,
                x="anomaly_score",
                nbins=25,
                color="risk_level",
                color_discrete_map=color_map,
                title="Anomaly Score Density Distribution [0.0 - 1.0]",
                labels={"anomaly_score": "Calibrated Anomaly Score", "count": "Transactions"},
            )
            fig_hist.add_vline(x=0.50, line_dash="dash", line_color="#f59e0b", annotation_text="Suspicion (0.50)")
            fig_hist.add_vline(x=0.75, line_dash="dash", line_color="#ef4444", annotation_text="High Risk (0.75)")
            fig_hist.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_hist, use_container_width=True)

        # Recent Live Transactions Feed Table
        st.markdown("#### 🕒 Live Simulated Transaction Feed")
        display_cols = [
            "timestamp", "transaction_id", "bank_name", "customer_name",
            "masked_account", "amount", "merchant", "anomaly_score",
            "iso_status", "lof_status", "svm_status", "risk_level", "action_status"
        ]
        available_display_cols = [c for c in display_cols if c in df_tx.columns]

        def highlight_feed(row):
            if row.get("risk_level") == "HIGH":
                return ["background-color: rgba(239, 68, 68, 0.2); color: #fca5a5;"] * len(row)
            elif row.get("risk_level") == "MEDIUM":
                return ["background-color: rgba(245, 158, 11, 0.15); color: #fde68a;"] * len(row)
            return [""] * len(row)

        styled_feed = df_tx[available_display_cols].head(12).style.apply(highlight_feed, axis=1).format({
            "amount": "₹{:,.2f}",
            "anomaly_score": "{:.4f}",
        })
        st.dataframe(styled_feed, use_container_width=True)
    else:
        st.info("No transaction telemetry recorded yet. Use the simulation buttons in the sidebar.")


# ==============================================================================
# PAGE 2: LIVE TRANSACTION MONITOR
# ==============================================================================
def render_live_monitor():
    st.subheader("⚡ Live Banking Stream Monitor")
    st.caption("Continuous streaming of simulated transactions evaluated simultaneously across all three ML models.")

    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([1, 1, 2])
    with col_ctrl1:
        stream_active = st.toggle("Enable Live Stream Feed", value=st.session_state.live_sim_running)
        st.session_state.live_sim_running = stream_active
    with col_ctrl2:
        speed = st.slider("Stream Interval (seconds)", min_value=1.0, max_value=4.0, value=2.0, step=0.5)

    stream_placeholder = st.empty()

    if st.session_state.live_sim_running and pipeline:
        banks = get_all_bank_names()
        rand_bank = np.random.choice(banks)
        custs = get_bank_customers(rand_bank)
        rand_cust = np.random.choice(custs)["id"]
        # 20% probability of suspicious transaction for lively demo
        mode = "suspicious" if np.random.random() < 0.20 else "normal"
        record = simulate_banking_transaction(rand_bank, rand_cust, mode=mode, pipeline=pipeline)
        log_transaction(record)
        st.session_state.latest_analyzed_tx = record
        if record["risk_level"] == "HIGH":
            st.session_state.demo_call_prompt = record

    df_live = get_recent_transactions(limit=30)
    with stream_placeholder.container():
        if len(df_live) > 0:
            st.markdown(f"**Streaming Feed ({len(df_live)} latest transactions)**")
            cols_show = [
                "timestamp", "transaction_id", "bank_name", "customer_name",
                "amount", "merchant", "device", "registered_location", "tx_location",
                "iso_status", "lof_status", "svm_status", "anomaly_score", "risk_level"
            ]
            cols_exist = [c for c in cols_show if c in df_live.columns]

            def highlight_row(row):
                if row.get("risk_level") == "HIGH":
                    return ["background-color: rgba(239, 68, 68, 0.25); color: #fca5a5; font-weight: bold;"] * len(row)
                elif row.get("risk_level") == "MEDIUM":
                    return ["background-color: rgba(245, 158, 11, 0.15); color: #fde68a;"] * len(row)
                return [""] * len(row)

            styled = df_live[cols_exist].style.apply(highlight_row, axis=1).format({
                "amount": "₹{:,.2f}",
                "anomaly_score": "{:.4f}",
            })
            st.dataframe(styled, use_container_width=True)
        else:
            st.info("No stream data yet. Toggle the switch above to start streaming.")

    if st.session_state.live_sim_running:
        time.sleep(speed)
        st.rerun()


# ==============================================================================
# PAGE 3: CHECK TRANSACTION
# ==============================================================================
def render_check_transaction():
    st.subheader("🔍 Single Transaction Inspection")
    st.caption("Inspect and evaluate transaction feature vectors through the identical production inference pipeline.")

    col_form, col_preset = st.columns([2, 1])

    with col_preset:
        st.markdown("#### Load Preset Templates")
        if st.button("📋 Load Normal Retail Preset"):
            st.session_state["form_type"] = "PAYMENT"
            st.session_state["form_amount"] = 850.0
            st.session_state["form_old_orig"] = 25000.0
            st.session_state["form_new_orig"] = 24150.0
            st.session_state["form_old_dest"] = 0.0
            st.session_state["form_new_dest"] = 0.0
            st.session_state["form_freq"] = 1
            st.session_state["form_step"] = 14
            st.rerun()

        if st.button("🚨 Load High-Risk Drain Preset"):
            st.session_state["form_type"] = "PAYMENT"
            st.session_state["form_amount"] = 85000.0
            st.session_state["form_old_orig"] = 85000.0
            st.session_state["form_new_orig"] = 0.0
            st.session_state["form_old_dest"] = 0.0
            st.session_state["form_new_dest"] = 0.0
            st.session_state["form_freq"] = 8
            st.session_state["form_step"] = 3
            st.rerun()

    with col_form:
        with st.form("check_transaction_form"):
            st.markdown("#### Transaction Parameters")
            c1, c2 = st.columns(2)
            with c1:
                tx_type = st.selectbox(
                    "Transaction Type (Rail)",
                    ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"],
                    index=["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"].index(st.session_state.get("form_type", "PAYMENT")),
                )
                amount = st.number_input(
                    "Transaction Amount (₹)",
                    min_value=1.0,
                    max_value=10000000.0,
                    value=float(st.session_state.get("form_amount", 1250.0)),
                    step=100.0,
                )
                step_hour = st.slider(
                    "Time of Execution (Hour 0-23)",
                    min_value=0,
                    max_value=23,
                    value=int(st.session_state.get("form_step", 14)),
                )
                freq = st.number_input(
                    "Originator Frequency (Recent Count)",
                    min_value=1,
                    max_value=50,
                    value=int(st.session_state.get("form_freq", 1)),
                )

            with c2:
                old_orig = st.number_input(
                    "Sender Old Balance (₹)",
                    min_value=0.0,
                    max_value=10000000.0,
                    value=float(st.session_state.get("form_old_orig", 30000.0)),
                    step=500.0,
                )
                new_orig = st.number_input(
                    "Sender New Balance (₹)",
                    min_value=0.0,
                    max_value=10000000.0,
                    value=float(st.session_state.get("form_new_orig", 28750.0)),
                    step=500.0,
                )
                old_dest = st.number_input(
                    "Recipient Old Balance (₹)",
                    min_value=0.0,
                    max_value=10000000.0,
                    value=float(st.session_state.get("form_old_dest", 0.0)),
                    step=500.0,
                )
                new_dest = st.number_input(
                    "Recipient New Balance (₹)",
                    min_value=0.0,
                    max_value=10000000.0,
                    value=float(st.session_state.get("form_new_dest", 0.0)),
                    step=500.0,
                )

            submitted = st.form_submit_button("🚀 Evaluate Transaction", use_container_width=True)

    if submitted and pipeline:
        payload = {
            "type": tx_type,
            "amount": amount,
            "step": step_hour,
            "oldbalanceOrg": old_orig,
            "newbalanceOrig": new_orig,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "orig_tx_frequency": freq,
        }
        res = pipeline.predict_single_transaction(payload)
        log_transaction(res)

        st.markdown("---")
        st.markdown("### 📊 Model Evaluation Results")

        r_col1, r_col2, r_col3 = st.columns(3)
        with r_col1:
            st.metric("Calibrated Anomaly Score", f"{res['anomaly_score']:.4f}")
        with r_col2:
            st.metric("Risk Level", res["risk_level"])
        with r_col3:
            st.metric("Action Recommendation", res["action_status"])

        st.markdown(
            f"""
            <div style="background:#111827; border:1px solid #1f2937; padding:16px; border-radius:8px; margin-top:12px;">
                <strong>Analyst Operational Recommendation:</strong><br>
                <span style="color:#94a3b8;">{res['recommendation']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        with st.expander("🔬 View Engineered Behavioral Feature Vector"):
            st.json(res["engineered_features"])


# ==============================================================================
# PAGE 4: ALERT CENTER
# ==============================================================================
def render_alert_center():
    st.subheader("🚨 Anomaly Alert Center")
    st.caption("Manage intercepted high-risk transactions requiring analyst verification.")

    col_flt, col_bflt, col_cnt = st.columns([2, 2, 1])
    with col_flt:
        status_filter = st.selectbox("Filter Alerts by Status:", ["NEW", "REVIEWED", "DISMISSED", "ALL"], index=0)
    with col_bflt:
        bank_filter = st.selectbox("Filter Alerts by Bank:", ["ALL"] + get_all_bank_names(), index=0)

    alerts_df = get_alerts(status_filter=status_filter, bank_filter=bank_filter)

    with col_cnt:
        st.metric("Alerts in View", len(alerts_df))

    if len(alerts_df) > 0:
        for idx, row in alerts_df.iterrows():
            tx_id = row["transaction_id"]
            with st.container():
                st.markdown(
                    f"""
                    <div style="background:#111827; border:1px solid #374151; border-left:6px solid #ef4444; border-radius:8px; padding:12px 18px; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <span style="font-weight:700; color:#f87171; font-size:1.05rem;">ALERT: {tx_id}</span>
                                &nbsp; <span class="badge-flagged">{row['alert_status']}</span>
                                &nbsp; <span style="font-size:0.85rem; color:#38bdf8;">[{row.get('bank_name', 'NexaBank')}]</span>
                                <div style="color:#cbd5e1; font-size:0.85rem; margin-top:4px;">
                                    Account: <strong>{row.get('masked_account', 'NXB-****-8492')}</strong> | 
                                    Amount: <strong>₹{row['amount']:,.2f}</strong> | Type: <strong>{row['type']}</strong> | 
                                    Score: <strong>{row['anomaly_score']:.4f}</strong>
                                </div>
                                <div style="color:#94a3b8; font-size:0.8rem; margin-top:3px;">
                                    Device: {row.get('device', 'Registered Device')} | Location: {row.get('tx_location', 'Mumbai')}
                                </div>
                                <div style="color:#fca5a5; font-size:0.8rem; margin-top:3px;">
                                    Reason: {row.get('flag_reason', row['recommendation'])}
                                </div>
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                b_col1, b_col2, b_col3, _ = st.columns([1, 1, 1, 3])
                with b_col1:
                    if st.button("Mark Reviewed", key=f"rev_{tx_id}"):
                        update_alert_status(tx_id, "REVIEWED")
                        st.success(f"Alert {tx_id} marked as REVIEWED.")
                        st.rerun()
                with b_col2:
                    if st.button("Dismiss", key=f"dsm_{tx_id}"):
                        update_alert_status(tx_id, "DISMISSED")
                        st.info(f"Alert {tx_id} marked as DISMISSED.")
                        st.rerun()
                with b_col3:
                    if st.button("Re-Open (New)", key=f"new_{tx_id}"):
                        update_alert_status(tx_id, "NEW")
                        st.rerun()
    else:
        st.success("No active alerts matching the selected filter.")


# ==============================================================================
# PAGE 5: ANALYTICS
# ==============================================================================
def render_analytics():
    st.subheader("📈 Multi-Dimensional Anomaly Analytics")
    st.caption("Interactive telemetry charts with dynamic time and threshold filters.")

    df_all = get_recent_transactions(limit=500)
    if len(df_all) == 0:
        st.info("Insufficient transaction data for analytics. Run the Live Monitor or add demo transactions.")
        return

    # Filter Bar
    c_f1, c_f2 = st.columns(2)
    with c_f1:
        types_selected = st.multiselect(
            "Filter Transaction Rails:",
            options=df_all["type"].unique().tolist(),
            default=df_all["type"].unique().tolist(),
        )
    with c_f2:
        score_thresh = st.slider("Anomaly Score Minimum Filter:", min_value=0.0, max_value=1.0, value=0.0, step=0.05)

    filtered = df_all[(df_all["type"].isin(types_selected)) & (df_all["anomaly_score"] >= score_thresh)]

    st.markdown(f"**Displaying {len(filtered)} transactions after filtering**")

    # Time series of transaction score
    fig_time = px.line(
        filtered.sort_values("created_at"),
        x="timestamp",
        y="anomaly_score",
        color="risk_level",
        markers=True,
        title="Chronological Anomaly Score Trajectory",
        labels={"anomaly_score": "Calibrated Anomaly Score", "timestamp": "Timestamp"},
        color_discrete_map={"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
    )
    fig_time.add_hline(y=0.50, line_dash="dash", line_color="#f59e0b")
    fig_time.add_hline(y=0.75, line_dash="dash", line_color="#ef4444")
    fig_time.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_time, use_container_width=True)

    c_g1, c_g2 = st.columns(2)
    with c_g1:
        fig_box = px.box(
            filtered,
            x="risk_level",
            y="amount",
            color="risk_level",
            title="Transaction Amount Dispersion by Risk Stratification",
            color_discrete_map={"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
            points="all",
        )
        fig_box.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_box, use_container_width=True)

    with c_g2:
        fig_hour = px.histogram(
            filtered,
            x="step",
            color="risk_level",
            title="Temporal Execution Distribution (Time Step)",
            color_discrete_map={"LOW": "#10b981", "MEDIUM": "#f59e0b", "HIGH": "#ef4444"},
        )
        fig_hour.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_hour, use_container_width=True)


# ==============================================================================
# PAGE 6: BATCH ANALYSIS
# ==============================================================================
def render_batch_analysis():
    st.subheader("📁 Batch File Anomaly Analysis")
    st.caption("Upload a transaction CSV to run the full anomaly detection pipeline. Original files are never modified.")

    uploaded_file = st.file_uploader("Upload Transaction CSV", type=["csv"])

    col_btn_sample, _ = st.columns([1, 2])
    with col_btn_sample:
        if st.button("📥 Use Sample Benchmark File"):
            sample_path = os.path.join(RAW_DATA_DIR, "synthetic_paysim.csv")
            if os.path.exists(sample_path):
                st.session_state["batch_sample_df"] = pd.read_csv(sample_path).head(150)
                st.success("Loaded 150 benchmark transactions.")

    target_df = None
    if uploaded_file is not None:
        try:
            target_df = pd.read_csv(uploaded_file)
            st.success(f"Uploaded CSV with {len(target_df)} rows and {len(target_df.columns)} columns.")
        except Exception as e:
            st.error(f"Error reading uploaded CSV: {e}")
    elif "batch_sample_df" in st.session_state:
        target_df = st.session_state["batch_sample_df"]

    if target_df is not None and pipeline:
        st.markdown("#### Input Data Preview (First 5 Rows)")
        st.dataframe(target_df.head(5), use_container_width=True)

        if st.button("🚀 Run Batch Model Scoring", use_container_width=True):
            with st.spinner("Executing feature engineering & anomaly scoring on batch..."):
                scored_df = pipeline.predict_batch(target_df)

            st.success("Batch scoring completed successfully!")

            b_c1, b_c2, b_c3 = st.columns(3)
            with b_c1:
                st.metric("Total Rows Evaluated", len(scored_df))
            with b_c2:
                high_count = (scored_df["risk_level"] == "HIGH").sum()
                st.metric("High-Risk Outliers Flagged", int(high_count))
            with b_c3:
                susp_count = (scored_df["risk_level"] == "MEDIUM").sum()
                st.metric("Suspicious Outliers Flagged", int(susp_count))

            st.markdown("#### Scored Batch Results")
            cols_preview = [c for c in ["transaction_id", "type", "amount", "anomaly_score", "risk_level", "action_status"] if c in scored_df.columns]
            st.dataframe(scored_df[cols_preview].head(25), use_container_width=True)

            csv_buf = io.StringIO()
            scored_df.to_csv(csv_buf, index=False)
            st.download_button(
                label="⬇️ Download Enriched Results CSV",
                data=csv_buf.getvalue(),
                file_name="scored_transaction_anomalies.csv",
                mime="text/csv",
            )


# ==============================================================================
# PAGE 7: MODEL PERFORMANCE
# ==============================================================================
def render_model_performance():
    st.subheader("🧠 Model Evaluation & Academic Comparison")
    st.caption("Rigorous comparative performance metrics evaluated on ground-truth benchmark labels.")

    eval_path = os.path.join(MODELS_DIR, "evaluation_results.joblib")
    if not os.path.exists(eval_path):
        st.warning("Evaluation results file not found. Run Phase 5 (python -m src.evaluation).")
        return

    eval_results = joblib.load(eval_path)

    # Comparative Metric Table
    st.markdown("#### 🏆 Benchmark Metrics Comparison")
    metrics_summary = []
    for model_name, m in eval_results.items():
        metrics_summary.append({
            "Model Name": model_name,
            "ROC-AUC": m["roc_auc"],
            "PR-AUC": m["pr_auc"],
            "F1-Score": m["f1_score"],
            "Precision": m["precision"],
            "Recall": m["recall"],
            "True Positives": m["confusion_matrix"]["tp"],
            "False Positives": m["confusion_matrix"]["fp"],
        })

    summary_df = pd.DataFrame(metrics_summary)
    st.dataframe(summary_df.style.highlight_max(subset=["ROC-AUC", "PR-AUC", "F1-Score"], color="#1e3a5f"), use_container_width=True)

    # ROC Curves & PR Curves
    col_roc, col_pr = st.columns(2)
    with col_roc:
        fig_roc = go.Figure()
        for model_name, m in eval_results.items():
            fig_roc.add_trace(go.Scatter(
                x=m["roc_curve"]["fpr"],
                y=m["roc_curve"]["tpr"],
                mode="lines",
                name=f"{model_name} (AUC={m['roc_auc']:.3f})",
            ))
        fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color="gray"), name="Random Guess"))
        fig_roc.update_layout(
            title="Receiver Operating Characteristic (ROC) Curves",
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with col_pr:
        fig_pr = go.Figure()
        for model_name, m in eval_results.items():
            fig_pr.add_trace(go.Scatter(
                x=m["pr_curve"]["recall"],
                y=m["pr_curve"]["precision"],
                mode="lines",
                name=f"{model_name} (PR-AUC={m['pr_auc']:.3f})",
            ))
        fig_pr.update_layout(
            title="Precision-Recall (PR) Curves",
            xaxis_title="Recall",
            yaxis_title="Precision",
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_pr, use_container_width=True)

    # Confusion Matrix Heatmaps
    st.markdown("#### 🔲 Confusion Matrix Breakdown")
    c_m1, c_m2, c_m3 = st.columns(3)
    for col, (model_name, m) in zip([c_m1, c_m2, c_m3], eval_results.items()):
        cm = m["confusion_matrix"]
        z_vals = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            z_vals,
            text_auto=True,
            x=["Predicted Normal", "Predicted Anomaly"],
            y=["Actual Normal", "Actual Anomaly"],
            title=f"{model_name}",
            color_continuous_scale="Blues",
        )
        fig_cm.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        with col:
            st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown(
        """
        <div style="background:#111827; border:1px solid #374151; border-left:6px solid #38bdf8; padding:14px 18px; border-radius:8px; margin-top:1.5rem;">
            <strong style="color:#38bdf8;">Academic Principle: Anomaly Detection ≠ Direct Fraud Classification</strong>
            <p style="margin:6px 0 0 0; color:#94a3b8; font-size:0.85rem; line-height:1.5;">
                In real-world payment networks, illicit fraud is a dynamic, adversarial target with severe class imbalance. 
                Unsupervised anomaly detectors evaluate purely statistical and structural deviation from nominal transaction distributions. 
                Consequently, anomalous flags represent behavioral hypotheses requiring human analyst verification or step-up multi-factor 
                authentication, never irreversible automated condemnation.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==============================================================================
# PAGE 8: ABOUT PROJECT
# ==============================================================================
def render_about_project():
    st.subheader("ℹ️ About the Academic Prototype")

    st.markdown(
        """
        ### AI-Based Digital Payment Fraud Detection Using Anomaly Detection Models
        
        **Technology Stack:**
        - **Language & Frameworks:** Python 3.10+, Pandas, NumPy, Scikit-learn, Joblib
        - **Simulated Banking Layer:** NexaBank, Finora Bank, SecureWave Bank
        - **Dashboard & Visualization:** Streamlit, Plotly Express & Graph Objects
        - **Persistence:** SQLite3 Transaction & Alert Ledger (`data/transactions.db`)
        - **Operating System:** Local Windows 11 / VS Code Environment
        
        ---
        
        #### Core Pipeline Architecture:
        1. **Simulated Payment Ingestion:** Canonical PaySim-compliant schema (`step`, `type`, `amount`, balances).
        2. **Domain-Informed Feature Engineering:** Computes debit change, credit change, accounting discrepancies, draining ratios, and velocity deviations.
        3. **Robust Preprocessing:** Categorical One-Hot Encoding + RobustScaler fitted strictly on training data without target leakage.
        4. **Unsupervised Anomaly Model:** Isolation Forest (Primary), Local Outlier Factor (Novelty), and One-Class SVM.
        5. **Calibrated Anomaly Scoring:** Continuous piecewise mapping of raw decision functions strictly to $[0.0, 1.0]$.
        6. **Risk Stratification & Operations:**
           - **LOW Risk** ($< 0.50$): Auto-approve nominal traffic.
           - **MEDIUM Risk** ($0.50 - 0.75$): Passive analyst queue inspection.
           - **HIGH Risk** ($\ge 0.75$): Immediate intercept, active alert generation, and secondary authentication trigger.
        
        ---
        
        #### Academic Ethics & Safety Compliance:
        - **Zero Target Leakage:** Ground-truth label `isFraud` is withheld from model training and used purely for post-hoc evaluation.
        - **No Sensitive Financial PII:** Never solicits or touches payment cards, CVVs, bank credentials, UPI PINs, or live bank APIs.
        - **Explainable Anomaly Scores:** Explicitly documented as statistical suspicion rather than deterministic fraud assertions.
        """
    )


# Route to selected page
if st.session_state.selected_page == "📊 Overview Dashboard":
    render_overview_dashboard()
elif st.session_state.selected_page == "⚡ Live Transaction Monitor":
    render_live_monitor()
elif st.session_state.selected_page == "🔍 Check Transaction":
    render_check_transaction()
elif st.session_state.selected_page == "🚨 Alert Center":
    render_alert_center()
elif st.session_state.selected_page == "📈 Analytics":
    render_analytics()
elif st.session_state.selected_page == "📁 Batch Analysis":
    render_batch_analysis()
elif st.session_state.selected_page == "🧠 Model Performance":
    render_model_performance()
elif st.session_state.selected_page == "ℹ️ About Project":
    render_about_project()
