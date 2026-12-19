"""
AI-BASED DIGITAL PAYMENT FRAUD DETECTION USING ANOMALY DETECTION MODELS
Module: src/config.py
Description: Centralized path configuration and environment setup.
Guarantees robust path resolution across Windows environments, VS Code workspaces,
and Streamlit runners regardless of working directory.
"""

import os
import sys

# Directory containing this file (src/)
SRC_DIR = os.path.dirname(os.path.abspath(__file__))

# Project root: parent of src/ (digital-payment-fraud-detection/)
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))

# Ensure project root is always in sys.path
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Canonical project directories
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DB_PATH = os.path.join(DATA_DIR, "transactions.db")
APP_DIR = os.path.join(PROJECT_ROOT, "app")
UTILS_DIR = os.path.join(PROJECT_ROOT, "utils")

# Ensure required directories exist
for path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    os.makedirs(path, exist_ok=True)
