"""
Configuration management for the threat detection system.
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
SPLITS_DIR = DATA_DIR / 'splits'
MODELS_DIR = PROJECT_ROOT / 'models'
RESULTS_DIR = PROJECT_ROOT / 'results'

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, SPLITS_DIR, MODELS_DIR, RESULTS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Data configuration
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15

# Model configuration
BATCH_SIZE = 128
EPOCHS = 5 
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 10

# Feature configuration
FEATURE_SELECTION_THRESHOLD = 0.01  # Variance threshold
CORRELATION_THRESHOLD = 0.95  # For removing highly correlated features

# Class labels for CIC-IDS 2017 (actual labels from dataset)
CLASS_LABELS = [
    'BENIGN',
    'FTP-Patator',
    'SSH-Patator',
    'DoS slowloris',
    'DoS Slowhttptest',
    'DoS Hulk',
    'DoS GoldenEye',
    'Heartbleed',
    'Web Attack - Brute Force',  # Note: special character encoding issue
    'Web Attack - XSS',
    'Web Attack - Sql Injection',
    'Infiltration',
    'Bot',
    'PortScan',
    'DDoS'
]

# Dataset statistics (from analysis)
TOTAL_SAMPLES = 2_830_743
TOTAL_CLASSES = 15
# Severe class imbalance: BENIGN (80.3%) vs Heartbleed (0.001%)
IMBALANCE_RATIO = 206645  # Largest to smallest class ratio

# Binary classification (Benign vs Attack)
BINARY_MODE = False  # Set to True for binary classification

# GPU configuration
USE_GPU = True
GPU_MEMORY_LIMIT = 4096  # MB

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
