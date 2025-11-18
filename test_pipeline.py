"""
Quick test script to verify the complete pipeline works with a small sample.
"""

import sys
import numpy as np
from pathlib import Path

sys.path.append(str(Path(__file__).parent))

from src.data.data_loader import CICIDSDataLoader
from src.data.preprocessor import DataPreprocessor
from src.models.dnn_model import DNNModel
from src.utils.config import RAW_DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main():
    """Test the pipeline with a small sample."""
    logger.info("="*70)
    logger.info("QUICK PIPELINE TEST")
    logger.info("="*70)
    
    # Load small sample
    logger.info("\n[1/4] Loading sample data...")
    loader = CICIDSDataLoader(str(RAW_DATA_DIR))
    
    # Load only first file for quick test
    csv_files = list(loader.data_dir.glob('*.csv'))
    logger.info(f"Found {len(csv_files)} files. Loading first file for test...")
    
    import pandas as pd
    df = pd.read_csv(csv_files[0], nrows=10000)  # Only 10k rows for quick test
    logger.info(f"Loaded {len(df)} samples")
    
    # Preprocess
    logger.info("\n[2/4] Preprocessing...")
    preprocessor = DataPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess(
        df, apply_smote=False, save=False
    )
    
    logger.info(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    
    # Build model
    logger.info("\n[3/4] Building DNN model...")
    num_classes = len(np.unique(y_train))
    model_builder = DNNModel(
        input_dim=X_train.shape[1], 
        num_classes=num_classes,
        hidden_layers=[64, 32]  # Smaller for quick test
    )
    model = model_builder.build_model()
    logger.info(f"Model parameters: {model.count_params():,}")
    
    # Quick train
    logger.info("\n[4/4] Training for 2 epochs (quick test)...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=2,
        batch_size=64,
        verbose=1
    )
    
    # Test prediction
    logger.info("\nTesting prediction...")
    predictions = model.predict(X_test[:10])
    logger.info(f"Prediction shape: {predictions.shape}")
    
    logger.info("\n" + "="*70)
    logger.info("✓ PIPELINE TEST SUCCESSFUL!")
    logger.info("="*70)
    logger.info("\nYou can now run full training with:")
    logger.info("  python train.py --model dnn")
    logger.info("="*70)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Test failed: {str(e)}", exc_info=True)
        sys.exit(1)
