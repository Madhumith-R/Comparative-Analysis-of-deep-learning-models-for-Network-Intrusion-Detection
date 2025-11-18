"""
Main script for training threat detection models on CIC-IDS 2017 dataset.
"""

import sys
import argparse
import numpy as np
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.data.data_loader import CICIDSDataLoader
from src.data.preprocessor import DataPreprocessor
from src.models.dnn_model import DNNModel
from src.models.cnn_model import CNNModel
from src.models.lstm_model import LSTMModel
from src.training.trainer import ModelTrainer
from src.evaluation.metrics import evaluate_model, save_evaluation_results
from src.evaluation.visualizer import (
    plot_confusion_matrix, plot_training_history, 
    plot_roc_curve, plot_class_distribution
)
from src.utils.config import RAW_DATA_DIR, RESULTS_DIR, BINARY_MODE
from src.utils.logger import get_logger

logger = get_logger(__name__)


def main(model_type: str = 'dnn', apply_smote: bool = False):
    """
    Main training pipeline.
    
    Args:
        model_type: Type of model to train ('dnn', 'cnn', 'lstm', 'autoencoder')
        apply_smote: Whether to apply SMOTE for balancing
    """
    logger.info("="*70)
    logger.info("NETWORK THREAT DETECTION - TRAINING PIPELINE")
    logger.info("="*70)
    logger.info(f"Model Type: {model_type.upper()}")
    logger.info(f"Binary Mode: {BINARY_MODE}")
    logger.info(f"Apply SMOTE: {apply_smote}")
    logger.info("="*70)
    
    # Step 1: Load data
    logger.info("\n[STEP 1/6] Loading CIC-IDS 2017 dataset...")
    loader = CICIDSDataLoader(str(RAW_DATA_DIR))
    df = loader.load_all_data()
    
    # Show class distribution
    loader.get_class_distribution(df)
    
    # Step 2: Preprocess data
    logger.info("\n[STEP 2/6] Preprocessing data...")
    preprocessor = DataPreprocessor()
    X_train, X_val, X_test, y_train, y_val, y_test = preprocessor.preprocess(
        df, apply_smote=apply_smote, save=True
    )
    
    logger.info(f"Training set shape: {X_train.shape}")
    logger.info(f"Validation set shape: {X_val.shape}")
    logger.info(f"Test set shape: {X_test.shape}")
    
    # Determine number of classes
    num_classes = len(np.unique(y_train))
    logger.info(f"Number of classes: {num_classes}")
    
    # Step 3: Build model
    logger.info(f"\n[STEP 3/6] Building {model_type.upper()} model...")
    
    if model_type == 'dnn':
        model_builder = DNNModel(input_dim=X_train.shape[1], num_classes=num_classes)
        model = model_builder.build_model()
        
    elif model_type == 'cnn':
        # Reshape data for CNN
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        model_builder = CNNModel(input_dim=X_train.shape[1], num_classes=num_classes)
        model = model_builder.build_model()
        
    elif model_type == 'lstm':
        # Reshape data for LSTM
        X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
        X_val = X_val.reshape(X_val.shape[0], X_val.shape[1], 1)
        X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)
        
        model_builder = LSTMModel(input_dim=X_train.shape[1], num_classes=num_classes)
        model = model_builder.build_model()
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model_builder.summary()
    
    # Step 4: Train model
    logger.info(f"\n[STEP 4/6] Training {model_type.upper()} model...")
    trainer = ModelTrainer(model, model_name=model_type)
    history = trainer.train(X_train, y_train, X_val, y_val)
    
    # Plot training history
    save_path = RESULTS_DIR / model_type / 'training_history.png'
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plot_training_history(history, save_path=save_path)
    
    # Step 5: Evaluate model
    logger.info(f"\n[STEP 5/6] Evaluating {model_type.upper()} model...")
    
    # Load best model
    trainer.load_best_model()
    
    # Get class names
    if hasattr(preprocessor.label_encoder, 'classes_'):
        class_names = preprocessor.label_encoder.classes_.tolist()
    else:
        class_names = ['Benign', 'Attack'] if BINARY_MODE else None
    
    # Evaluate
    results = evaluate_model(model, X_test, y_test, class_names=class_names)
    save_evaluation_results(results, model_type)
    
    # Predictions
    y_pred_proba = model.predict(X_test)
    if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
        y_pred = np.argmax(y_pred_proba, axis=1)
    else:
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        y_pred_proba = y_pred_proba.flatten()
    y_test_for_viz = y_test
    
    # Step 6: Generate visualizations
    logger.info(f"\n[STEP 6/6] Generating visualizations...")
    
    # Confusion matrix
    cm_path = RESULTS_DIR / model_type / 'confusion_matrix.png'
    plot_confusion_matrix(y_test_for_viz, y_pred, class_names=class_names, save_path=cm_path)
    
    # ROC curve (for binary classification)
    if num_classes == 2:
        roc_path = RESULTS_DIR / model_type / 'roc_curve.png'
        plot_roc_curve(y_test_for_viz, y_pred_proba, save_path=roc_path)
    
    # Class distribution
    dist_path = RESULTS_DIR / model_type / 'test_distribution.png'
    plot_class_distribution(y_test_for_viz, class_names=class_names, save_path=dist_path)
    
    logger.info("\n" + "="*70)
    logger.info("TRAINING PIPELINE COMPLETED SUCCESSFULLY!")
    logger.info("="*70)
    logger.info(f"Results saved to: {RESULTS_DIR / model_type}")
    logger.info("="*70)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train threat detection models')
    parser.add_argument(
        '--model', 
        type=str, 
        default='dnn',
        choices=['dnn', 'cnn', 'lstm'],
        help='Model type to train'
    )
    parser.add_argument(
        '--smote',
        action='store_true',
        help='Apply SMOTE for class balancing'
    )
    
    args = parser.parse_args()
    
    try:
        main(model_type=args.model, apply_smote=args.smote)
    except Exception as e:
        logger.error(f"Training failed: {str(e)}", exc_info=True)
        sys.exit(1)
