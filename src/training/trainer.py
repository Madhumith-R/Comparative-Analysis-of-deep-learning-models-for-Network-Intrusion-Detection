"""
Model trainer with callbacks and checkpointing.
"""

import numpy as np
from tensorflow import keras
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, ReduceLROnPlateau, 
    TensorBoard, CSVLogger
)
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional
import json

from ..utils.config import MODELS_DIR, RESULTS_DIR, BATCH_SIZE, EPOCHS, EARLY_STOPPING_PATIENCE
from ..utils.logger import get_logger

logger = get_logger(__name__)


class ModelTrainer:
    """Train deep learning models with callbacks and monitoring."""
    
    def __init__(self, model: keras.Model, model_name: str):
        """
        Initialize trainer.
        
        Args:
            model: Keras model to train
            model_name: Name for saving model and logs
        """
        self.model = model
        self.model_name = model_name
        self.history = None
        
        # Create directories
        self.model_dir = MODELS_DIR / model_name
        self.log_dir = RESULTS_DIR / 'logs' / model_name
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Trainer initialized for model: {model_name}")
        
    def get_callbacks(self, monitor: str = 'val_loss') -> list:
        """
        Create training callbacks.
        
        Args:
            monitor: Metric to monitor for callbacks
            
        Returns:
            List of Keras callbacks
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        callbacks = [
            # Early stopping
            EarlyStopping(
                monitor=monitor,
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Model checkpoint
            ModelCheckpoint(
                filepath=str(self.model_dir / f'{self.model_name}_best.h5'),
                monitor=monitor,
                save_best_only=True,
                verbose=1
            ),
            
            # Reduce learning rate on plateau
            ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            
            # TensorBoard logging
            TensorBoard(
                log_dir=str(self.log_dir / timestamp),
                histogram_freq=1,
                write_graph=True
            ),
            
            # CSV logger
            CSVLogger(
                filename=str(self.log_dir / f'training_{timestamp}.csv'),
                separator=',',
                append=False
            )
        ]
        
        return callbacks
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        class_weight: Optional[Dict] = None,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            epochs: Number of training epochs
            batch_size: Batch size
            class_weight: Optional class weights for imbalanced data
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        logger.info(f"Starting training for {epochs} epochs...")
        logger.info(f"Training samples: {len(X_train)}, Validation samples: {len(X_val)}")
        
        # Get callbacks
        callbacks = self.get_callbacks()
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=verbose
        )
        
        logger.info("Training completed!")
        
        # Save final model
        final_model_path = self.model_dir / f'{self.model_name}_final.h5'
        self.model.save(final_model_path)
        logger.info(f"Final model saved to {final_model_path}")
        
        # Save training history
        self.save_history()
        
        return self.history
    
    def save_history(self):
        """Save training history to JSON."""
        if self.history is None:
            logger.warning("No training history to save")
            return
        
        history_path = self.log_dir / 'history.json'
        
        # Convert history to serializable format
        history_dict = {
            key: [float(val) for val in values]
            for key, values in self.history.history.items()
        }
        
        with open(history_path, 'w') as f:
            json.dump(history_dict, f, indent=4)
        
        logger.info(f"Training history saved to {history_path}")
    
    def load_best_model(self):
        """Load the best saved model."""
        best_model_path = self.model_dir / f'{self.model_name}_best.h5'
        
        if not best_model_path.exists():
            logger.warning(f"Best model not found at {best_model_path}")
            return
        
        self.model = keras.models.load_model(best_model_path)
        logger.info(f"Best model loaded from {best_model_path}")
        
        return self.model
