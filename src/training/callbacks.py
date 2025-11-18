"""
Custom callbacks for training monitoring.
"""

from tensorflow import keras
import numpy as np
from ..utils.logger import get_logger

logger = get_logger(__name__)


class MetricsLogger(keras.callbacks.Callback):
    """Custom callback to log metrics during training."""
    
    def on_epoch_end(self, epoch, logs=None):
        """Log metrics at the end of each epoch."""
        logs = logs or {}
        
        metrics_str = " - ".join([f"{k}: {v:.4f}" for k, v in logs.items()])
        logger.info(f"Epoch {epoch + 1} - {metrics_str}")


class ThresholdStopping(keras.callbacks.Callback):
    """Stop training when a metric reaches a threshold."""
    
    def __init__(self, monitor='val_accuracy', threshold=0.99):
        super().__init__()
        self.monitor = monitor
        self.threshold = threshold
        
    def on_epoch_end(self, epoch, logs=None):
        """Check if threshold is reached."""
        logs = logs or {}
        current = logs.get(self.monitor)
        
        if current is not None and current >= self.threshold:
            logger.info(f"\nReached {self.monitor} threshold of {self.threshold}")
            logger.info(f"Stopping training at epoch {epoch + 1}")
            self.model.stop_training = True
