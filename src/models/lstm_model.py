"""
LSTM (Long Short-Term Memory) model for threat detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from ..utils.logger import get_logger

logger = get_logger(__name__)


class LSTMModel:
    """LSTM network for sequential network traffic analysis."""
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        lstm_units: list = [128, 64],
        dropout_rate: float = 0.3,
        dense_units: int = 64,
        bidirectional: bool = True
    ):
        """
        Initialize LSTM model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            lstm_units: Number of units in each LSTM layer
            dropout_rate: Dropout rate
            dense_units: Units in dense layer before output
            bidirectional: Use bidirectional LSTM
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.lstm_units = lstm_units
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        self.bidirectional = bidirectional
        self.model = None
        
        logger.info(f"Initializing LSTM with input_dim={input_dim}, num_classes={num_classes}")
        
    def build_model(self) -> keras.Model:
        """
        Build the LSTM architecture.
        
        Returns:
            Compiled Keras model
        """
        logger.info("Building LSTM model...")
        
        # Input layer - reshape for LSTM
        inputs = layers.Input(shape=(self.input_dim, 1), name='input')
        
        x = inputs
        
        # LSTM layers
        for i, units in enumerate(self.lstm_units):
            return_sequences = i < len(self.lstm_units) - 1
            
            lstm_layer = layers.LSTM(
                units,
                return_sequences=return_sequences,
                name=f'lstm_{i+1}'
            )
            
            if self.bidirectional:
                x = layers.Bidirectional(lstm_layer, name=f'bidirectional_{i+1}')(x)
            else:
                x = lstm_layer(x)
            
            x = layers.Dropout(self.dropout_rate, name=f'dropout_{i+1}')(x)
        
        # Dense layer
        x = layers.Dense(self.dense_units, activation='relu', name='dense')(x)
        x = layers.Dropout(self.dropout_rate, name='dropout_dense')(x)
        
        # Output layer
        if self.num_classes == 2:
            outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
            loss = 'binary_crossentropy'
            metrics = ['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        else:
            outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name='LSTM_ThreatDetection')
        
        # Compile
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss=loss,
            metrics=metrics
        )
        
        self.model = model
        
        logger.info(f"Model built successfully")
        logger.info(f"Total parameters: {model.count_params():,}")
        
        return model
    
    def get_model(self) -> keras.Model:
        """Get the model, building it if necessary."""
        if self.model is None:
            self.build_model()
        return self.model
    
    def summary(self):
        """Print model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()
