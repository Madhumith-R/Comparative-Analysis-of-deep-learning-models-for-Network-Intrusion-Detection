"""
Deep Neural Network (DNN) model for threat detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from typing import Optional
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DNNModel:
    """Deep Neural Network for network intrusion detection."""
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_layers: list = [256, 128, 64, 32],
        dropout_rate: float = 0.3,
        l2_reg: float = 0.001,
        activation: str = 'relu'
    ):
        """
        Initialize DNN model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            hidden_layers: List of neurons in each hidden layer
            dropout_rate: Dropout rate for regularization
            l2_reg: L2 regularization factor
            activation: Activation function
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate
        self.l2_reg = l2_reg
        self.activation = activation
        self.model = None
        
        logger.info(f"Initializing DNN with input_dim={input_dim}, num_classes={num_classes}")
        
    def build_model(self) -> keras.Model:
        """
        Build the DNN architecture.
        
        Returns:
            Compiled Keras model
        """
        logger.info("Building DNN model...")
        
        # Input layer
        inputs = layers.Input(shape=(self.input_dim,), name='input')
        
        x = inputs
        
        # Hidden layers
        for i, units in enumerate(self.hidden_layers):
            x = layers.Dense(
                units,
                activation=self.activation,
                kernel_regularizer=regularizers.l2(self.l2_reg),
                name=f'dense_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'batch_norm_{i+1}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_{i+1}')(x)
        
        # Output layer
        if self.num_classes == 2:
            # Binary classification
            outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
            loss = 'binary_crossentropy'
            metrics = ['accuracy', tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
        else:
            # Multi-class classification
            outputs = layers.Dense(self.num_classes, activation='softmax', name='output')(x)
            loss = 'sparse_categorical_crossentropy'
            metrics = ['accuracy']
        
        # Create model
        model = models.Model(inputs=inputs, outputs=outputs, name='DNN_ThreatDetection')
        
        # Compile model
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
