"""
1D Convolutional Neural Network (CNN) model for threat detection.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, regularizers
from ..utils.logger import get_logger

logger = get_logger(__name__)


class CNNModel:
    """1D CNN for network intrusion detection."""
    
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        num_filters: list = [64, 128, 64],
        kernel_sizes: list = [3, 3, 3],
        pool_sizes: list = [2, 2, 2],
        dropout_rate: float = 0.3,
        dense_units: int = 128
    ):
        """
        Initialize CNN model.
        
        Args:
            input_dim: Number of input features
            num_classes: Number of output classes
            num_filters: Number of filters for each conv layer
            kernel_sizes: Kernel sizes for each conv layer
            pool_sizes: Pool sizes for each pooling layer
            dropout_rate: Dropout rate
            dense_units: Units in dense layer before output
        """
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.num_filters = num_filters
        self.kernel_sizes = kernel_sizes
        self.pool_sizes = pool_sizes
        self.dropout_rate = dropout_rate
        self.dense_units = dense_units
        self.model = None
        
        logger.info(f"Initializing CNN with input_dim={input_dim}, num_classes={num_classes}")
        
    def build_model(self) -> keras.Model:
        """
        Build the 1D CNN architecture.
        
        Returns:
            Compiled Keras model
        """
        logger.info("Building 1D CNN model...")
        
        # Input layer - reshape for 1D convolution
        inputs = layers.Input(shape=(self.input_dim, 1), name='input')
        
        x = inputs
        
        # Convolutional blocks
        for i, (filters, kernel_size, pool_size) in enumerate(
            zip(self.num_filters, self.kernel_sizes, self.pool_sizes)
        ):
            x = layers.Conv1D(
                filters=filters,
                kernel_size=kernel_size,
                activation='relu',
                padding='same',
                name=f'conv1d_{i+1}'
            )(x)
            x = layers.BatchNormalization(name=f'batch_norm_{i+1}')(x)
            x = layers.MaxPooling1D(pool_size=pool_size, name=f'maxpool_{i+1}')(x)
            x = layers.Dropout(self.dropout_rate, name=f'dropout_{i+1}')(x)
        
        # Flatten
        x = layers.Flatten(name='flatten')(x)
        
        # Dense layer
        x = layers.Dense(self.dense_units, activation='relu', name='dense')(x)
        x = layers.BatchNormalization(name='batch_norm_dense')(x)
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
        model = models.Model(inputs=inputs, outputs=outputs, name='CNN_ThreatDetection')
        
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
