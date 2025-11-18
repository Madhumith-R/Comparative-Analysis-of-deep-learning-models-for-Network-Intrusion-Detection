"""
Data preprocessing for CIC-IDS 2017 dataset.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from imblearn.over_sampling import SMOTE
from typing import Tuple, Optional
import joblib
from pathlib import Path

from ..utils.config import (
    RANDOM_SEED, TEST_SIZE, VAL_SIZE, 
    FEATURE_SELECTION_THRESHOLD, CORRELATION_THRESHOLD,
    PROCESSED_DATA_DIR, BINARY_MODE
)
from ..utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    """Preprocess CIC-IDS 2017 dataset for deep learning models."""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.selected_features = None
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by handling missing values, infinities, and duplicates.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Cleaned DataFrame
        """
        logger.info("Cleaning data...")
        initial_rows = len(df)
        
        # Find label column
        label_col = self._find_label_column(df)
        if label_col is None:
            raise ValueError("Label column not found in dataset")
        
        # Fix label encoding issues (special characters in Web Attack labels)
        df[label_col] = df[label_col].str.replace('�', '-', regex=False)
        df[label_col] = df[label_col].str.strip()
        
        # Replace infinities with NaN
        df = df.replace([np.inf, -np.inf], np.nan)
        
        # Log missing values
        missing_counts = df.isnull().sum()
        if missing_counts.sum() > 0:
            logger.info(f"Missing values found:\n{missing_counts[missing_counts > 0]}")
        
        # Drop rows with missing values
        df = df.dropna()
        
        # Remove duplicate rows
        df = df.drop_duplicates()
        
        logger.info(f"Removed {initial_rows - len(df)} rows during cleaning")
        logger.info(f"Remaining rows: {len(df)}")
        
        return df
    
    def select_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Select relevant features by removing low-variance and highly correlated features.
        
        Args:
            X: Feature DataFrame
            
        Returns:
            DataFrame with selected features
        """
        logger.info("Selecting features...")
        initial_features = X.shape[1]
        
        # Remove low-variance features
        selector = VarianceThreshold(threshold=FEATURE_SELECTION_THRESHOLD)
        X_var = selector.fit_transform(X)
        selected_cols = X.columns[selector.get_support()].tolist()
        X = pd.DataFrame(X_var, columns=selected_cols, index=X.index)
        
        logger.info(f"Features after variance threshold: {X.shape[1]}")
        
        # Remove highly correlated features
        corr_matrix = X.corr().abs()
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        to_drop = [col for col in upper_triangle.columns 
                   if any(upper_triangle[col] > CORRELATION_THRESHOLD)]
        
        X = X.drop(columns=to_drop)
        
        logger.info(f"Features after correlation removal: {X.shape[1]}")
        logger.info(f"Total features removed: {initial_features - X.shape[1]}")
        
        self.selected_features = X.columns.tolist()
        return X
    
    def encode_labels(self, y: pd.Series, binary: bool = BINARY_MODE) -> np.ndarray:
        """
        Encode labels for classification.
        
        Args:
            y: Label series
            binary: If True, convert to binary classification (Benign vs Attack)
            
        Returns:
            Encoded labels
        """
        logger.info("Encoding labels...")
        
        if binary:
            # Binary classification: 0 = Benign, 1 = Attack
            y_binary = (y.str.strip().str.upper() != 'BENIGN').astype(int)
            logger.info(f"Binary mode: {(y_binary == 0).sum()} benign, {(y_binary == 1).sum()} attacks")
            return y_binary.values
        else:
            # Multi-class classification
            y_encoded = self.label_encoder.fit_transform(y.str.strip())
            logger.info(f"Classes: {len(self.label_encoder.classes_)}")
            logger.info(f"Class mapping: {dict(enumerate(self.label_encoder.classes_))}")
            return y_encoded
    
    def split_data(
        self, 
        X: np.ndarray, 
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Features
            y: Labels
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Splitting data...")
        
        # First split: train+val vs test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y
        )
        
        # Second split: train vs val
        val_size_adjusted = VAL_SIZE / (1 - TEST_SIZE)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=RANDOM_SEED, stratify=y_temp
        )
        
        logger.info(f"Train set: {X_train.shape[0]} samples")
        logger.info(f"Validation set: {X_val.shape[0]} samples")
        logger.info(f"Test set: {X_test.shape[0]} samples")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def normalize_features(
        self, 
        X_train: np.ndarray, 
        X_val: np.ndarray, 
        X_test: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Normalize features using StandardScaler.
        
        Args:
            X_train: Training features
            X_val: Validation features
            X_test: Test features
            
        Returns:
            Tuple of normalized (X_train, X_val, X_test)
        """
        logger.info("Normalizing features...")
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_val_scaled, X_test_scaled
    
    def balance_dataset(
        self, 
        X_train: np.ndarray, 
        y_train: np.ndarray,
        strategy: str = 'auto'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Balance the training dataset using SMOTE.
        
        Args:
            X_train: Training features
            y_train: Training labels
            strategy: Sampling strategy for SMOTE
            
        Returns:
            Tuple of balanced (X_train, y_train)
        """
        logger.info("Balancing dataset with SMOTE...")
        logger.info(f"Original training set size: {len(X_train)}")
        
        # Check class distribution
        unique, counts = np.unique(y_train, return_counts=True)
        class_dist = dict(zip(unique, counts))
        logger.info(f"Original class distribution: {class_dist}")
        
        # Handle extreme imbalance - use 'not majority' strategy to avoid memory issues
        # This will oversample minority classes to the size of the second largest class
        try:
            smote = SMOTE(
                random_state=RANDOM_SEED, 
                sampling_strategy='not majority',  # More conservative for extreme imbalance
                k_neighbors=min(5, min(counts) - 1) if min(counts) > 1 else 1
            )
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
            logger.info(f"Balanced training set size: {len(X_train_balanced)}")
            
            unique, counts = np.unique(y_train_balanced, return_counts=True)
            logger.info(f"Class distribution after SMOTE: {dict(zip(unique, counts))}")
            
            return X_train_balanced, y_train_balanced
            
        except Exception as e:
            logger.warning(f"SMOTE failed: {e}. Using original dataset without balancing.")
            return X_train, y_train
    
    def preprocess(
        self, 
        df: pd.DataFrame,
        apply_smote: bool = False,
        save: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete preprocessing pipeline.
        
        Args:
            df: Input DataFrame
            apply_smote: Whether to apply SMOTE for balancing
            save: Whether to save preprocessing artifacts
            
        Returns:
            Tuple of (X_train, X_val, X_test, y_train, y_val, y_test)
        """
        logger.info("Starting preprocessing pipeline...")
        
        # Clean data
        df = self.clean_data(df)
        
        # Separate features and labels
        label_col = self._find_label_column(df)
        X = df.drop(columns=[label_col])
        y = df[label_col]
        
        # Remove non-numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        X = X[numeric_cols]
        
        logger.info(f"Features shape: {X.shape}")
        
        # Feature selection
        X = self.select_features(X)
        self.feature_names = X.columns.tolist()
        
        # Encode labels
        y_encoded = self.encode_labels(y)
        
        # Split data
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_data(
            X.values, y_encoded
        )
        
        # Normalize features
        X_train, X_val, X_test = self.normalize_features(X_train, X_val, X_test)
        
        # Balance training set if requested
        if apply_smote:
            X_train, y_train = self.balance_dataset(X_train, y_train)
        
        # Save preprocessing artifacts
        if save:
            self.save_artifacts()
        
        logger.info("Preprocessing completed successfully!")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def save_artifacts(self):
        """Save scaler, encoder, and feature names."""
        logger.info("Saving preprocessing artifacts...")
        
        artifacts_dir = PROCESSED_DATA_DIR
        
        joblib.dump(self.scaler, artifacts_dir / 'scaler.pkl')
        joblib.dump(self.label_encoder, artifacts_dir / 'label_encoder.pkl')
        joblib.dump(self.feature_names, artifacts_dir / 'feature_names.pkl')
        joblib.dump(self.selected_features, artifacts_dir / 'selected_features.pkl')
        
        logger.info(f"Artifacts saved to {artifacts_dir}")
    
    def load_artifacts(self):
        """Load saved preprocessing artifacts."""
        logger.info("Loading preprocessing artifacts...")
        
        artifacts_dir = PROCESSED_DATA_DIR
        
        self.scaler = joblib.load(artifacts_dir / 'scaler.pkl')
        self.label_encoder = joblib.load(artifacts_dir / 'label_encoder.pkl')
        self.feature_names = joblib.load(artifacts_dir / 'feature_names.pkl')
        self.selected_features = joblib.load(artifacts_dir / 'selected_features.pkl')
        
        logger.info("Artifacts loaded successfully")
    
    def _find_label_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the label column in the DataFrame."""
        for col in df.columns:
            if col.strip().lower() == 'label':
                return col
        return None
