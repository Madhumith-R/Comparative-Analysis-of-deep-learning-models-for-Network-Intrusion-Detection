"""
Feature engineering for CIC-IDS 2017 dataset.
"""

import pandas as pd
import numpy as np
from typing import List
from ..utils.logger import get_logger

logger = get_logger(__name__)


class FeatureEngineer:
    """Create new features from existing ones."""
    
    def __init__(self):
        pass
    
    def create_flow_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create additional flow-based features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with additional features
        """
        logger.info("Creating flow-based features...")
        
        # Example: Create ratio features
        if 'Flow Bytes/s' in df.columns and 'Flow Packets/s' in df.columns:
            df['Bytes_per_Packet'] = df['Flow Bytes/s'] / (df['Flow Packets/s'] + 1e-10)
        
        # Create interaction features
        if 'Fwd Packet Length Mean' in df.columns and 'Bwd Packet Length Mean' in df.columns:
            df['Fwd_Bwd_Length_Ratio'] = (
                df['Fwd Packet Length Mean'] / (df['Bwd Packet Length Mean'] + 1e-10)
            )
        
        return df
    
    def create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical features from packet and byte distributions.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with statistical features
        """
        logger.info("Creating statistical features...")
        
        # Example: Create coefficient of variation features
        if 'Flow Duration' in df.columns:
            df['Flow_Duration_Log'] = np.log1p(df['Flow Duration'])
        
        return df
    
    def get_important_features(self, feature_importance: dict, top_n: int = 30) -> List[str]:
        """
        Get top N important features.
        
        Args:
            feature_importance: Dictionary of feature names and importance scores
            top_n: Number of top features to return
            
        Returns:
            List of top feature names
        """
        sorted_features = sorted(
            feature_importance.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        top_features = [feat[0] for feat in sorted_features[:top_n]]
        
        logger.info(f"Top {top_n} features: {top_features}")
        
        return top_features
