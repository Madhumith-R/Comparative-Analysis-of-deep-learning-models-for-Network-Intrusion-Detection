"""
Data loader for CIC-IDS 2017 dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional
from ..utils.logger import get_logger

logger = get_logger(__name__)


class CICIDSDataLoader:
    """Load and combine CIC-IDS 2017 CSV files."""
    
    def __init__(self, data_dir: str):
        """
        Initialize data loader.
        
        Args:
            data_dir: Directory containing CIC-IDS 2017 CSV files
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {data_dir}")
        
        # Check if CSV files are in a subdirectory
        csv_files = list(self.data_dir.glob('*.csv'))
        if not csv_files:
            # Try looking in subdirectories
            subdirs = [d for d in self.data_dir.iterdir() if d.is_dir()]
            for subdir in subdirs:
                csv_files = list(subdir.glob('*.csv'))
                if csv_files:
                    logger.info(f"Found CSV files in subdirectory: {subdir.name}")
                    self.data_dir = subdir
                    break
    
    def load_csv_file(self, file_path: Path) -> pd.DataFrame:
        """
        Load a single CSV file.
        
        Args:
            file_path: Path to CSV file
            
        Returns:
            DataFrame with loaded data
        """
        logger.info(f"Loading {file_path.name}...")
        
        try:
            # Try different encodings
            for encoding in ['utf-8', 'latin1', 'iso-8859-1']:
                try:
                    df = pd.read_csv(file_path, encoding=encoding, low_memory=False)
                    logger.info(f"Loaded {len(df)} records from {file_path.name}")
                    return df
                except UnicodeDecodeError:
                    continue
            
            raise ValueError(f"Could not decode {file_path.name}")
            
        except Exception as e:
            logger.error(f"Error loading {file_path.name}: {str(e)}")
            raise
    
    def load_all_data(self) -> pd.DataFrame:
        """
        Load all CSV files from the data directory.
        
        Returns:
            Combined DataFrame with all data
        """
        csv_files = list(self.data_dir.glob('*.csv'))
        
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")
        
        logger.info(f"Found {len(csv_files)} CSV files")
        
        dfs = []
        for csv_file in csv_files:
            df = self.load_csv_file(csv_file)
            dfs.append(df)
        
        # Combine all dataframes
        combined_df = pd.concat(dfs, ignore_index=True)
        logger.info(f"Total records loaded: {len(combined_df)}")
        logger.info(f"Total features: {len(combined_df.columns)}")
        
        return combined_df
    
    def get_column_names(self) -> List[str]:
        """Get column names from the first CSV file."""
        csv_files = list(self.data_dir.glob('*.csv'))
        if csv_files:
            df = pd.read_csv(csv_files[0], nrows=0)
            return df.columns.tolist()
        return []
    
    def get_class_distribution(self, df: pd.DataFrame, label_col: str = 'Label') -> pd.Series:
        """
        Get the distribution of classes in the dataset.
        
        Args:
            df: Input DataFrame
            label_col: Name of the label column
            
        Returns:
            Series with class counts
        """
        # Normalize column name (handle spaces)
        actual_label_col = self._find_label_column(df)
        
        if actual_label_col is None:
            raise ValueError("Label column not found")
        
        distribution = df[actual_label_col].value_counts()
        logger.info(f"\nClass distribution:\n{distribution}")
        
        return distribution
    
    def _find_label_column(self, df: pd.DataFrame) -> Optional[str]:
        """Find the label column in the DataFrame."""
        possible_names = ['Label', ' Label', 'label', ' label']
        for col in df.columns:
            if col.strip().lower() == 'label':
                return col
        return None
