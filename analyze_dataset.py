"""
Analyze CIC-IDS 2017 dataset and generate comprehensive report.
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent))

from src.data.data_loader import CICIDSDataLoader
from src.utils.config import RAW_DATA_DIR
from src.utils.logger import get_logger

logger = get_logger(__name__)


def analyze_single_file(file_path: Path):
    """Analyze a single CSV file."""
    logger.info(f"\nAnalyzing: {file_path.name}")
    logger.info("=" * 70)
    
    try:
        df = pd.read_csv(file_path, low_memory=False)
        
        # Basic info
        logger.info(f"Rows: {len(df):,}")
        logger.info(f"Columns: {len(df.columns)}")
        
        # Find label column
        label_col = None
        for col in df.columns:
            if col.strip().lower() == 'label':
                label_col = col
                break
        
        if label_col:
            # Label distribution
            label_dist = df[label_col].value_counts()
            logger.info(f"\nLabel distribution:")
            for label, count in label_dist.items():
                logger.info(f"  {label}: {count:,} ({count/len(df)*100:.2f}%)")
        
        # Check for issues
        missing = df.isnull().sum().sum()
        inf_count = np.isinf(df.select_dtypes(include=[np.number])).sum().sum()
        
        logger.info(f"\nData Quality:")
        logger.info(f"  Missing values: {missing:,}")
        logger.info(f"  Infinite values: {inf_count:,}")
        logger.info(f"  Duplicates: {df.duplicated().sum():,}")
        
        return {
            'file': file_path.name,
            'rows': len(df),
            'columns': len(df.columns),
            'labels': label_dist.to_dict() if label_col else {},
            'missing': missing,
            'infinite': inf_count,
            'duplicates': df.duplicated().sum()
        }
        
    except Exception as e:
        logger.error(f"Error analyzing {file_path.name}: {e}")
        return None


def main():
    """Main analysis function."""
    logger.info("=" * 70)
    logger.info("CIC-IDS 2017 DATASET ANALYSIS")
    logger.info("=" * 70)
    
    # Load data
    loader = CICIDSDataLoader(str(RAW_DATA_DIR))
    
    # Get all CSV files
    csv_files = sorted(list(loader.data_dir.glob('*.csv')))
    
    logger.info(f"\nFound {len(csv_files)} CSV files")
    logger.info(f"Data directory: {loader.data_dir}")
    
    # Analyze each file
    results = []
    for csv_file in csv_files:
        result = analyze_single_file(csv_file)
        if result:
            results.append(result)
    
    # Overall summary
    logger.info("\n" + "=" * 70)
    logger.info("OVERALL SUMMARY")
    logger.info("=" * 70)
    
    total_rows = sum(r['rows'] for r in results)
    total_missing = sum(r['missing'] for r in results)
    total_infinite = sum(r['infinite'] for r in results)
    total_duplicates = sum(r['duplicates'] for r in results)
    
    logger.info(f"Total files: {len(results)}")
    logger.info(f"Total rows: {total_rows:,}")
    logger.info(f"Total missing values: {total_missing:,}")
    logger.info(f"Total infinite values: {total_infinite:,}")
    logger.info(f"Total duplicates: {total_duplicates:,}")
    
    # Aggregate label distribution
    logger.info("\n" + "=" * 70)
    logger.info("AGGREGATE LABEL DISTRIBUTION")
    logger.info("=" * 70)
    
    all_labels = {}
    for result in results:
        for label, count in result['labels'].items():
            all_labels[label] = all_labels.get(label, 0) + count
    
    # Sort by count
    sorted_labels = sorted(all_labels.items(), key=lambda x: x[1], reverse=True)
    
    for label, count in sorted_labels:
        percentage = (count / total_rows) * 100
        logger.info(f"{label:30s}: {count:10,} ({percentage:6.2f}%)")
    
    # Class imbalance analysis
    logger.info("\n" + "=" * 70)
    logger.info("CLASS IMBALANCE ANALYSIS")
    logger.info("=" * 70)
    
    max_count = max(all_labels.values())
    min_count = min(all_labels.values())
    imbalance_ratio = max_count / min_count
    
    logger.info(f"Number of classes: {len(all_labels)}")
    logger.info(f"Largest class: {max_count:,} samples")
    logger.info(f"Smallest class: {min_count:,} samples")
    logger.info(f"Imbalance ratio: {imbalance_ratio:.2f}:1")
    
    # Recommendations
    logger.info("\n" + "=" * 70)
    logger.info("RECOMMENDATIONS")
    logger.info("=" * 70)
    
    recommendations = []
    
    if total_missing > 0:
        recommendations.append("✓ Data has missing values - will be handled by preprocessor")
    
    if total_infinite > 0:
        recommendations.append("✓ Data has infinite values - will be handled by preprocessor")
    
    if total_duplicates > 0:
        recommendations.append(f"✓ Found {total_duplicates:,} duplicates - will be removed")
    
    if imbalance_ratio > 10:
        recommendations.append("⚠ High class imbalance detected - consider using SMOTE (--smote flag)")
    
    if len(all_labels) > 10:
        recommendations.append("ℹ Multi-class problem with 15 classes - may take longer to train")
    
    recommendations.append("✓ Dataset is ready for preprocessing")
    recommendations.append("✓ Start with DNN model for baseline performance")
    
    for rec in recommendations:
        logger.info(rec)
    
    # Next steps
    logger.info("\n" + "=" * 70)
    logger.info("NEXT STEPS")
    logger.info("=" * 70)
    logger.info("1. Train baseline DNN model:")
    logger.info("   python train.py --model dnn")
    logger.info("")
    logger.info("2. Train with SMOTE for better class balance:")
    logger.info("   python train.py --model dnn --smote")
    logger.info("")
    logger.info("3. Try other architectures:")
    logger.info("   python train.py --model cnn")
    logger.info("   python train.py --model lstm")
    logger.info("")
    logger.info("4. Explore data in Jupyter:")
    logger.info("   jupyter notebook notebooks/01_data_exploration.ipynb")
    logger.info("=" * 70)


if __name__ == '__main__':
    try:
        main()
    except Exception as e:
        logger.error(f"Analysis failed: {str(e)}", exc_info=True)
        sys.exit(1)
