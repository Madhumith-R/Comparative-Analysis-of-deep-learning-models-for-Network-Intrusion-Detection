"""
Evaluation metrics and analysis for threat detection models.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)
from typing import Dict, Tuple, Optional
import json
from pathlib import Path

from ..utils.config import RESULTS_DIR
from ..utils.logger import get_logger

logger = get_logger(__name__)


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: Optional[list] = None
) -> Dict:
    """
    Evaluate model performance on test set.
    
    Args:
        model: Trained model
        X_test: Test features
        y_test: True labels
        class_names: Optional list of class names
        
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model...")
    
    # Get predictions
    y_pred_proba = model.predict(X_test)
    
    # Handle different output formats
    if len(y_pred_proba.shape) > 1 and y_pred_proba.shape[1] > 1:
        # Multi-class
        y_pred = np.argmax(y_pred_proba, axis=1)
        num_classes = y_pred_proba.shape[1]
    else:
        # Binary
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        num_classes = 2
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    
    # Handle binary vs multi-class metrics
    avg_method = 'binary' if num_classes == 2 else 'weighted'
    
    precision = precision_score(y_test, y_pred, average=avg_method, zero_division=0)
    recall = recall_score(y_test, y_pred, average=avg_method, zero_division=0)
    f1 = f1_score(y_test, y_pred, average=avg_method, zero_division=0)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Classification report
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        zero_division=0,
        output_dict=True
    )
    
    # ROC AUC (for binary or multi-class with probability scores)
    try:
        if num_classes == 2:
            roc_auc = roc_auc_score(y_test, y_pred_proba)
        else:
            roc_auc = roc_auc_score(y_test, y_pred_proba, multi_class='ovr', average='weighted')
    except Exception as e:
        logger.warning(f"Could not calculate ROC AUC: {e}")
        roc_auc = None
    
    # Calculate detection rate and false alarm rate
    tn, fp, fn, tp = cm.ravel() if num_classes == 2 else (0, 0, 0, 0)
    
    detection_rate = recall  # Same as recall
    false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    results = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'detection_rate': detection_rate,
        'false_alarm_rate': false_alarm_rate,
        'roc_auc': roc_auc,
        'confusion_matrix': cm.tolist(),
        'classification_report': report
    }
    
    # Log results
    logger.info(f"\n{'='*50}")
    logger.info("EVALUATION RESULTS")
    logger.info(f"{'='*50}")
    logger.info(f"Accuracy:          {accuracy:.4f}")
    logger.info(f"Precision:         {precision:.4f}")
    logger.info(f"Recall:            {recall:.4f}")
    logger.info(f"F1-Score:          {f1:.4f}")
    logger.info(f"Detection Rate:    {detection_rate:.4f}")
    logger.info(f"False Alarm Rate:  {false_alarm_rate:.4f}")
    if roc_auc:
        logger.info(f"ROC AUC:           {roc_auc:.4f}")
    logger.info(f"{'='*50}\n")
    
    return results


def save_evaluation_results(results: Dict, model_name: str):
    """
    Save evaluation results to JSON file.
    
    Args:
        results: Evaluation results dictionary
        model_name: Name of the model
    """
    results_dir = RESULTS_DIR / model_name
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = results_dir / 'evaluation_results.json'
    
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=4, default=str)
    
    logger.info(f"Evaluation results saved to {results_path}")


def compare_models(results_dict: Dict[str, Dict]) -> pd.DataFrame:
    """
    Compare multiple models' performance.
    
    Args:
        results_dict: Dictionary mapping model names to their results
        
    Returns:
        DataFrame with comparison
    """
    comparison_data = []
    
    for model_name, results in results_dict.items():
        comparison_data.append({
            'Model': model_name,
            'Accuracy': results['accuracy'],
            'Precision': results['precision'],
            'Recall': results['recall'],
            'F1-Score': results['f1_score'],
            'ROC AUC': results.get('roc_auc', 'N/A'),
            'Detection Rate': results['detection_rate'],
            'False Alarm Rate': results['false_alarm_rate']
        })
    
    df = pd.DataFrame(comparison_data)
    df = df.sort_values('F1-Score', ascending=False)
    
    logger.info("\nModel Comparison:")
    logger.info(f"\n{df.to_string(index=False)}")
    
    return df


def calculate_per_class_metrics(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: list
) -> pd.DataFrame:
    """
    Calculate per-class metrics.
    
    Args:
        y_test: True labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        DataFrame with per-class metrics
    """
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )
    
    # Convert to DataFrame
    df = pd.DataFrame(report).transpose()
    
    # Remove summary rows
    df = df.iloc[:-3]
    
    logger.info("\nPer-Class Metrics:")
    logger.info(f"\n{df.to_string()}")
    
    return df
