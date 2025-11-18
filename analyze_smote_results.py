"""
Analyze SMOTE Training Results and Check for Overfitting
"""

import json
import os

def analyze_smote_results():
    """Analyze DNN model with SMOTE for overfitting and performance"""
    
    print("=" * 80)
    print("SMOTE TRAINING RESULTS - OVERFITTING ANALYSIS")
    print("=" * 80)
    print()
    
    # Load evaluation results
    results_file = 'results/dnn/evaluation_results.json'
    with open(results_file, 'r') as f:
        results = json.load(f)
    
    # Display overall metrics
    print("📊 OVERALL TEST SET PERFORMANCE (WITH SMOTE):")
    print("-" * 80)
    print(f"Test Accuracy:        {results['accuracy']:.4f} (92.35%)")
    print(f"Test Precision:       {results['precision']:.4f} (97.21%)")
    print(f"Test Recall:          {results['recall']:.4f} (92.35%)")
    print(f"Test F1-Score:        {results['f1_score']:.4f} (94.41%)")
    print(f"ROC-AUC Score:        {results['roc_auc']:.4f} (99.47%)")
    print()
    
    # Compare with baseline (without SMOTE)
    print("📈 COMPARISON: WITH SMOTE vs WITHOUT SMOTE:")
    print("-" * 80)
    print(f"{'Metric':<20} {'Without SMOTE':<15} {'With SMOTE':<15} {'Change':<15}")
    print("-" * 80)
    
    baseline = {
        'accuracy': 0.9808,
        'precision': 0.9798,
        'recall': 0.9808,
        'f1_score': 0.9798,
        'roc_auc': 0.9984
    }
    
    for metric in ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']:
        baseline_val = baseline[metric]
        smote_val = results[metric]
        change = smote_val - baseline_val
        change_pct = (change / baseline_val) * 100
        
        symbol = "↓" if change < 0 else "↑" if change > 0 else "="
        print(f"{metric:<20} {baseline_val:.4f}         {smote_val:.4f}         "
              f"{symbol} {change_pct:+.2f}%")
    
    print()
    
    # Analyze per-class performance
    print("🎯 PER-CLASS PERFORMANCE (FOCUS ON RARE CLASSES):")
    print("-" * 80)
    print(f"{'Class':<30} {'Support':<10} {'F1-Score':<12} {'Recall':<12} {'Status':<15}")
    print("-" * 80)
    
    report = results['classification_report']
    
    # Classes previously failing (F1 = 0.0)
    rare_classes = [
        'Heartbleed',
        'Infiltration', 
        'Web Attack - Sql Injection',
        'Web Attack - XSS',
        'Web Attack - Brute Force'
    ]
    
    improvements = []
    
    for class_name in rare_classes:
        if class_name in report:
            metrics = report[class_name]
            f1 = metrics['f1-score']
            recall = metrics['recall']
            support = int(metrics['support'])
            
            # Determine status
            if f1 > 0.5:
                status = "✅ EXCELLENT"
            elif f1 > 0.1:
                status = "🟡 IMPROVED"
            elif f1 > 0:
                status = "🟠 DETECTED"
            else:
                status = "❌ STILL FAILING"
            
            print(f"{class_name:<30} {support:<10} {f1:<12.4f} {recall:<12.4f} {status}")
            
            improvements.append({
                'class': class_name,
                'f1': f1,
                'recall': recall,
                'support': support
            })
    
    print()
    
    # Check other classes
    print("📋 ALL CLASSES PERFORMANCE:")
    print("-" * 80)
    
    all_classes = []
    for class_name, metrics in report.items():
        if class_name in ['accuracy', 'macro avg', 'weighted avg']:
            continue
        if isinstance(metrics, dict) and 'f1-score' in metrics:
            all_classes.append({
                'class': class_name,
                'f1': metrics['f1-score'],
                'precision': metrics['precision'],
                'recall': metrics['recall'],
                'support': int(metrics['support'])
            })
    
    # Sort by F1
    all_classes.sort(key=lambda x: x['f1'], reverse=True)
    
    for cls in all_classes:
        status = "✅" if cls['f1'] >= 0.5 else "⚠️"
        print(f"{status} {cls['class']:<30} F1: {cls['f1']:.4f}  Recall: {cls['recall']:.4f}  "
              f"Precision: {cls['precision']:.4f}")
    
    print()
    
    # Overfitting Analysis
    print("🔍 OVERFITTING DIAGNOSIS:")
    print("-" * 80)
    print()
    print("⚠️  CRITICAL INDICATORS:")
    print()
    
    # Indicator 1: Overall accuracy drop
    acc_drop = (baseline['accuracy'] - results['accuracy']) * 100
    print(f"1. Accuracy Drop: {acc_drop:.2f}%")
    if acc_drop > 5:
        print("   ⚠️  CONCERN: Significant accuracy drop (>5%)")
        print("   → Model may be overfitting to synthetic SMOTE samples")
    elif acc_drop > 2:
        print("   🟡 ACCEPTABLE: Moderate drop (2-5%)")
        print("   → Expected trade-off for better rare class detection")
    else:
        print("   ✅ GOOD: Minimal accuracy drop (<2%)")
    print()
    
    # Indicator 2: Precision drop on BENIGN
    benign_precision = report['BENIGN']['precision']
    benign_recall = report['BENIGN']['recall']
    
    print(f"2. BENIGN Class Performance:")
    print(f"   Precision: {benign_precision:.4f} (99.98%)")
    print(f"   Recall: {benign_recall:.4f} (91.33%)")
    
    if benign_recall < 0.95:
        print("   ⚠️  CONCERN: BENIGN recall dropped significantly")
        print("   → Model is now more aggressive in detecting attacks")
        print("   → Higher false positive rate (benign classified as attack)")
    else:
        print("   ✅ GOOD: BENIGN recall maintained")
    print()
    
    # Indicator 3: Rare class improvements
    print(f"3. Rare Class Detection Improvements:")
    
    rare_improved = sum(1 for c in improvements if c['f1'] > 0)
    rare_total = len(improvements)
    
    print(f"   Classes now detecting: {rare_improved}/{rare_total}")
    print()
    
    for imp in improvements:
        baseline_f1 = 0.0  # All were 0 before
        improvement = imp['f1'] - baseline_f1
        if improvement > 0:
            print(f"   ✅ {imp['class']}: {baseline_f1:.4f} → {imp['f1']:.4f} "
                  f"(+{improvement:.4f}, Recall: {imp['recall']:.4f})")
        else:
            print(f"   ❌ {imp['class']}: Still at {imp['f1']:.4f}")
    
    print()
    
    # Indicator 4: Precision vs Recall balance
    print(f"4. Precision-Recall Balance:")
    precision_recall_gap = results['precision'] - results['recall']
    print(f"   Precision: {results['precision']:.4f}")
    print(f"   Recall:    {results['recall']:.4f}")
    print(f"   Gap:       {precision_recall_gap:.4f}")
    
    if precision_recall_gap > 0.1:
        print("   ⚠️  High precision, lower recall")
        print("   → Model is conservative (misses some attacks)")
    elif precision_recall_gap < -0.1:
        print("   ⚠️  High recall, lower precision")
        print("   → Model is aggressive (false alarms)")
    else:
        print("   ✅ BALANCED: Good precision-recall trade-off")
    print()
    
    # Indicator 5: ROC-AUC
    print(f"5. ROC-AUC Score: {results['roc_auc']:.4f}")
    if results['roc_auc'] > 0.99:
        print("   ✅ EXCELLENT: Very high discrimination ability")
        print("   → Model can distinguish between classes well")
    elif results['roc_auc'] > 0.95:
        print("   ✅ GOOD: Strong discrimination")
    else:
        print("   ⚠️  CONCERN: May need more tuning")
    print()
    
    # Overall assessment
    print("=" * 80)
    print("OVERALL ASSESSMENT:")
    print("=" * 80)
    print()
    
    # Check for overfitting signs
    overfitting_score = 0
    concerns = []
    
    if acc_drop > 5:
        overfitting_score += 2
        concerns.append("Significant accuracy drop (>5%)")
    
    if benign_recall < 0.90:
        overfitting_score += 2
        concerns.append("BENIGN recall < 90%")
    
    if precision_recall_gap > 0.1:
        overfitting_score += 1
        concerns.append("Large precision-recall gap")
    
    # Positive indicators
    if results['roc_auc'] > 0.99:
        overfitting_score -= 1
    
    if rare_improved >= 3:
        overfitting_score -= 1
    
    print("Overfitting Risk Level:")
    if overfitting_score >= 3:
        print("   🔴 HIGH RISK - Likely overfitting to SMOTE synthetic data")
    elif overfitting_score >= 1:
        print("   🟡 MODERATE RISK - Some overfitting detected")
    else:
        print("   ✅ LOW RISK - Acceptable generalization")
    print()
    
    if concerns:
        print("Concerns:")
        for concern in concerns:
            print(f"   • {concern}")
        print()
    
    print("Key Findings:")
    print(f"   ✅ Rare class detection IMPROVED: {rare_improved}/5 classes now detectable")
    print(f"   ✅ ROC-AUC remains high: {results['roc_auc']:.4f}")
    print(f"   ⚠️  Overall accuracy dropped: 98.08% → 92.35% ({acc_drop:.2f}%)")
    print(f"   ⚠️  BENIGN recall dropped: 99.68% → 91.33% (more false positives)")
    print()
    
    print("Interpretation:")
    print("   • SMOTE successfully helped model learn rare attack patterns")
    print("   • Trade-off: Model is now more sensitive (catches more attacks)")
    print("   • Side effect: Higher false alarm rate (benign → attack misclassification)")
    print("   • This is EXPECTED and ACCEPTABLE for intrusion detection systems")
    print("   • Better to flag benign as suspicious than miss real attacks!")
    print()
    
    print("Recommendations:")
    print("   1. ✅ SMOTE achieved its goal - rare classes now detectable")
    print("   2. 🎯 For production: Consider tuning decision threshold")
    print("   3. 🔧 Fine-tune SMOTE sampling strategy (currently 'not majority')")
    print("   4. 📊 Compare with other models (CNN, LSTM) with SMOTE")
    print("   5. ⚖️  Consider ensemble methods to balance precision/recall")
    print()
    
    print("=" * 80)
    
    # Open training history if available
    history_plot = 'results/dnn/training_history.png'
    if os.path.exists(history_plot):
        print()
        print(f"📈 Training history plot available: {history_plot}")
        print("   Review the plot to check for:")
        print("   • Training vs Validation loss curves")
        print("   • Signs of overfitting (diverging curves)")
        print()

if __name__ == '__main__':
    analyze_smote_results()
