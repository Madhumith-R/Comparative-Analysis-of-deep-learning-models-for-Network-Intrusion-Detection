"""
Show Class Imbalance in CIC-IDS 2017 Dataset
"""
import json

# Load evaluation results
with open('results/dnn/evaluation_results.json', 'r') as f:
    results = json.load(f)

print("=" * 80)
print("CLASS IMBALANCE ANALYSIS - CIC-IDS 2017 DATASET")
print("=" * 80)
print()

# Extract class support from classification report
classes_data = []
for class_name, metrics in results['classification_report'].items():
    if isinstance(metrics, dict) and 'support' in metrics:
        classes_data.append({
            'class': class_name,
            'support': int(metrics['support']),
            'f1': metrics['f1-score'],
            'precision': metrics['precision'],
            'recall': metrics['recall']
        })

# Sort by support
classes_data.sort(key=lambda x: x['support'], reverse=True)

print("📊 CLASS DISTRIBUTION (Test Set - 378,120 samples):")
print("-" * 80)
print(f"{'Class':<30} {'Samples':<12} {'% of Total':<12} {'F1-Score':<12}")
print("-" * 80)

total_samples = sum(c['support'] for c in classes_data)

for cls in classes_data:
    percentage = (cls['support'] / total_samples) * 100
    f1_status = "✅" if cls['f1'] >= 0.5 else "❌"
    print(f"{cls['class']:<30} {cls['support']:<12} {percentage:<11.2f}% {f1_status} {cls['f1']:.4f}")

print()
print("=" * 80)
print("IMBALANCE RATIOS:")
print("=" * 80)
print()

benign_count = next(c['support'] for c in classes_data if c['class'] == 'BENIGN')
print(f"BENIGN samples: {benign_count:,}")
print()
print("Imbalance ratios (BENIGN : Attack):")
print("-" * 80)

for cls in classes_data:
    if cls['class'] != 'BENIGN' and cls['support'] > 0:
        ratio = benign_count / cls['support']
        severity = "🔴 EXTREME" if ratio > 1000 else "🟠 SEVERE" if ratio > 100 else "🟡 HIGH" if ratio > 10 else "🟢 MODERATE"
        print(f"{cls['class']:<30} {ratio:>8.1f}:1  {severity}")

print()
print("=" * 80)
print("CLASSES THAT FAILED DUE TO IMBALANCE:")
print("=" * 80)
print()

failed_classes = [c for c in classes_data if c['f1'] < 0.5]
print(f"Total classes with F1 < 0.5: {len(failed_classes)}")
print()

for cls in failed_classes:
    ratio = benign_count / cls['support'] if cls['support'] > 0 else float('inf')
    print(f"❌ {cls['class']}")
    print(f"   Samples: {cls['support']} ({(cls['support']/total_samples)*100:.4f}%)")
    print(f"   Imbalance: {ratio:.0f}:1")
    print(f"   F1-Score: {cls['f1']:.4f}")
    print(f"   Precision: {cls['precision']:.4f}, Recall: {cls['recall']:.4f}")
    print()

print("=" * 80)
print("💡 RECOMMENDATION: USE SMOTE!")
print("=" * 80)
print()
print("SMOTE (Synthetic Minority Over-sampling Technique) will:")
print("  • Generate synthetic samples for minority classes")
print("  • Balance the training data distribution")
print("  • Improve model's ability to learn rare attack patterns")
print("  • Potentially improve F1-scores for failed classes")
print()
print("🚀 To retrain with SMOTE:")
print()
print("   python train.py --model dnn --smote")
print()
print("⚠️  Note: SMOTE will take 10-15 minutes due to large dataset")
print("    but should significantly improve rare class detection!")
print()
print("=" * 80)
