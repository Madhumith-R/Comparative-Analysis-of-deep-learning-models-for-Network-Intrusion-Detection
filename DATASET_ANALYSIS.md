# Dataset Analysis Report - CIC-IDS 2017

**Generated**: November 16, 2025  
**Dataset Location**: `data/raw/MachineLearningCVE/`

---

## 📊 Dataset Overview

### Files Structure
- **Total Files**: 8 CSV files
- **Total Samples**: 2,830,743 rows
- **Features**: 79 columns
- **Classes**: 15 attack types

### File Breakdown
1. `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv` - 225,745 rows
2. `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv` - 286,467 rows
3. `Friday-WorkingHours-Morning.pcap_ISCX.csv` - 191,033 rows
4. `Monday-WorkingHours.pcap_ISCX.csv` - 529,918 rows (BENIGN only)
5. `Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv` - 288,602 rows
6. `Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv` - 170,366 rows
7. `Tuesday-WorkingHours.pcap_ISCX.csv` - 445,909 rows
8. `Wednesday-workingHours.pcap_ISCX.csv` - 692,703 rows

---

## 🎯 Class Distribution

| Attack Type | Count | Percentage |
|------------|-------|------------|
| BENIGN | 2,273,097 | 80.30% |
| DoS Hulk | 231,073 | 8.16% |
| PortScan | 158,930 | 5.61% |
| DDoS | 128,027 | 4.52% |
| DoS GoldenEye | 10,293 | 0.36% |
| FTP-Patator | 7,938 | 0.28% |
| SSH-Patator | 5,897 | 0.21% |
| DoS slowloris | 5,796 | 0.20% |
| DoS Slowhttptest | 5,499 | 0.19% |
| Bot | 1,966 | 0.07% |
| Web Attack - Brute Force | 1,507 | 0.05% |
| Web Attack - XSS | 652 | 0.02% |
| Infiltration | 36 | 0.001% |
| Web Attack - Sql Injection | 21 | 0.001% |
| **Heartbleed** | **11** | **0.0004%** |

---

## ⚠️ Critical Issues Identified

### 1. **EXTREME Class Imbalance**
- **Imbalance Ratio**: 206,645:1 (BENIGN vs Heartbleed)
- **Impact**: Model will likely ignore rare attack types
- **Solution**: 
  - Use SMOTE with 'not majority' strategy
  - Consider class weights during training
  - May need to remove Heartbleed class (only 11 samples)

### 2. **Data Quality Issues**
- **Missing Values**: 1,358 total
- **Infinite Values**: 4,376 total
- **Duplicates**: 256,479 rows (9.06%)
- **Solution**: Handled by preprocessor (cleaning pipeline)

### 3. **Character Encoding Issues**
- Web Attack labels contain special character `�` (replacement character)
- **Solution**: Added label cleaning in preprocessor

---

## 🔧 Changes Made to Project

### 1. **Data Loader Updates**
- ✅ Added automatic subdirectory detection
- ✅ Now finds CSV files in `MachineLearningCVE/` folder

### 2. **Preprocessor Enhancements**
- ✅ Added label character encoding fix (replace `�` with `-`)
- ✅ Improved SMOTE strategy for extreme imbalance
- ✅ Added error handling for SMOTE edge cases
- ✅ Better logging of class distributions

### 3. **Configuration Updates**
- ✅ Updated CLASS_LABELS with corrected names
- ✅ Added dataset statistics (total samples, imbalance ratio)
- ✅ Documented known issues

### 4. **New Analysis Scripts**
- ✅ `analyze_dataset.py` - Comprehensive dataset analysis
- ✅ `test_pipeline.py` - Quick pipeline verification

---

## 📈 Training Recommendations

### Option 1: Multi-Class Classification (All 15 Classes)
```powershell
# Without SMOTE (faster but may miss rare classes)
python train.py --model dnn

# With SMOTE (better balance but slower)
python train.py --model dnn --smote
```

**Expected Challenges**:
- Heartbleed (11 samples) will likely not be learned
- Infiltration (36 samples) may have poor performance
- Training time: ~30-60 minutes

### Option 2: Binary Classification (BENIGN vs ATTACK)
Edit `src/utils/config.py`:
```python
BINARY_MODE = True
```

Then train:
```powershell
python train.py --model dnn
```

**Benefits**:
- Simpler problem
- Better performance on minority classes
- Faster training: ~15-30 minutes

### Option 3: Remove Rare Classes
Consider filtering out classes with < 100 samples before preprocessing.

---

## 💡 Key Insights

1. **Dataset is HIGHLY imbalanced** - This is realistic for cybersecurity
2. **BENIGN traffic dominates** - 80% of all samples
3. **Some attacks are extremely rare** - Real-world constraint
4. **Large dataset** - 2.8M samples will take time to process
5. **Good variety** - 15 different attack types for comprehensive testing

---

## ✅ Next Steps

1. **Quick Test** (5 minutes):
   ```powershell
   python test_pipeline.py
   ```

2. **Full Training** (30-60 minutes):
   ```powershell
   python train.py --model dnn
   ```

3. **Evaluate Results**:
   - Check `results/dnn/evaluation_results.json`
   - View confusion matrix: `results/dnn/confusion_matrix.png`
   - Check per-class performance for rare attacks

4. **Iterate**:
   - Try binary classification if multi-class struggles
   - Experiment with different architectures (CNN, LSTM)
   - Tune hyperparameters for better performance

---

## 🎯 Expected Performance

### Realistic Expectations:
- **Overall Accuracy**: 95-99% (due to BENIGN dominance)
- **BENIGN Detection**: >99%
- **Common Attacks** (DoS, PortScan, DDoS): 90-98%
- **Moderate Attacks** (Patator, Bot): 70-90%
- **Rare Attacks** (Infiltration, Heartbleed): 0-30% (due to insufficient samples)

### Success Metrics:
- **Detection Rate**: >95% for attacks with >1000 samples
- **False Positive Rate**: <1%
- **F1-Score**: >0.90 overall

---

## 📝 Important Notes

1. **Memory Usage**: Processing 2.8M samples requires ~8GB RAM
2. **GPU Recommended**: Training will be 5-10x faster with GPU
3. **SMOTE Warning**: May take 10-15 minutes and use significant memory
4. **Rare Classes**: Consider them as "bonus" if detected correctly
5. **Realistic Dataset**: Reflects real-world network traffic patterns

---

## 🚀 Status

✅ **Dataset Located and Analyzed**  
✅ **Project Updated and Optimized**  
✅ **Ready for Training**

**The project is now fully configured for the CIC-IDS 2017 dataset!**
