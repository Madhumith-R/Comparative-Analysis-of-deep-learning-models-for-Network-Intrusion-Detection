# Quick Start Guide - Network Threat Detection

## Prerequisites

1. Python 3.8 or higher
2. pip package manager
3. At least 8GB RAM (16GB recommended)
4. GPU with CUDA support (optional but recommended)

## Setup Instructions

### 1. Install Dependencies

```powershell
# Navigate to project directory
cd c:\Users\madhu\OneDrive\Desktop\UIT

# Create virtual environment
python -m venv venv

# Activate virtual environment
.\venv\Scripts\activate

# Install required packages
pip install -r requirements.txt
```

### 2. Download CIC-IDS 2017 Dataset

1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
2. Download the CSV files
3. Place them in: `data/raw/`

Expected files:
- Monday-WorkingHours.pcap_ISCX.csv
- Tuesday-WorkingHours.pcap_ISCX.csv
- Wednesday-workingHours.pcap_ISCX.csv
- Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv
- Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv
- Friday-WorkingHours-Morning.pcap_ISCX.csv
- Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv
- Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv

### 3. Explore the Data (Optional)

```powershell
# Start Jupyter Notebook
jupyter notebook

# Open: notebooks/01_data_exploration.ipynb
```

### 4. Train Models

#### Option A: Using Python Script

```powershell
# Train DNN model
python train.py --model dnn

# Train with SMOTE (class balancing)
python train.py --model dnn --smote

# Train CNN model
python train.py --model cnn

# Train LSTM model
python train.py --model lstm

# Train Autoencoder
python train.py --model autoencoder
```

#### Option B: Using Jupyter Notebook

```powershell
# Open training notebook
jupyter notebook notebooks/03_model_training.ipynb
```

### 5. View Results

Results are saved in the `results/` directory:
- `results/<model_name>/evaluation_results.json` - Performance metrics
- `results/<model_name>/confusion_matrix.png` - Confusion matrix visualization
- `results/<model_name>/training_history.png` - Training history plots
- `results/<model_name>/roc_curve.png` - ROC curve (binary classification)

Trained models are saved in `models/` directory.

## Configuration

Edit `src/utils/config.py` to modify:
- Batch size
- Number of epochs
- Learning rate
- Train/validation/test split ratios
- Binary vs multi-class classification mode

## Troubleshooting

### Out of Memory Error
- Reduce `BATCH_SIZE` in `src/utils/config.py`
- Use binary classification mode (`BINARY_MODE = True`)
- Process data in smaller chunks

### Dataset Not Found
- Ensure CSV files are in `data/raw/` directory
- Check file names match the expected format

### Slow Training
- Enable GPU support (install tensorflow-gpu)
- Reduce model complexity (fewer layers/neurons)
- Use smaller subset of data for testing

## Project Structure

```
UIT/
├── data/                    # Dataset storage
├── notebooks/              # Jupyter notebooks
├── src/                    # Source code
│   ├── data/              # Data loading & preprocessing
│   ├── models/            # Model architectures
│   ├── training/          # Training pipeline
│   ├── evaluation/        # Metrics & visualization
│   └── utils/             # Utilities
├── models/                # Saved models
├── results/               # Experiment results
├── train.py              # Main training script
└── requirements.txt      # Dependencies
```

## Next Steps

1. ✅ Install dependencies
2. ✅ Download dataset
3. ✅ Explore data
4. ✅ Train baseline models
5. ⬜ Hyperparameter tuning
6. ⬜ Ensemble methods
7. ⬜ Deploy model

## Support

For issues or questions, check:
- README.md for detailed documentation
- copilot-instructions.txt for project details
- Source code comments and docstrings

## Performance Tips

- Start with DNN model (fastest training)
- Use SMOTE only if class imbalance is severe
- Monitor validation loss to detect overfitting
- Try different model architectures
- Experiment with feature engineering

Good luck with your threat detection project! 🚀
