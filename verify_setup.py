"""
Verify project setup and dependencies.
"""

import sys
from pathlib import Path

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    print(f"Python version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 8:
        print("✓ Python version is compatible")
        return True
    else:
        print("✗ Python 3.8 or higher required")
        return False

def check_dependencies():
    """Check if required packages are installed."""
    required_packages = [
        'tensorflow',
        'torch',
        'numpy',
        'pandas',
        'sklearn',
        'matplotlib',
        'seaborn',
        'imblearn'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✓ {package} is installed")
        except ImportError:
            print(f"✗ {package} is NOT installed")
            missing_packages.append(package)
    
    return len(missing_packages) == 0, missing_packages

def check_directories():
    """Check if required directories exist."""
    required_dirs = [
        'data/raw',
        'data/processed',
        'data/splits',
        'src/data',
        'src/models',
        'src/training',
        'src/evaluation',
        'src/utils',
        'models',
        'results',
        'notebooks'
    ]
    
    project_root = Path(__file__).parent
    all_exist = True
    
    for dir_path in required_dirs:
        full_path = project_root / dir_path
        if full_path.exists():
            print(f"✓ {dir_path}/ exists")
        else:
            print(f"✗ {dir_path}/ does NOT exist")
            all_exist = False
    
    return all_exist

def check_dataset():
    """Check if dataset files are present."""
    project_root = Path(__file__).parent
    data_dir = project_root / 'data' / 'raw'
    
    csv_files = list(data_dir.glob('*.csv'))
    
    if csv_files:
        print(f"✓ Found {len(csv_files)} CSV file(s) in data/raw/")
        for csv_file in csv_files[:5]:  # Show first 5
            print(f"  - {csv_file.name}")
        if len(csv_files) > 5:
            print(f"  ... and {len(csv_files) - 5} more")
        return True
    else:
        print("✗ No CSV files found in data/raw/")
        print("  Please download CIC-IDS 2017 dataset from:")
        print("  https://www.unb.ca/cic/datasets/ids-2017.html")
        return False

def main():
    """Run all verification checks."""
    print("="*70)
    print("NETWORK THREAT DETECTION - PROJECT VERIFICATION")
    print("="*70)
    
    print("\n1. Checking Python version...")
    python_ok = check_python_version()
    
    print("\n2. Checking dependencies...")
    deps_ok, missing = check_dependencies()
    
    print("\n3. Checking directory structure...")
    dirs_ok = check_directories()
    
    print("\n4. Checking dataset...")
    data_ok = check_dataset()
    
    print("\n" + "="*70)
    print("VERIFICATION SUMMARY")
    print("="*70)
    
    all_ok = python_ok and deps_ok and dirs_ok
    
    if all_ok:
        print("✓ All checks passed!")
        if not data_ok:
            print("\n⚠ Dataset not found. Please download it to proceed with training.")
        else:
            print("\n✓ Dataset found! You're ready to start training.")
            print("\nNext steps:")
            print("  1. Explore data: jupyter notebook notebooks/01_data_exploration.ipynb")
            print("  2. Train models: python train.py --model dnn")
    else:
        print("✗ Some checks failed!")
        
        if not deps_ok:
            print("\nMissing packages:")
            for pkg in missing:
                print(f"  - {pkg}")
            print("\nInstall them with: pip install -r requirements.txt")
        
        if not dirs_ok:
            print("\nSome directories are missing. Project structure may be incomplete.")
    
    print("="*70)

if __name__ == '__main__':
    main()
