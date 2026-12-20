"""to verify that the environment is ready. run with: python -m src.env_check"""
import importlib
import platform
import random
import sys

import numpy as np

from src import config

# pip package name -> import name (they differ for some libraries)
REQUIRED = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "scikit-learn": "sklearn",
    "scikit-image": "skimage",
    "opencv-python-headless": "cv2",
    "pillow": "PIL",
    "matplotlib": "matplotlib",
    "shap": "shap",
    "streamlit": "streamlit",
    "reportlab": "reportlab",
    "joblib": "joblib",
}

#if it doesnt work, we get the list of missing libraries
def check_imports(required):
    """Try importing each library. Return {pip_name: version or None}."""
    results = {}
    for pip_name, import_name in required.items():
        try:
            module = importlib.import_module(import_name)
            results[pip_name] = getattr(module, "__version__", "unknown")
        except Exception:          # ImportError or a broken install
            results[pip_name] = None
    return results


def check_folders(dirs):
    """Return {folder_path: True/False} showing which folders exist."""
    return {str(d): d.exists() for d in dirs}

# so that shuffles and "random" choices give the same result every run
def set_seeds(seed=config.SEED):
    """Fix random seeds so runs can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)

#prints the env_check report to terminal
def main():
    print(f"Python  : {sys.version.split()[0]}")
    print(f"System  : {platform.system()} {platform.release()}")
    print(f"Project : {config.PROJECT_ROOT}\n")

    print("Libraries")
    all_ok = True
    for name, version in check_imports(REQUIRED).items():
        status = version if version else "MISSING"
        all_ok &= version is not None
        print(f"  {name:<24} {status}")

    print("\nFolders")
    for path, exists in check_folders(config.ALL_DIRS).items():
        all_ok &= exists
        print(f"  {'OK     ' if exists else 'MISSING'} {path}")

    set_seeds()
    print(f"\nSeed set to {config.SEED}")
    print("\nRESULT:", "ALL CHECKS PASSED" if all_ok else "SOMETHING IS MISSING")


if __name__ == "__main__":
    main()