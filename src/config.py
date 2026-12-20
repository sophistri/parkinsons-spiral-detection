"""common file for paths and constants, so that no other file hardcodes them."""
from pathlib import Path

# Project root is 2 levels above __file__ here so
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
DATA_SPLITS = PROJECT_ROOT / "data" / "splits"
MODELS_DIR = PROJECT_ROOT / "models"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"
TABLE_DIR = PROJECT_ROOT / "reports" / "tables"

SEED = 42             # one fixed seed for reproducibility
IMG_SIZE = (256, 256) # target size from the pipeline plan (width, height)

ALL_DIRS = [DATA_RAW, DATA_PROCESSED, DATA_SPLITS, MODELS_DIR, FIG_DIR, TABLE_DIR]