from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
RAW_CSV = DATA_DIR / "energydata_complete.csv"

SEED = 42

TARGET = "Appliances"
DROP_COLS = ["rv1", "rv2"]

HORIZON = 6
LOOKBACK = 24

TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

LAGS = [1, 2, 3, 6]
ROLL_WINDOWS = [6, 18]

DATA_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)
