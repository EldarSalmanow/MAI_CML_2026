from pathlib import Path


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"

TRAIN_PATH: Path = RAW_DATA_DIR / "train.csv"
TEST_PATH: Path = RAW_DATA_DIR / "test.csv"
SUBMISSION_PATH: Path = PROCESSED_DATA_DIR / "submission.csv"

TARGET_COL: str = "RiskScore"
RANDOM_STATE: int = 42
