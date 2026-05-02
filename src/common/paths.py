from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SRC_DIR = PROJECT_ROOT / "src"
MODELS_DIR = PROJECT_ROOT / "models"

DATA_DIR = PROJECT_ROOT / "data"
TITANIC_DIR = DATA_DIR / "titanic"

TITANIC_TRAIN_CSV = TITANIC_DIR / "train.csv"
TITANIC_TEST_CSV = TITANIC_DIR / "test.csv"
TITANIC_GENDER_SUBMISSION_CSV = TITANIC_DIR / "gender_submission.csv"

TITANIC_PROCESSED_DIR = TITANIC_DIR / "processed"
TITANIC_PROCESSED_TRAIN_CSV = TITANIC_PROCESSED_DIR / "train_features.csv"
TITANIC_PROCESSED_TEST_CSV = TITANIC_PROCESSED_DIR / "test_features.csv"
