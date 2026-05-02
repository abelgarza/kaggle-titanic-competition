from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.paths import TITANIC_PROCESSED_DIR

TRAIN_FEATURES_CSV = TITANIC_PROCESSED_DIR / "train_features.csv"
TEST_FEATURES_CSV = TITANIC_PROCESSED_DIR / "test_features.csv"

TRAIN_NPZ = TITANIC_PROCESSED_DIR / "train_tensor.npz"
TEST_NPZ = TITANIC_PROCESSED_DIR / "test_tensor.npz"
ARTIFACTS_JSON = TITANIC_PROCESSED_DIR / "preprocess_artifacts.json"

TARGET = "Survived"
ID_COL = "PassengerId"

NUMERIC_COLUMNS = [
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "FamilySize",
    "IsAlone",
    "CabinKnown",
    "NameLength",
]

CATEGORICAL_COLUMNS = [
    "Pclass",
    "Sex",
    "Embarked",
    "Title",
    "Deck",
    "TicketPrefix",
]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")


def fit_numeric(train: pd.DataFrame) -> dict:
    stats = {}

    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(train[col], errors="coerce")
        median = float(values.median())
        filled = values.fillna(median)

        mean = float(filled.mean())
        std = float(filled.std(ddof=0))

        if std == 0 or np.isnan(std):
            std = 1.0

        stats[col] = {
            "median": median,
            "mean": mean,
            "std": std,
        }

    return stats


def transform_numeric(df: pd.DataFrame, stats: dict) -> np.ndarray:
    cols = []

    for col in NUMERIC_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        values = values.fillna(stats[col]["median"])
        values = (values - stats[col]["mean"]) / stats[col]["std"]
        cols.append(values.astype("float32").to_numpy())

    return np.stack(cols, axis=1).astype("float32")


def fit_categorical(train: pd.DataFrame) -> dict:
    vocabs = {}

    for col in CATEGORICAL_COLUMNS:
        values = train[col].fillna("Unknown").astype(str)
        uniques = sorted(values.unique().tolist())

        # 0 = unknown / unseen
        vocabs[col] = {value: idx + 1 for idx, value in enumerate(uniques)}

    return vocabs


def transform_categorical(df: pd.DataFrame, vocabs: dict) -> np.ndarray:
    cols = []

    for col in CATEGORICAL_COLUMNS:
        values = df[col].fillna("Unknown").astype(str)
        mapping = vocabs[col]
        encoded = values.map(lambda x: mapping.get(x, 0)).astype("int32")
        cols.append(encoded.to_numpy())

    return np.stack(cols, axis=1).astype("int32")


def main() -> None:
    require_file(TRAIN_FEATURES_CSV)
    require_file(TEST_FEATURES_CSV)

    train = pd.read_csv(TRAIN_FEATURES_CSV)
    test = pd.read_csv(TEST_FEATURES_CSV)

    numeric_stats = fit_numeric(train)
    categorical_vocabs = fit_categorical(train)

    x_num_train = transform_numeric(train, numeric_stats)
    x_cat_train = transform_categorical(train, categorical_vocabs)
    y_train = train[TARGET].astype("float32").to_numpy()

    x_num_test = transform_numeric(test, numeric_stats)
    x_cat_test = transform_categorical(test, categorical_vocabs)

    passenger_id_train = train[ID_COL].astype("int32").to_numpy()
    passenger_id_test = test[ID_COL].astype("int32").to_numpy()

    np.savez_compressed(
        TRAIN_NPZ,
        x_num=x_num_train,
        x_cat=x_cat_train,
        y=y_train,
        passenger_id=passenger_id_train,
    )

    np.savez_compressed(
        TEST_NPZ,
        x_num=x_num_test,
        x_cat=x_cat_test,
        passenger_id=passenger_id_test,
    )

    artifacts = {
        "target": TARGET,
        "id_col": ID_COL,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_stats": numeric_stats,
        "categorical_vocabs": categorical_vocabs,
        "categorical_vocab_sizes": {
            col: len(vocab) + 1 for col, vocab in categorical_vocabs.items()
        },
        "outputs": {
            "train_npz": str(TRAIN_NPZ),
            "test_npz": str(TEST_NPZ),
        },
    }

    ARTIFACTS_JSON.write_text(
        json.dumps(artifacts, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("Preprocess complete")
    print(f"x_num_train: {x_num_train.shape} float32")
    print(f"x_cat_train: {x_cat_train.shape} int32")
    print(f"y_train:     {y_train.shape} float32")
    print(f"x_num_test:  {x_num_test.shape} float32")
    print(f"x_cat_test:  {x_cat_test.shape} int32")
    print()
    print("Written:")
    print(f"- {TRAIN_NPZ}")
    print(f"- {TEST_NPZ}")
    print(f"- {ARTIFACTS_JSON}")


if __name__ == "__main__":
    main()
