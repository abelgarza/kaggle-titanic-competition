from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.common.paths import (
    TITANIC_TRAIN_CSV,
    TITANIC_TEST_CSV,
    TITANIC_GENDER_SUBMISSION_CSV,
    TITANIC_PROCESSED_DIR,
    TITANIC_PROCESSED_TRAIN_CSV,
    TITANIC_PROCESSED_TEST_CSV,
)

TRAIN_COLUMNS = [
    "PassengerId",
    "Survived",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]

TEST_COLUMNS = [
    "PassengerId",
    "Pclass",
    "Name",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Ticket",
    "Fare",
    "Cabin",
    "Embarked",
]


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")


def require_columns(df: pd.DataFrame, expected: list[str], name: str) -> None:
    got = list(df.columns)
    if got != expected:
        raise ValueError(
            f"{name} columns mismatch.\nExpected: {expected}\nGot:      {got}"
        )


def extract_title(name: str) -> str:
    match = re.search(r",\s*([^\.]+)\.", str(name))
    if not match:
        return "Unknown"

    title = match.group(1).strip()

    rare_map = {
        "Mlle": "Miss",
        "Ms": "Miss",
        "Mme": "Mrs",
        "Lady": "Rare",
        "Countess": "Rare",
        "Capt": "Rare",
        "Col": "Rare",
        "Don": "Rare",
        "Dr": "Rare",
        "Major": "Rare",
        "Rev": "Rare",
        "Sir": "Rare",
        "Jonkheer": "Rare",
        "Dona": "Rare",
    }

    return rare_map.get(title, title)


def extract_deck(cabin: object) -> str:
    if pd.isna(cabin):
        return "Unknown"
    cabin = str(cabin).strip()
    if not cabin:
        return "Unknown"
    return cabin[0].upper()


def extract_ticket_prefix(ticket: object) -> str:
    ticket = str(ticket).strip().upper()
    ticket = re.sub(r"[\.\/]", " ", ticket)
    parts = ticket.split()

    non_numeric = [p for p in parts if not p.isdigit()]
    if not non_numeric:
        return "NONE"

    return "_".join(non_numeric)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["Title"] = out["Name"].map(extract_title)
    out["Deck"] = out["Cabin"].map(extract_deck)
    out["TicketPrefix"] = out["Ticket"].map(extract_ticket_prefix)

    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype("int64")
    out["CabinKnown"] = out["Cabin"].notna().astype("int64")
    out["NameLength"] = out["Name"].astype(str).str.len()

    return out


def print_block(title: str, obj: object) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(obj)


def main() -> None:
    for path in [TITANIC_TRAIN_CSV, TITANIC_TEST_CSV, TITANIC_GENDER_SUBMISSION_CSV]:
        require_file(path)

    train = pd.read_csv(TITANIC_TRAIN_CSV)
    test = pd.read_csv(TITANIC_TEST_CSV)
    gender = pd.read_csv(TITANIC_GENDER_SUBMISSION_CSV)

    require_columns(train, TRAIN_COLUMNS, "train.csv")
    require_columns(test, TEST_COLUMNS, "test.csv")
    require_columns(gender, ["PassengerId", "Survived"], "gender_submission.csv")

    train_f = add_features(train)
    test_f = add_features(test)

    TITANIC_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_f.to_csv(TITANIC_PROCESSED_TRAIN_CSV, index=False)
    test_f.to_csv(TITANIC_PROCESSED_TEST_CSV, index=False)

    print_block("SHAPES", {
        "train": train.shape,
        "test": test.shape,
        "gender_submission": gender.shape,
        "train_features": train_f.shape,
        "test_features": test_f.shape,
    })

    print_block("TRAIN NULLS", train.isna().sum())
    print_block("TEST NULLS", test.isna().sum())

    print_block("TARGET DISTRIBUTION", train["Survived"].value_counts(normalize=True).sort_index())

    print_block("SURVIVAL BY SEX", train.groupby("Sex")["Survived"].agg(["count", "mean"]))
    print_block("SURVIVAL BY PCLASS", train.groupby("Pclass")["Survived"].agg(["count", "mean"]))
    print_block("SURVIVAL BY EMBARKED", train.groupby("Embarked")["Survived"].agg(["count", "mean"]))

    print_block("NUMERIC DESCRIBE", train[["Age", "Fare", "SibSp", "Parch"]].describe())

    print_block("TITLE COUNTS", train_f["Title"].value_counts())
    print_block("DECK COUNTS", train_f["Deck"].value_counts())
    print_block("TICKET PREFIX TOP 20", train_f["TicketPrefix"].value_counts().head(20))

    print("\nProcessed files written:")
    print(f"- {TITANIC_PROCESSED_TRAIN_CSV}")
    print(f"- {TITANIC_PROCESSED_TEST_CSV}")


if __name__ == "__main__":
    main()
