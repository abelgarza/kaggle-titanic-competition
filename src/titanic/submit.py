from __future__ import annotations

import pandas as pd

from src.common.paths import DATA_DIR, MODELS_DIR
from src.common.tf_runtime import configure_tensorflow
from src.titanic.model import CategoryColumn  # noqa: F401  # registers custom Keras layer
from src.titanic.tf_dataset import load_test_dataset

tf = configure_tensorflow()

BEST_MODEL_PATH = MODELS_DIR / "titanic" / "best_model.keras"
SUBMISSION_CSV = DATA_DIR / "titanic" / "submission.csv"


def main() -> None:
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing model: {BEST_MODEL_PATH}")

    test_ds, passenger_id = load_test_dataset(batch_size=32)

    model = tf.keras.models.load_model(BEST_MODEL_PATH)

    proba = model.predict(test_ds, verbose=0).reshape(-1)
    survived = (proba >= 0.5).astype("int64")

    submission = pd.DataFrame({
        "PassengerId": passenger_id,
        "Survived": survived,
    })

    submission.to_csv(SUBMISSION_CSV, index=False)

    print(f"Written: {SUBMISSION_CSV}")
    print()
    print(submission.head(10))
    print()
    print("Prediction distribution:")
    print(submission["Survived"].value_counts().sort_index())


if __name__ == "__main__":
    main()
