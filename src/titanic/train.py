from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.common.paths import MODELS_DIR
from src.common.tf_runtime import configure_tensorflow
from src.titanic.model import build_titanic_model
from src.titanic.tf_dataset import load_train_val_datasets

tf = configure_tensorflow()

TITANIC_MODEL_DIR = MODELS_DIR / "titanic"
BEST_MODEL_PATH = TITANIC_MODEL_DIR / "best_model.keras"
FINAL_MODEL_PATH = TITANIC_MODEL_DIR / "final_model.keras"
HISTORY_CSV = TITANIC_MODEL_DIR / "history.csv"
METRICS_JSON = TITANIC_MODEL_DIR / "metrics.json"


def main() -> None:
    TITANIC_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = load_train_val_datasets(
        batch_size=32,
        val_size=0.2,
        seed=42,
    )

    model = build_titanic_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_auc",
            mode="max",
            patience=25,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=BEST_MODEL_PATH,
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_auc",
            mode="max",
            factor=0.5,
            patience=8,
            min_lr=1e-5,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=300,
        callbacks=callbacks,
        verbose=2,
        shuffle=False,
    )

    model.save(FINAL_MODEL_PATH)

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_CSV, index=False)

    val_metrics = model.evaluate(val_ds, verbose=0, return_dict=True)

    METRICS_JSON.write_text(
        json.dumps(val_metrics, indent=2),
        encoding="utf-8",
    )

    print("\nTraining complete")
    print(f"Best model:  {BEST_MODEL_PATH}")
    print(f"Final model: {FINAL_MODEL_PATH}")
    print(f"History:     {HISTORY_CSV}")
    print(f"Metrics:     {METRICS_JSON}")
    print("\nValidation metrics:")
    for k, v in val_metrics.items():
        print(f"{k}: {v:.6f}")


if __name__ == "__main__":
    main()
