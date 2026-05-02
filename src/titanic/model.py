from __future__ import annotations

import json

from src.common.paths import TITANIC_PROCESSED_DIR
from src.common.tf_runtime import configure_tensorflow

tf = configure_tensorflow()

ARTIFACTS_JSON = TITANIC_PROCESSED_DIR / "preprocess_artifacts.json"


@tf.keras.utils.register_keras_serializable(package="titanic")
class CategoryColumn(tf.keras.layers.Layer):
    def __init__(self, index: int, **kwargs):
        super().__init__(**kwargs)
        self.index = index

    def call(self, inputs):
        return inputs[:, self.index]

    def get_config(self):
        config = super().get_config()
        config.update({"index": self.index})
        return config


def load_artifacts() -> dict:
    return json.loads(ARTIFACTS_JSON.read_text(encoding="utf-8"))


def build_model(
    num_numeric: int,
    categorical_vocab_sizes: list[int],
    embedding_dim_cap: int = 8,
    hidden_units: tuple[int, ...] = (64, 32),
    dropout: float = 0.25,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    x_num = tf.keras.Input(shape=(num_numeric,), name="x_num", dtype="float32")
    x_cat = tf.keras.Input(shape=(len(categorical_vocab_sizes),), name="x_cat", dtype="int32")

    embeddings = []

    for i, vocab_size in enumerate(categorical_vocab_sizes):
        dim = min(embedding_dim_cap, max(2, vocab_size // 2))

        col = CategoryColumn(index=i, name=f"cat_{i}_slice")(x_cat)

        emb = tf.keras.layers.Embedding(
            input_dim=vocab_size,
            output_dim=dim,
            name=f"cat_{i}_embedding",
        )(col)

        emb = tf.keras.layers.Flatten(name=f"cat_{i}_flatten")(emb)
        embeddings.append(emb)

    x = tf.keras.layers.Concatenate(name="features")([x_num, *embeddings])

    for units in hidden_units:
        x = tf.keras.layers.Dense(units, activation="relu")(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Dropout(dropout)(x)

    output = tf.keras.layers.Dense(1, activation="sigmoid", name="survival_probability")(x)

    model = tf.keras.Model(inputs={"x_num": x_num, "x_cat": x_cat}, outputs=output)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )

    return model


def build_titanic_model() -> tf.keras.Model:
    artifacts = load_artifacts()

    num_numeric = len(artifacts["numeric_columns"])
    categorical_vocab_sizes = [
        artifacts["categorical_vocab_sizes"][col]
        for col in artifacts["categorical_columns"]
    ]

    return build_model(
        num_numeric=num_numeric,
        categorical_vocab_sizes=categorical_vocab_sizes,
    )


def main() -> None:
    model = build_titanic_model()
    model.summary()


if __name__ == "__main__":
    main()
