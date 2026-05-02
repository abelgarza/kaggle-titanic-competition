from __future__ import annotations

import numpy as np

from src.common.tf_runtime import configure_tensorflow
tf = configure_tensorflow()

from src.common.paths import TITANIC_PROCESSED_DIR

TRAIN_NPZ = TITANIC_PROCESSED_DIR / "train_tensor.npz"
TEST_NPZ = TITANIC_PROCESSED_DIR / "test_tensor.npz"


def stratified_train_val_indices(
    y: np.ndarray,
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)

    y = y.astype("int32")
    idx_0 = np.where(y == 0)[0]
    idx_1 = np.where(y == 1)[0]

    rng.shuffle(idx_0)
    rng.shuffle(idx_1)

    n_val_0 = int(round(len(idx_0) * val_size))
    n_val_1 = int(round(len(idx_1) * val_size))

    val_idx = np.concatenate([idx_0[:n_val_0], idx_1[:n_val_1]])
    train_idx = np.concatenate([idx_0[n_val_0:], idx_1[n_val_1:]])

    rng.shuffle(train_idx)
    rng.shuffle(val_idx)

    return train_idx, val_idx


def make_dataset(
    x_num: np.ndarray,
    x_cat: np.ndarray,
    y: np.ndarray | None = None,
    batch_size: int = 32,
    shuffle: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    inputs = {
        "x_num": x_num.astype("float32"),
        "x_cat": x_cat.astype("int32"),
    }

    if y is None:
        ds = tf.data.Dataset.from_tensor_slices(inputs)
    else:
        ds = tf.data.Dataset.from_tensor_slices((inputs, y.astype("float32")))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(x_num), seed=seed, reshuffle_each_iteration=True)

    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def load_train_val_datasets(
    batch_size: int = 32,
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset]:
    data = np.load(TRAIN_NPZ)

    x_num = data["x_num"]
    x_cat = data["x_cat"]
    y = data["y"]

    train_idx, val_idx = stratified_train_val_indices(y, val_size=val_size, seed=seed)

    train_ds = make_dataset(
        x_num=x_num[train_idx],
        x_cat=x_cat[train_idx],
        y=y[train_idx],
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )

    val_ds = make_dataset(
        x_num=x_num[val_idx],
        x_cat=x_cat[val_idx],
        y=y[val_idx],
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
    )

    return train_ds, val_ds


def load_test_dataset(batch_size: int = 32) -> tuple[tf.data.Dataset, np.ndarray]:
    data = np.load(TEST_NPZ)

    x_num = data["x_num"]
    x_cat = data["x_cat"]
    passenger_id = data["passenger_id"]

    test_ds = make_dataset(
        x_num=x_num,
        x_cat=x_cat,
        y=None,
        batch_size=batch_size,
        shuffle=False,
    )

    return test_ds, passenger_id


def main() -> None:
    train_ds, val_ds = load_train_val_datasets(batch_size=32)
    test_ds, passenger_id = load_test_dataset(batch_size=32)

    print("TensorFlow:", tf.__version__)

    for batch_x, batch_y in train_ds.take(1):
        print("train x_num:", batch_x["x_num"].shape, batch_x["x_num"].dtype)
        print("train x_cat:", batch_x["x_cat"].shape, batch_x["x_cat"].dtype)
        print("train y:    ", batch_y.shape, batch_y.dtype)

    for batch_x, batch_y in val_ds.take(1):
        print("val x_num:  ", batch_x["x_num"].shape, batch_x["x_num"].dtype)
        print("val x_cat:  ", batch_x["x_cat"].shape, batch_x["x_cat"].dtype)
        print("val y:      ", batch_y.shape, batch_y.dtype)

    for batch_x in test_ds.take(1):
        print("test x_num: ", batch_x["x_num"].shape, batch_x["x_num"].dtype)
        print("test x_cat: ", batch_x["x_cat"].shape, batch_x["x_cat"].dtype)

    print("test passenger_id:", passenger_id.shape, passenger_id.dtype)


if __name__ == "__main__":
    main()
