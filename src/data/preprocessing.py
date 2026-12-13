"""Image preprocessing and tf.data pipelines.

Preprocessing rules:
* images are decoded with Pillow/tf.io, converted to RGB and resized to 224x224;
* pixel scaling uses ``keras.applications.mobilenet_v2.preprocess_input`` so
  values land in [-1, 1] as required by MobileNetV2;
* augmentation is applied **only** to the training dataset;
* validation and test datasets are never shuffled, augmented or resampled.

TensorFlow is imported lazily so that pure-Python helpers (used by the app's
image validator and the unit tests) work without TensorFlow installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from PIL import Image

from config import config
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.preprocessing")


def load_image(
    path: Path | str | bytes, size: Tuple[int, int] = config.IMG_SIZE
) -> np.ndarray:
    """Load an image from a path or raw bytes and return an RGB uint8 array."""

    if isinstance(path, (bytes, bytearray)):
        from io import BytesIO

        source: object = BytesIO(bytes(path))
    else:
        source = str(path)
    with Image.open(source) as image:
        image = image.convert("RGB")
        image = image.resize(size, Image.Resampling.BILINEAR)
        array = np.asarray(image, dtype=np.uint8)
    return array


def preprocess_image_array(array: np.ndarray) -> np.ndarray:
    """Scale a uint8 RGB array to the MobileNetV2 range [-1, 1]."""

    if array.ndim != 3 or array.shape[-1] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {array.shape}")
    try:
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        return preprocess_input(array.astype(np.float32))
    except Exception:  # TensorFlow absent: identical formula, done manually
        return (array.astype(np.float32) / 127.5) - 1.0


def preprocess_image(path: Path | str | bytes) -> np.ndarray:
    """Convenience helper: load + resize + MobileNetV2 scaling."""

    return preprocess_image_array(load_image(path))


def compute_class_weights(
    labels: Sequence[int], power: float = 1.0
) -> Dict[int, float]:
    """Class weights for the training partition only.

    ``power=1.0`` returns sklearn's balanced weights.  Values below 1.0 soften
    the correction for very rare classes, which reduces the risk of the model
    collapsing all rare predictions onto a single class.
    """

    from sklearn.utils.class_weight import compute_class_weight

    if power <= 0:
        raise ValueError("class-weight power must be positive")
    labels_array = np.asarray(labels)
    present = np.unique(labels_array)
    weights = compute_class_weight(
        class_weight="balanced", classes=present, y=labels_array
    )
    if power != 1.0:
        weights = np.power(weights, float(power))
        weights = weights / float(np.mean(weights))
    return {int(label): float(weight) for label, weight in zip(present, weights)}


def _decode_and_prepare(path: "object", label: int, img_size: Tuple[int, int]):
    import tensorflow as tf

    image = tf.io.read_file(path)
    image = tf.io.decode_jpeg(image, channels=3)
    image = tf.image.resize(image, img_size, method="bilinear")
    image = tf.cast(image, tf.float32)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, tf.one_hot(label, config.NUM_CLASSES)


def build_dataset(
    frame: pd.DataFrame,
    *,
    training: bool = False,
    batch_size: int = config.TRAIN_CONFIG.batch_size,
    img_size: Tuple[int, int] = config.IMG_SIZE,
    seed: int = config.RANDOM_SEED,
    shuffle_buffer: int = 1000,
    cache: bool = False,
    augmentation_strength: str = "standard",
):
    """Create a ``tf.data.Dataset`` for one partition.

    Parameters
    ----------
    frame:
        Must contain ``image_path`` and ``label_index``.
    training:
        When True, applies training-only augmentation and shuffling.
    """

    import tensorflow as tf

    if len(frame) == 0:
        raise ValueError("Cannot build a dataset from an empty partition")
    paths = frame["image_path"].astype(str).to_numpy()
    labels = frame["label_index"].astype(np.int32).to_numpy()

    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        dataset = dataset.shuffle(
            buffer_size=min(shuffle_buffer, max(len(frame), 1)),
            seed=seed,
            reshuffle_each_iteration=True,
        )
    dataset = dataset.map(
        lambda path, label: _decode_and_prepare(path, label, img_size),
        num_parallel_calls=tf.data.AUTOTUNE,
    )
    if training:
        from src.data.augmentation import build_augmentation

        augmenter = build_augmentation(strength=augmentation_strength)
        dataset = dataset.map(
            lambda image, label: (augmenter(image, training=True), label),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    if cache:
        dataset = dataset.cache()
    dataset = dataset.batch(batch_size)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def dataset_from_arrays(
    images: np.ndarray,
    labels: Sequence[int],
    *,
    batch_size: int = config.TRAIN_CONFIG.batch_size,
    training: bool = False,
):
    """In-memory dataset builder used by tests and small demos."""

    import tensorflow as tf

    images = np.asarray(images, dtype=np.float32)
    labels_array = np.asarray(labels, dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((images, labels_array))
    if training:
        dataset = dataset.shuffle(min(len(images), 1000), seed=config.RANDOM_SEED)
    dataset = dataset.map(
        lambda image, label: (image, tf.one_hot(label, config.NUM_CLASSES))
    )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
