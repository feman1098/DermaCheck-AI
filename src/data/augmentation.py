"""Training-only image augmentation.

Augmentation is applied to the training pipeline only.  Validation and test
images are never flipped, rotated, brightened or resampled.

Vertical flipping is enabled because dermatoscopic images have no canonical
up direction; the maintainers verified visually that vertical flips keep lesions
plausible (see docs/methodology.md).
"""

from __future__ import annotations

from typing import Tuple


def build_augmentation(seed: int | None = None, strength: str = "standard"):
    """Return a Keras augmentation block for training batches.

    ``standard`` is the pipeline used for the two-stage trainer.  ``strong``
    adds zoom, translation and contrast for warm-start fine-tuning experiments.
    """

    import tensorflow as tf
    from tensorflow.keras import layers

    if strength not in {"standard", "strong"}:
        raise ValueError("augmentation strength must be 'standard' or 'strong'")

    layers_list = [
        layers.RandomFlip("horizontal", seed=seed),
        layers.RandomFlip("vertical", seed=seed),
    ]
    if strength == "strong":
        layers_list.extend(
            [
                layers.RandomRotation(0.10, fill_mode="reflect", seed=seed),
                layers.RandomZoom(
                    height_factor=0.15,
                    width_factor=0.15,
                    fill_mode="reflect",
                    seed=seed,
                ),
                layers.RandomTranslation(
                    height_factor=0.08,
                    width_factor=0.08,
                    fill_mode="reflect",
                    seed=seed,
                ),
                layers.RandomContrast(0.15, seed=seed),
                layers.RandomBrightness(
                    0.10, value_range=(-1.0, 1.0), seed=seed
                ),
            ]
        )
    else:
        layers_list.extend(
            [
                layers.RandomRotation(0.05, fill_mode="reflect", seed=seed),
                layers.RandomBrightness(
                    0.08, value_range=(-1.0, 1.0), seed=seed
                ),
            ]
        )
    return tf.keras.Sequential(layers_list, name="training_augmentation")


def augmentation_summary(strength: str = "standard") -> Tuple[str, ...]:
    """Human-readable description used in the report and UI."""

    if strength == "strong":
        return (
            "Random horizontal flip",
            "Random vertical flip",
            "Rotation (±~36°)",
            "Random zoom (up to 15%)",
            "Random translation (up to 8%)",
            "Random contrast (±15%)",
            "Brightness adjustment (±0.10 in the [-1, 1] range)",
        )
    return (
        "Random horizontal flip",
        "Random vertical flip",
        "Small rotation (±~18°)",
        "Brightness adjustment (±0.08 in the [-1, 1] range)",
    )
