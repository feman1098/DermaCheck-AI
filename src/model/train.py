"""Two-stage MobileNetV2 training (offline; never run at app startup).

Stage 1 — frozen ImageNet base, train the new head with class-weighted loss.
Stage 2 — unfreeze the top ``N`` base layers (BatchNorm stays frozen), fine-tune
with a low learning rate, early stopping on validation macro-F1.

Usage
-----
    python scripts/train_model.py                 # real two-stage training
    python scripts/train_model.py --smoke-test    # tiny pipeline verification

A smoke-test run is explicitly labelled and can never overwrite the final
model path.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd

from config import config
from src.data.preprocessing import build_dataset, compute_class_weights
from src.data.splitting import load_manifest
from src.utils.logging_config import get_logger
from src.utils.metrics import plot_training_history, save_json

LOGGER = get_logger("dermacheck.train")


def _attach_paths(manifest: pd.DataFrame) -> pd.DataFrame:
    frame = manifest.copy()
    frame["image_path"] = [
        str(config.IMAGES_DIR / f"{image_id}.jpg") for image_id in frame["image_id"]
    ]
    existing = frame["image_path"].map(lambda p: Path(p).is_file())
    missing = int((~existing).sum())
    if missing:
        LOGGER.warning(
            "%d image files in the manifest were not found and will be skipped.",
            missing,
        )
    frame = frame.loc[existing].reset_index(drop=True)
    if frame.empty:
        raise FileNotFoundError(
            "No images found. Download HAM10000 into data/raw/ham10000/images "
            "first (see data/README.md)."
        )
    return frame


def _limit_per_class(frame: pd.DataFrame, limit: int) -> pd.DataFrame:
    return (
        frame.groupby("label", group_keys=False)
        .apply(lambda group: group.sample(n=min(len(group), limit), random_state=config.RANDOM_SEED))
        .reset_index(drop=True)
    )


def _callbacks(
    checkpoint_path: Path,
    csv_path: Path,
    patience: int,
    reduce_lr_patience: int,
):
    from tensorflow.keras import callbacks

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_macro_f1",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        callbacks.EarlyStopping(
            monitor="val_macro_f1",
            mode="max",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            mode="min",
            factor=0.5,
            patience=reduce_lr_patience,
            min_lr=1e-7,
            verbose=1,
        ),
        callbacks.CSVLogger(str(csv_path), append=False),
        callbacks.TerminateOnNaN(),
    ]


def train(
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    *,
    model_output: Path = config.DEFAULT_MODEL_PATH,
    stage1_epochs: int = config.TRAIN_CONFIG.stage1_epochs,
    stage2_epochs: int = config.TRAIN_CONFIG.stage2_epochs,
    batch_size: int = config.TRAIN_CONFIG.batch_size,
    stage1_lr: float = config.TRAIN_CONFIG.stage1_learning_rate,
    stage2_lr: float = config.TRAIN_CONFIG.stage2_learning_rate,
    dropout: float = config.TRAIN_CONFIG.dropout,
    unfreeze_last_n: int = config.TRAIN_CONFIG.unfreeze_last_n_layers,
    patience: int = config.TRAIN_CONFIG.early_stopping_patience,
    class_weight_power: float = 0.5,
    label_smoothing: float = 0.05,
    fine_tune: bool = True,
    smoke_test: bool = False,
    limit_per_class: Optional[int] = None,
    dry_run: bool = False,
) -> Dict[str, object]:
    """Train the model and return a machine-readable run record."""

    from src.model.architecture import (
        build_model,
        compile_model,
        configure_fine_tuning,
        set_global_seed,
    )

    started = time.time()
    set_global_seed(config.RANDOM_SEED)

    manifest = load_manifest(manifest_path)
    frame = _attach_paths(manifest)
    if limit_per_class:
        frame = _limit_per_class(frame, limit_per_class)

    train_frame = frame.loc[frame["split"] == "train"]
    val_frame = frame.loc[frame["split"] == "val"]
    if train_frame.empty or val_frame.empty:
        raise ValueError("Training and validation partitions must both be non-empty")

    LOGGER.info(
        "Training on %d images, validating on %d images", len(train_frame), len(val_frame)
    )
    train_dataset = build_dataset(
        train_frame, training=True, batch_size=batch_size, seed=config.RANDOM_SEED
    )
    val_dataset = build_dataset(val_frame, training=False, batch_size=batch_size)

    if dry_run:
        batch = next(iter(train_dataset))
        return {
            "status": "dry_run",
            "train_images": int(len(train_frame)),
            "val_images": int(len(val_frame)),
            "batch_image_shape": list(batch[0].shape),
            "batch_label_shape": list(batch[1].shape),
        }

    class_weights = compute_class_weights(
        train_frame["label_index"].tolist(), power=class_weight_power
    )
    LOGGER.info(
        "Class weights (power=%.2f): %s", class_weight_power, class_weights
    )

    model = build_model(
        dropout=dropout,
        weights="imagenet",
        trainable_base=False,
    )
    compile_model(model, learning_rate=stage1_lr, label_smoothing=label_smoothing)

    run_tag = "smoke_test" if smoke_test else datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    checkpoint_1 = config.CHECKPOINT_DIR / f"stage1_{run_tag}.keras"
    checkpoint_2 = config.CHECKPOINT_DIR / f"stage2_{run_tag}.keras"
    history_1 = config.RESULTS_DIR / f"history_stage1_{run_tag}.csv"
    history_2 = config.RESULTS_DIR / f"history_stage2_{run_tag}.csv"

    LOGGER.info("Stage 1: training the classification head (%d epochs)", stage1_epochs)
    history_stage1 = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=stage1_epochs,
        class_weight=class_weights,
        callbacks=_callbacks(checkpoint_1, history_1, patience, 1),
        verbose=2,
    )

    from tensorflow.keras.models import load_model

    from src.model.keras_metrics import MacroF1

    best_stage1 = checkpoint_1 if checkpoint_1.exists() else None
    if best_stage1 is not None:
        model = load_model(
            str(best_stage1), compile=False, custom_objects={"MacroF1": MacroF1}
        )
        LOGGER.info("Restored best stage-1 checkpoint %s", best_stage1.name)

    history_stage2 = None
    trainable_base_layers = 0
    if fine_tune and stage2_epochs > 0:
        trainable_base_layers = configure_fine_tuning(model, unfreeze_last_n)
        LOGGER.info(
            "Stage 2: fine-tuning with %d trainable base layers", trainable_base_layers
        )
        compile_model(model, learning_rate=stage2_lr, label_smoothing=label_smoothing)
        initial_epoch = len(history_stage1.history.get("loss", []))
        history_stage2 = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=initial_epoch + stage2_epochs,
            initial_epoch=initial_epoch,
            class_weight=class_weights,
            callbacks=_callbacks(checkpoint_2, history_2, patience, 1),
            verbose=2,
        )

    def _best(history) -> float:
        values = history.history.get("val_macro_f1", []) if history is not None else []
        return max(float(v) for v in values) if values else float("-inf")

    stage1_best = _best(history_stage1)
    stage2_best = _best(history_stage2)
    if checkpoint_2.exists() and stage2_best > stage1_best:
        best_model_path = checkpoint_2
        selected_stage = "stage2"
    else:
        best_model_path = checkpoint_1
        selected_stage = "stage1"
    if not best_model_path.exists():  # pragma: no cover - defensive
        raise RuntimeError("Training finished without producing a checkpoint")
    model = load_model(
        str(best_model_path), compile=False, custom_objects={"MacroF1": MacroF1}
    )

    model_output = Path(model_output)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_output)

    history_paths = [str(path) for path in (history_1, history_2) if Path(path).exists()]
    for path in history_paths:
        plot_training_history(Path(path), config.PLOTS_DIR)

    final_train_metrics = {
        key: float(value[-1])
        for key, value in history_stage1.history.items()
        if isinstance(value, list) and value
    }
    if history_stage2 is not None:
        final_train_metrics.update(
            {
                f"stage2_{key}": float(value[-1])
                for key, value in history_stage2.history.items()
                if isinstance(value, list) and value
            }
        )

    record: Dict[str, object] = {
        "status": "completed",
        "smoke_test": bool(smoke_test),
        "model_path": str(model_output),
        "best_checkpoint": str(best_model_path),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - started, 1),
        "split_manifest": str(manifest_path),
        "train_images": int(len(train_frame)),
        "val_images": int(len(val_frame)),
        "test_images_not_used": int((frame["split"] == "test").sum()),
        "limit_per_class": limit_per_class,
        "batch_size": batch_size,
        "stage1_epochs_requested": stage1_epochs,
        "stage2_epochs_requested": stage2_epochs,
        "stage1_epochs_ran": len(history_stage1.history.get("loss", [])),
        "stage2_epochs_ran": len(history_stage2.history.get("loss", []))
        if history_stage2 is not None
        else 0,
        "stage1_learning_rate": stage1_lr,
        "stage2_learning_rate": stage2_lr,
        "dropout": dropout,
        "unfreeze_last_n_layers": unfreeze_last_n,
        "trainable_base_layers": trainable_base_layers,
        "selected_stage": selected_stage,
        "stage1_best_val_macro_f1": None if stage1_best == float("-inf") else stage1_best,
        "stage2_best_val_macro_f1": None if stage2_best == float("-inf") else stage2_best,
        "class_weight_power": class_weight_power,
        "label_smoothing": label_smoothing,
        "class_weights": {str(k): v for k, v in class_weights.items()},
        "final_epoch_metrics": final_train_metrics,
        "history_files": history_paths,
        "random_seed": config.RANDOM_SEED,
        "label_order": list(config.LABEL_ORDER),
        "environment": {
            "python": platform.python_version(),
            "tensorflow": _tf_version(),
            "platform": platform.platform(),
        },
    }

    config_path = (
        config.RESULTS_DIR / "smoke_test_config.json"
        if smoke_test
        else config.MODEL_CONFIG_PATH
    )
    save_json(record, config_path)
    LOGGER.info("Saved model to %s and run record to %s", model_output, config_path)
    return record


def _tf_version() -> str:
    try:
        import tensorflow as tf

        return tf.__version__
    except Exception:  # pragma: no cover
        return "unavailable"


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train DermaCheck AI MobileNetV2")
    parser.add_argument("--manifest", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument("--model-output", type=Path, default=config.DEFAULT_MODEL_PATH)
    parser.add_argument("--stage1-epochs", type=int, default=config.TRAIN_CONFIG.stage1_epochs)
    parser.add_argument("--stage2-epochs", type=int, default=config.TRAIN_CONFIG.stage2_epochs)
    parser.add_argument("--batch-size", type=int, default=config.TRAIN_CONFIG.batch_size)
    parser.add_argument("--stage1-lr", type=float, default=config.TRAIN_CONFIG.stage1_learning_rate)
    parser.add_argument("--stage2-lr", type=float, default=config.TRAIN_CONFIG.stage2_learning_rate)
    parser.add_argument("--dropout", type=float, default=config.TRAIN_CONFIG.dropout)
    parser.add_argument(
        "--unfreeze-last-n",
        type=int,
        default=config.TRAIN_CONFIG.unfreeze_last_n_layers,
    )
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.5,
        help="Power applied to balanced class weights (0.5 = gentler).",
    )
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.05,
        help="Label smoothing used in both training stages.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=config.TRAIN_CONFIG.early_stopping_patience,
        help="Early-stopping patience in epochs.",
    )
    parser.add_argument("--no-finetune", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="One-epoch, small-subset pipeline check; never writes the final model.",
    )
    parser.add_argument("--limit-per-class", type=int, default=None)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.smoke_test:
        args.stage1_epochs = 1
        args.stage2_epochs = 1
        args.limit_per_class = args.limit_per_class or 8
        args.model_output = config.CHECKPOINT_DIR / "smoke_test.keras"
        LOGGER.warning(
            "SMOKE TEST MODE: results are not valid model-performance results."
        )

    record = train(
        manifest_path=args.manifest,
        model_output=args.model_output,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        batch_size=args.batch_size,
        stage1_lr=args.stage1_lr,
        stage2_lr=args.stage2_lr,
        dropout=args.dropout,
        unfreeze_last_n=args.unfreeze_last_n,
        patience=args.patience,
        class_weight_power=args.class_weight_power,
        label_smoothing=args.label_smoothing,
        fine_tune=not args.no_finetune,
        smoke_test=args.smoke_test,
        limit_per_class=args.limit_per_class,
        dry_run=args.dry_run,
    )
    print(json.dumps(record, indent=2, default=str)[:4000])
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
