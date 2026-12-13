#!/usr/bin/env python3
"""Warm-start fine-tuning from an existing DermaCheck checkpoint.

Use this after the two-stage trainer has produced a reasonable model.  It loads
the saved model, unfreezes a deeper slice of MobileNetV2, and fine-tunes with
the stronger augmentation pipeline.  The current final model is replaced only
when validation macro-F1 improves over the recorded baseline.

Example
-------
    python scripts/finetune_from_checkpoint.py \
        --checkpoint models/checkpoints/run2_final.keras \
        --baseline-val-macro-f1 0.42412848452671054
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402

from config import config  # noqa: E402
from src.data.preprocessing import build_dataset, compute_class_weights  # noqa: E402
from src.data.splitting import load_manifest  # noqa: E402
from src.model.architecture import (  # noqa: E402
    compile_model,
    configure_fine_tuning,
    set_global_seed,
)
from src.model.train import _attach_paths, _callbacks  # noqa: E402
from src.utils.logging_config import get_logger  # noqa: E402
from src.utils.metrics import plot_training_history, save_json  # noqa: E402

LOGGER = get_logger("dermacheck.finetune")


def _last_metrics(history) -> dict:
    return {
        key: float(value[-1])
        for key, value in history.history.items()
        if isinstance(value, list) and value
    }


def _tf_version() -> str:
    try:
        import tensorflow as tf

        return tf.__version__
    except Exception:  # pragma: no cover
        return "unavailable"


def finetune(
    checkpoint: Path,
    manifest_path: Path = config.SPLIT_MANIFEST_PATH,
    *,
    model_output: Path = config.DEFAULT_MODEL_PATH,
    epochs: int = 12,
    batch_size: int = 8,
    learning_rate: float = 2e-5,
    unfreeze_last_n: int = 60,
    class_weight_power: float = 0.5,
    label_smoothing: float = 0.05,
    patience: int = 4,
    reduce_lr_patience: int = 2,
    baseline_val_macro_f1: float = 0.42412848452671054,
    min_improvement: float = 0.001,
    augmentation_strength: str = "standard",
) -> dict:
    """Fine-tune ``checkpoint`` and select it only if validation improves."""

    from tensorflow.keras.models import load_model

    from src.model.keras_metrics import MacroF1

    started = time.time()
    set_global_seed(config.RANDOM_SEED)

    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    manifest = load_manifest(manifest_path)
    frame = _attach_paths(manifest)
    train_frame = frame.loc[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame.loc[frame["split"] == "val"].reset_index(drop=True)
    if train_frame.empty or val_frame.empty:
        raise ValueError("Training and validation partitions must both be non-empty")

    LOGGER.info(
        "Warm-starting from %s; training on %d images, validating on %d",
        checkpoint,
        len(train_frame),
        len(val_frame),
    )
    train_dataset = build_dataset(
        train_frame,
        training=True,
        batch_size=batch_size,
        seed=config.RANDOM_SEED,
        augmentation_strength=augmentation_strength,
    )
    val_dataset = build_dataset(val_frame, training=False, batch_size=batch_size)

    model = load_model(
        str(checkpoint), compile=False, custom_objects={"MacroF1": MacroF1}
    )
    trainable_base_layers = configure_fine_tuning(model, unfreeze_last_n)
    compile_model(model, learning_rate=learning_rate, label_smoothing=label_smoothing)
    LOGGER.info(
        "Fine-tuning with %d trainable base layers at lr=%g",
        trainable_base_layers,
        learning_rate,
    )

    class_weights = compute_class_weights(
        train_frame["label_index"].tolist(), power=class_weight_power
    )

    run_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    best_checkpoint = config.CHECKPOINT_DIR / f"warmstart_{run_tag}.keras"
    history_csv = config.RESULTS_DIR / f"history_warmstart_{run_tag}.csv"

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=_callbacks(
            best_checkpoint, history_csv, patience, reduce_lr_patience
        ),
        verbose=2,
    )

    best_val = max(float(v) for v in history.history.get("val_macro_f1", [0.0]))
    selected = best_val > float(baseline_val_macro_f1) + float(min_improvement)

    model_output = Path(model_output)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    if selected:
        best_model = load_model(
            str(best_checkpoint), compile=False, custom_objects={"MacroF1": MacroF1}
        )
        best_model.save(model_output)
        plots = plot_training_history(history_csv, config.PLOTS_DIR)
        LOGGER.info(
            "Warm-start improved validation macro-F1 %.4f -> %.4f; saved %s",
            baseline_val_macro_f1,
            best_val,
            model_output,
        )
    else:
        plots = plot_training_history(
            history_csv, config.PLOTS_DIR / f"warmstart_{run_tag}"
        )
        LOGGER.info(
            "Warm-start did not improve validation macro-F1 %.4f (best %.4f); "
            "keeping existing final model",
            baseline_val_macro_f1,
            best_val,
        )

    record = {
        "status": "completed" if selected else "completed_not_selected",
        "selected": bool(selected),
        "warm_start_from": str(checkpoint),
        "model_path": str(model_output) if selected else str(config.DEFAULT_MODEL_PATH),
        "best_checkpoint": str(best_checkpoint),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "duration_seconds": round(time.time() - started, 1),
        "split_manifest": str(manifest_path),
        "train_images": int(len(train_frame)),
        "val_images": int(len(val_frame)),
        "test_images_not_used": int((frame["split"] == "test").sum()),
        "batch_size": batch_size,
        "epochs_requested": epochs,
        "epochs_ran": len(history.history.get("loss", [])),
        "learning_rate": learning_rate,
        "unfreeze_last_n_layers": unfreeze_last_n,
        "trainable_base_layers": trainable_base_layers,
        "class_weight_power": class_weight_power,
        "label_smoothing": label_smoothing,
        "augmentation_strength": augmentation_strength,
        "class_weights": {str(k): v for k, v in class_weights.items()},
        "baseline_val_macro_f1": float(baseline_val_macro_f1),
        "best_val_macro_f1": best_val,
        "final_epoch_metrics": _last_metrics(history),
        "history_files": [str(history_csv)],
        "plots": [str(p) for p in plots],
        "random_seed": config.RANDOM_SEED,
        "label_order": list(config.LABEL_ORDER),
        "environment": {
            "python": platform.python_version(),
            "tensorflow": _tf_version(),
            "platform": platform.platform(),
        },
    }

    record_path = config.RESULTS_DIR / "model_config_warmstart.json"
    save_json(record, record_path)
    if selected:
        save_json(record, config.MODEL_CONFIG_PATH)
    return record


def main(argv: Optional[Iterable[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Warm-start fine-tuning from an existing DermaCheck model"
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.CHECKPOINT_DIR / "run2_final.keras",
    )
    parser.add_argument("--manifest", type=Path, default=config.SPLIT_MANIFEST_PATH)
    parser.add_argument("--model-output", type=Path, default=config.DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--unfreeze-last-n", type=int, default=20)
    parser.add_argument("--class-weight-power", type=float, default=0.5)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--reduce-lr-patience", type=int, default=2)
    parser.add_argument(
        "--baseline-val-macro-f1",
        type=float,
        default=0.42412848452671054,
    )
    parser.add_argument("--min-improvement", type=float, default=0.001)
    parser.add_argument(
        "--augmentation-strength",
        choices=("standard", "strong"),
        default="standard",
        help="Use the two-stage trainer's augmentation or the stronger variant.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    record = finetune(
        checkpoint=args.checkpoint,
        manifest_path=args.manifest,
        model_output=args.model_output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        unfreeze_last_n=args.unfreeze_last_n,
        class_weight_power=args.class_weight_power,
        label_smoothing=args.label_smoothing,
        patience=args.patience,
        reduce_lr_patience=args.reduce_lr_patience,
        baseline_val_macro_f1=args.baseline_val_macro_f1,
        min_improvement=args.min_improvement,
        augmentation_strength=args.augmentation_strength,
    )
    print(json.dumps(record, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
