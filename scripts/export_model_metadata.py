#!/usr/bin/env python3
"""Export human- and machine-readable metadata for the trained model.

Creates:
    models/final/class_names.json
    models/final/model_metadata.json

Usage:
    python scripts/export_model_metadata.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> Optional[Dict[str, object]]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _partition_metrics(evaluation: Optional[Dict[str, object]], name: str) -> Dict[str, object]:
    if not evaluation:
        return {}
    partitions = evaluation.get("partitions") or {}
    metrics = partitions.get(name) if isinstance(partitions, dict) else None
    if not isinstance(metrics, dict):
        return {}
    per_class = metrics.get("per_class") or {}
    mel = per_class.get("MEL", {}) if isinstance(per_class, dict) else {}
    return {
        "accuracy": metrics.get("accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "weighted_f1": metrics.get("weighted_f1"),
        "top3_accuracy": metrics.get("top3_accuracy"),
        "mel_recall": mel.get("recall") if isinstance(mel, dict) else None,
        "mel_precision": mel.get("precision") if isinstance(mel, dict) else None,
        "mean_top_score": metrics.get("mean_top_score"),
    }


def main() -> int:
    model_path = config.DEFAULT_MODEL_PATH
    if not model_path.is_file():
        raise SystemExit(f"Trained model not found at {model_path}")

    run_record = _load_json(config.MODEL_CONFIG_PATH) or {}
    evaluation = _load_json(config.RESULTS_DIR / "evaluation.json")
    threshold = _load_json(config.UNCERTAINTY_CONFIG_PATH) or {}

    classes = [
        {
            "index": index,
            "code": code,
            "name": config.LABEL_INFO[code]["name"],
            "description": config.LABEL_INFO[code]["short"],
        }
        for index, code in enumerate(config.LABEL_ORDER)
    ]
    class_names = {
        "dataset": "HAM10000",
        "num_classes": config.NUM_CLASSES,
        "label_order": list(config.LABEL_ORDER),
        "classes": classes,
    }
    class_names_path = config.FINAL_MODEL_DIR / "class_names.json"
    class_names_path.write_text(json.dumps(class_names, indent=2) + "\n", encoding="utf-8")

    metadata = {
        "model_name": "dermacheck_mobilenetv2",
        "framework": "TensorFlow/Keras",
        "architecture": (
            "MobileNetV2 (ImageNet weights) + GlobalAveragePooling2D + "
            "Dropout + Dense(7, softmax)"
        ),
        "input_shape": [int(size) for size in config.IMG_SIZE] + [3],
        "preprocessing": "MobileNetV2 preprocess_input (RGB, [-1, 1])",
        "num_classes": config.NUM_CLASSES,
        "label_order": list(config.LABEL_ORDER),
        "model_file": str(model_path.relative_to(config.PROJECT_ROOT)),
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": _sha256(model_path),
        "dataset": {
            "name": "HAM10000",
            "source": "Harvard Dataverse, doi:10.7910/DVN/DBW86T",
            "licence": "CC BY-NC 4.0",
            "split": "lesion-grouped two-stage StratifiedGroupKFold (7 then 6 folds)",
            "split_manifest": str(config.SPLIT_MANIFEST_PATH.relative_to(config.PROJECT_ROOT)),
        },
        "training": {
            "warm_start": bool(run_record.get("warm_start_from")),
            "warm_start_from": run_record.get("warm_start_from"),
            "trained_at_utc": run_record.get("trained_at_utc"),
            "duration_seconds": run_record.get("duration_seconds"),
            "train_images": run_record.get("train_images"),
            "val_images": run_record.get("val_images"),
            "test_images_not_used_during_training": run_record.get("test_images_not_used"),
            "batch_size": run_record.get("batch_size"),
            "epochs_requested": run_record.get(
                "epochs_requested",
                run_record.get("stage1_epochs_requested"),
            ),
            "epochs_ran": run_record.get(
                "epochs_ran",
                (run_record.get("stage1_epochs_ran") or 0)
                + (run_record.get("stage2_epochs_ran") or 0),
            ),
            "best_epoch": run_record.get("best_epoch"),
            "early_stopped": run_record.get("status") == "completed_early_stopped",
            "stage1_epochs_ran": run_record.get("stage1_epochs_ran"),
            "stage2_epochs_ran": run_record.get("stage2_epochs_ran"),
            "learning_rate": run_record.get(
                "learning_rate", run_record.get("stage2_learning_rate")
            ),
            "stage1_learning_rate": run_record.get("stage1_learning_rate"),
            "stage2_learning_rate": run_record.get("stage2_learning_rate"),
            "dropout": run_record.get("dropout"),
            "unfreeze_last_n_layers": run_record.get("unfreeze_last_n_layers"),
            "trainable_base_layers": run_record.get("trainable_base_layers"),
            "class_weight_power": run_record.get("class_weight_power"),
            "label_smoothing": run_record.get("label_smoothing"),
            "augmentation_strength": run_record.get("augmentation_strength"),
            "class_weights": run_record.get("class_weights"),
            "environment": run_record.get("environment"),
        },
        "uncertainty": {
            "tau": threshold.get("tau", 0.5),
            "selection_partition": "validation only",
            "selection": threshold,
        },
        "evaluation": {
            "validation": _partition_metrics(evaluation, "val"),
            "test": _partition_metrics(evaluation, "test"),
            "results_file": "evaluation/results/evaluation.json",
            "confusion_matrix_val": "evaluation/plots/confusion_matrix_val.png",
            "confusion_matrix_test": "evaluation/plots/confusion_matrix_test.png",
        },
        "exported_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    metadata_path = config.FINAL_MODEL_DIR / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {class_names_path}")
    print(f"Wrote {metadata_path}")
    print(json.dumps(metadata["evaluation"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
