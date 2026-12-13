#!/usr/bin/env python3
"""Inspect and validate the real HAM10000 dataset.

This script does not modify the downloaded images. It validates every file,
records dimensions/formats, detects exact duplicates, verifies the lesion-
grouped split, and writes:

    data/processed/metadata_clean.csv
    data/processed/metadata_summary.json
    data/splits/split_manifest_validated.csv
    evaluation/results/dataset_inspection.json
    docs/dataset_report.md

Usage:
    python scripts/inspect_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import config  # noqa: E402
from src.data.metadata import (  # noqa: E402
    attach_image_paths,
    clean_metadata,
    class_distribution,
    load_raw_metadata,
)


def _md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_file(row: Dict[str, object]) -> Dict[str, object]:
    from PIL import Image

    path = Path(str(row["image_path"]))
    record = dict(row)
    record.update(
        {
            "exists": path.is_file(),
            "readable": False,
            "width": None,
            "height": None,
            "format": None,
            "mode": None,
            "md5": None,
            "error": None,
        }
    )
    if not path.is_file():
        return record
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            width, height = image.size
            record.update(
                {
                    "readable": True,
                    "width": int(width),
                    "height": int(height),
                    "format": image.format,
                    "mode": image.mode,
                }
            )
        record["md5"] = _md5(path)
    except Exception as exc:  # noqa: BLE001 - corrupted files are data
        record["error"] = f"{type(exc).__name__}: {exc}"
    return record


def inspect() -> int:
    raw = load_raw_metadata()
    cleaned, issues = clean_metadata(raw)
    cleaned = attach_image_paths(cleaned)

    manifest = pd.read_csv(config.SPLIT_MANIFEST_PATH)
    missing_from_manifest = set(cleaned["image_id"]) - set(manifest["image_id"])
    if missing_from_manifest:
        raise SystemExit(
            "The split manifest is missing "
            f"{len(missing_from_manifest)} cleaned images; regenerate it with "
            "`python -m src.data.splitting` before inspecting."
        )
    cleaned = cleaned.merge(
        manifest[["image_id", "split"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )
    if cleaned["split"].isna().any():
        raise SystemExit("Some images are not assigned to a split.")
    unknown_splits = set(cleaned["split"].unique()) - set(config.SPLIT_NAMES)
    if unknown_splits:
        raise SystemExit(f"Unknown split names: {sorted(unknown_splits)}")

    rows = cleaned.to_dict(orient="records")
    with ThreadPoolExecutor(max_workers=8) as executor:
        inspected = list(executor.map(_inspect_file, rows))
    frame = pd.DataFrame(inspected)

    missing = frame.loc[~frame["exists"]]
    unreadable = frame.loc[frame["exists"] & ~frame["readable"]]
    usable = frame.loc[frame["exists"] & frame["readable"]].copy()

    dimensions = Counter(
        (int(w), int(h)) for w, h in zip(usable["width"], usable["height"])
    )
    formats = Counter(str(value) for value in usable["format"])
    modes = Counter(str(value) for value in usable["mode"])

    hash_groups = usable.groupby("md5")["image_id"].apply(list)
    duplicate_groups = hash_groups[hash_groups.map(len) > 1]
    duplicate_hash_to_splits: Dict[str, List[str]] = {}
    cross_split_duplicates: List[Dict[str, object]] = []
    for digest, image_ids in duplicate_groups.items():
        subset = usable.loc[usable["md5"] == digest]
        splits = sorted(subset["split"].unique().tolist())
        duplicate_hash_to_splits[str(digest)] = splits
        if len(splits) > 1:
            cross_split_duplicates.append(
                {
                    "md5": digest,
                    "image_ids": image_ids[:10],
                    "splits": splits,
                }
            )

    # Exclude unusable files and cross-split exact duplicates from the
    # reproducible training manifest. Originals are never deleted.
    keep_ids = set(usable["image_id"])
    split_priority = {"train": 0, "val": 1, "test": 2}
    for group in cross_split_duplicates:
        subset = usable.loc[usable["md5"] == group["md5"]].copy()
        subset["_priority"] = subset["split"].map(split_priority).fillna(9)
        subset = subset.sort_values(["_priority", "image_id"])
        keep_ids -= set(subset["image_id"].iloc[1:])

    validated = frame.loc[frame["image_id"].isin(keep_ids)].copy()
    validated = validated[
        ["image_id", "lesion_id", "label", "split"]
    ].rename(columns={"label": "diagnosis"})
    validated_path = config.SPLIT_MANIFEST_PATH.with_name(
        "split_manifest_validated.csv"
    )
    validated.to_csv(validated_path, index=False)

    per_class = (
        usable.groupby("label")
        .agg(images=("image_id", "count"), lesions=("lesion_id", "nunique"))
        .reindex(list(config.LABEL_ORDER))
        .fillna(0)
        .astype(int)
    )
    per_class["percentage"] = (
        per_class["images"] / max(int(per_class["images"].sum()), 1) * 100
    ).round(2)
    per_class["name"] = [
        config.LABEL_INFO[code]["name"] for code in per_class.index
    ]

    split_counts = (
        pd.crosstab(validated["diagnosis"], validated["split"])
        .reindex(list(config.LABEL_ORDER))
        .fillna(0)
        .astype(int)
    )
    for split_name in config.SPLIT_NAMES:
        if split_name not in split_counts:
            split_counts[split_name] = 0
    split_counts = split_counts[list(config.SPLIT_NAMES)]

    lesion_overlap = int(
        (validated.groupby("lesion_id")["split"].nunique() > 1).sum()
    )
    images_per_lesion = usable.groupby("lesion_id").size()

    max_class = int(per_class["images"].max())
    min_class = int(per_class["images"].min())
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": "HAM10000",
        "source": "Harvard Dataverse, doi:10.7910/DVN/DBW86T",
        "licence": "CC BY-NC 4.0",
        "raw_metadata_rows": int(len(raw)),
        "cleaned_rows": int(len(cleaned)),
        "usable_images": int(len(usable)),
        "excluded_images": int(len(frame) - len(usable)),
        "missing_files": int(len(missing)),
        "unreadable_files": int(len(unreadable)),
        "unique_lesions": int(usable["lesion_id"].nunique()),
        "num_classes": int(usable["label"].nunique()),
        "class_distribution": per_class.reset_index().rename(
            columns={"index": "label"}
        ).to_dict(orient="records"),
        "class_imbalance": {
            "largest": max_class,
            "smallest": min_class,
            "largest_to_smallest_ratio": round(max_class / max(min_class, 1), 2),
            "majority_class": str(per_class["images"].idxmax()),
            "majority_percentage": float(per_class["percentage"].max()),
        },
        "dimensions": [
            {"width": w, "height": h, "count": int(c)}
            for (w, h), c in dimensions.most_common(20)
        ],
        "formats": {str(k): int(v) for k, v in formats.items()},
        "modes": {str(k): int(v) for k, v in modes.items()},
        "images_per_lesion": {
            "mean": round(float(images_per_lesion.mean()), 3),
            "max": int(images_per_lesion.max()),
            "lesions_with_multiple_images": int((images_per_lesion > 1).sum()),
        },
        "duplicate_image_ids_removed": int(issues["duplicate_image_ids"]),
        "unknown_diagnosis_removed": int(issues["unknown_diagnosis"]),
        "missing_lesion_ids_reassigned": int(issues["missing_lesion_id"]),
        "exact_duplicate_groups": int(len(duplicate_groups)),
        "exact_duplicate_extra_files": int(
            sum(len(group) - 1 for group in duplicate_groups)
        ),
        "cross_split_duplicate_groups": len(cross_split_duplicates),
        "cross_split_duplicate_examples": cross_split_duplicates[:10],
        "split_verification": {
            "lesion_overlap": lesion_overlap,
            "images_assigned_once": bool(
                validated["image_id"].is_unique and not validated["split"].isna().any()
            ),
            "total_images": int(len(validated)),
            "total_lesions": int(validated["lesion_id"].nunique()),
            "per_split": {
                split_name: {
                    "images": int((validated["split"] == split_name).sum()),
                    "lesions": int(
                        validated.loc[
                            validated["split"] == split_name, "lesion_id"
                        ].nunique()
                    ),
                }
                for split_name in config.SPLIT_NAMES
            },
            "per_class_per_split": split_counts.to_dict(orient="index"),
            "duplicates_excluded_from_manifest": int(len(frame) - len(validated)),
        },
        "cleaning_actions": [
            "Dropped duplicate image_id rows in the metadata.",
            "Dropped rows whose diagnosis code is outside the seven classes.",
            "Assigned a unique lesion group to rows with a missing lesion_id.",
            "Excluded missing or unreadable image files from the training manifest.",
            "Excluded extra copies of exact duplicate files that spanned splits.",
            "Kept every original image file unchanged on disk.",
            "Converted images to RGB and resized to 224x224 at load time.",
            "Applied MobileNetV2 [-1, 1] scaling in the data pipeline.",
            "Applied augmentation only to the training partition.",
            "Did not relabel images: reliable image-level label verification requires expert review.",
            "Did not generate synthetic images.",
        ],
        "validated_manifest": str(validated_path),
        "original_manifest": str(config.SPLIT_MANIFEST_PATH),
    }

    config.PROCESSED_METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(config.PROCESSED_METADATA_PATH, index=False)
    summary_path = config.PROCESSED_METADATA_PATH.with_name("metadata_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    results_path = config.RESULTS_DIR / "dataset_inspection.json"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Dataset inspection and cleaning report",
        "",
        f"Generated: {summary['generated_at_utc']}",
        "",
        "## Source and licence",
        "",
        f"- Dataset: {summary['dataset']}",
        f"- Source: {summary['source']}",
        f"- Licence: {summary['licence']}",
        "",
        "## Original dataset",
        "",
        f"- Metadata rows: **{summary['raw_metadata_rows']}**",
        f"- Images usable: **{summary['usable_images']}**",
        f"- Unique lesions: **{summary['unique_lesions']}**",
        f"- Classes: **{summary['num_classes']}**",
        "",
        "### Images per category",
        "",
        "| Code | Category | Images | Lesions | % |",
        "|---|---|---|---|---|",
    ]
    for row in per_class.reset_index().to_dict(orient="records"):
        lines.append(
            f"| {row['label']} | {row['name']} | {int(row['images'])} | "
            f"{int(row['lesions'])} | {row['percentage']:.2f} |"
        )
    lines += [
        "",
        "## Problems identified",
        "",
        f"- Missing image files: **{summary['missing_files']}**",
        f"- Unreadable/corrupted files: **{summary['unreadable_files']}**",
        f"- Duplicate metadata image IDs removed: **{summary['duplicate_image_ids_removed']}**",
        f"- Unknown diagnosis codes removed: **{summary['unknown_diagnosis_removed']}**",
        f"- Rows with missing lesion_id reassigned: **{summary['missing_lesion_ids_reassigned']}**",
        f"- Exact duplicate file groups: **{summary['exact_duplicate_groups']}** "
        f"({summary['exact_duplicate_extra_files']} extra files)",
        f"- Exact duplicate groups spanning splits: "
        f"**{summary['cross_split_duplicate_groups']}**",
        "",
        "No image-level relabelling was performed. Establishing that an image is",
        "incorrectly labelled requires expert dermatological review; automated",
        "metadata checks cannot establish it reliably.",
        "",
        "## Class imbalance",
        "",
        f"- Largest class: **{summary['class_imbalance']['majority_class']}** "
        f"({summary['class_imbalance']['largest']} images, "
        f"{summary['class_imbalance']['majority_percentage']:.2f}%).",
        f"- Largest:smallest ratio: "
        f"**{summary['class_imbalance']['largest_to_smallest_ratio']}:1**.",
        "- Mitigation: balanced class weights and macro-F1 monitoring.",
        "",
        "## Image properties",
        "",
        f"- Formats: `{summary['formats']}`",
        f"- Colour modes: `{summary['modes']}`",
        "- Most common dimensions:",
    ]
    for row in summary["dimensions"][:10]:
        lines.append(
            f"  - {row['width']}×{row['height']}: {row['count']} images"
        )
    lines += [
        f"- Mean images per lesion: **{summary['images_per_lesion']['mean']}** "
        f"(max {summary['images_per_lesion']['max']}).",
        "",
        "## Cleaning operations",
        "",
    ]
    for action in summary["cleaning_actions"]:
        lines.append(f"- {action}")
    lines += [
        "",
        "## Final dataset and splits",
        "",
        f"- Images in validated manifest: **{len(validated)}**",
        f"- Unique lesions: **{validated['lesion_id'].nunique()}**",
        f"- Lesion overlap across splits: **{lesion_overlap}** (must be 0)",
        "",
        "| Category | Train | Val | Test |",
        "|---|---|---|---|",
    ]
    for label, row in split_counts.iterrows():
        lines.append(
            f"| {label} | {int(row['train'])} | {int(row['val'])} | "
            f"{int(row['test'])} |"
        )
    lines += [
        "",
        f"- Validated manifest: `{validated_path}`",
        f"- JSON: `{results_path}`",
        "",
    ]
    report_path = config.PROJECT_ROOT / "docs" / "dataset_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2)[:4000])
    print(f"\nWrote {report_path}")
    print(f"Wrote {results_path}")
    print(f"Wrote {validated_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(inspect())
