# Dataset inspection and cleaning report

Generated: 2026-12-12T18:41:06+00:00

## Source and licence

- Dataset: HAM10000
- Source: Harvard Dataverse, doi:10.7910/DVN/DBW86T
- Licence: CC BY-NC 4.0

## Original dataset

- Metadata rows: **10015**
- Images usable: **10015**
- Unique lesions: **7470**
- Classes: **7**

### Images per category

| Code | Category | Images | Lesions | % |
|---|---|---|---|---|
| AKIEC | Actinic Keratoses and Intraepithelial Carcinoma | 327 | 228 | 3.27 |
| BCC | Basal Cell Carcinoma | 514 | 327 | 5.13 |
| BKL | Benign Keratosis-like Lesions | 1099 | 727 | 10.97 |
| DF | Dermatofibroma | 115 | 73 | 1.15 |
| MEL | Melanoma | 1113 | 614 | 11.11 |
| NV | Melanocytic Nevi | 6705 | 5403 | 66.95 |
| VASC | Vascular Lesions | 142 | 98 | 1.42 |

## Problems identified

- Missing image files: **0**
- Unreadable/corrupted files: **0**
- Duplicate metadata image IDs removed: **0**
- Unknown diagnosis codes removed: **0**
- Rows with missing lesion_id reassigned: **0**
- Exact duplicate file groups: **2** (2 extra files)
- Exact duplicate groups spanning splits: **0**

No image-level relabelling was performed. Establishing that an image is
incorrectly labelled requires expert dermatological review; automated
metadata checks cannot establish it reliably.

## Class imbalance

- Largest class: **NV** (6705 images, 66.95%).
- Largest:smallest ratio: **58.3:1**.
- Mitigation: balanced class weights and macro-F1 monitoring.

## Image properties

- Formats: `{'JPEG': 10015}`
- Colour modes: `{'RGB': 10015}`
- Most common dimensions:
  - 600×450: 10015 images
- Mean images per lesion: **1.341** (max 6).

## Cleaning operations

- Dropped duplicate image_id rows in the metadata.
- Dropped rows whose diagnosis code is outside the seven classes.
- Assigned a unique lesion group to rows with a missing lesion_id.
- Excluded missing or unreadable image files from the training manifest.
- Excluded extra copies of exact duplicate files that spanned splits.
- Kept every original image file unchanged on disk.
- Converted images to RGB and resized to 224x224 at load time.
- Applied MobileNetV2 [-1, 1] scaling in the data pipeline.
- Applied augmentation only to the training partition.
- Did not relabel images: reliable image-level label verification requires expert review.
- Did not generate synthetic images.

## Final dataset and splits

- Images in validated manifest: **10015**
- Unique lesions: **7470**
- Lesion overlap across splits: **0** (must be 0)

| Category | Train | Val | Test |
|---|---|---|---|
| AKIEC | 234 | 47 | 46 |
| BCC | 366 | 74 | 74 |
| BKL | 785 | 157 | 157 |
| DF | 82 | 16 | 17 |
| MEL | 795 | 159 | 159 |
| NV | 4789 | 958 | 958 |
| VASC | 102 | 20 | 20 |

- Validated manifest: `data/splits/split_manifest_validated.csv`
- JSON: `evaluation/results/dataset_inspection.json`

