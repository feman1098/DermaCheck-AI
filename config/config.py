"""Central configuration for DermaCheck AI.

Everything that is shared by data preparation, training, evaluation and the
Streamlit application lives here.  The module deliberately imports only the
standard library so that it can be imported without TensorFlow installed
(useful for tests, linting and the ``--help`` output of scripts).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DIR: Path = DATA_DIR / "raw"
PROCESSED_DIR: Path = DATA_DIR / "processed"
SPLITS_DIR: Path = DATA_DIR / "splits"

HAM10000_DIR: Path = RAW_DIR / "ham10000"
IMAGES_DIR: Path = HAM10000_DIR / "images"
METADATA_PATH: Path = HAM10000_DIR / "HAM10000_metadata.tab"
PROCESSED_METADATA_PATH: Path = PROCESSED_DIR / "metadata_clean.csv"

MODELS_DIR: Path = PROJECT_ROOT / "models"
CHECKPOINT_DIR: Path = MODELS_DIR / "checkpoints"
FINAL_MODEL_DIR: Path = MODELS_DIR / "final"
DEFAULT_MODEL_PATH: Path = FINAL_MODEL_DIR / "dermacheck_mobilenetv2.keras"
MODEL_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "model_config.json"

FACT_SHEET_DIR: Path = PROJECT_ROOT / "fact_sheets"
EVALUATION_DIR: Path = PROJECT_ROOT / "evaluation"
RESULTS_DIR: Path = EVALUATION_DIR / "results"
PLOTS_DIR: Path = EVALUATION_DIR / "plots"
PERFORMANCE_DIR: Path = EVALUATION_DIR / "performance_results"
LOGS_DIR: Path = PROJECT_ROOT / "logs"

SPLIT_MANIFEST_PATH: Path = SPLITS_DIR / "split_manifest.csv"
SPLIT_STATS_PATH: Path = SPLITS_DIR / "split_statistics.json"
UNCERTAINTY_CONFIG_PATH: Path = RESULTS_DIR / "uncertainty_config.json"

MODEL_PATH: Path = Path(
    os.environ.get("DERMACHECK_MODEL_PATH") or DEFAULT_MODEL_PATH
)
if not MODEL_PATH.is_absolute():
    MODEL_PATH = PROJECT_ROOT / MODEL_PATH

# Optional: download the trained model at startup (useful on Streamlit Community
# Cloud, where large binaries are normally not committed to Git). When this is
# empty the app only looks for a local model file and otherwise shows a clear
# "model unavailable" message. No placeholder model is ever generated.
MODEL_URL: str = os.environ.get("DERMACHECK_MODEL_URL", "").strip()
MODEL_SHA256: str = os.environ.get("DERMACHECK_MODEL_SHA256", "").strip()
MAX_MODEL_BYTES: int = int(
    os.environ.get("DERMACHECK_MAX_MODEL_BYTES", str(600 * 1024 * 1024))
)
ALLOWED_MODEL_EXTENSIONS: Tuple[str, ...] = (".keras", ".h5")

for _directory in (
    RAW_DIR,
    PROCESSED_DIR,
    SPLITS_DIR,
    CHECKPOINT_DIR,
    FINAL_MODEL_DIR,
    RESULTS_DIR,
    PLOTS_DIR,
    PERFORMANCE_DIR,
    LOGS_DIR,
):
    _directory.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Label space — single source of truth for dataset, model, app and LLM
# ---------------------------------------------------------------------------
# Alphabetical order is used everywhere so that class index i maps to
# LABEL_ORDER[i] in the metadata, the training pipeline and the UI.
LABEL_ORDER: Tuple[str, ...] = ("AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC")
NUM_CLASSES: int = len(LABEL_ORDER)

# HAM10000 metadata uses lower-case diagnosis codes.
DX_TO_LABEL: Dict[str, str] = {
    "akiec": "AKIEC",
    "bcc": "BCC",
    "bkl": "BKL",
    "df": "DF",
    "mel": "MEL",
    "nv": "NV",
    "vasc": "VASC",
}

LABEL_INFO: Dict[str, Dict[str, str]] = {
    "MEL": {
        "name": "Melanoma",
        "short": "A malignant tumour that develops from pigment-producing cells "
        "(melanocytes).",
    },
    "NV": {
        "name": "Melanocytic Nevi",
        "short": "Common moles, usually benign collections of pigment-producing "
        "cells.",
    },
    "BCC": {
        "name": "Basal Cell Carcinoma",
        "short": "A common type of skin cancer that arises from basal cells in the "
        "outer layer of the skin.",
    },
    "AKIEC": {
        "name": "Actinic Keratoses and Intraepithelial Carcinoma",
        "short": "Sun-related scaly skin lesions, including an early form of "
        "squamous cell carcinoma in situ.",
    },
    "BKL": {
        "name": "Benign Keratosis-like Lesions",
        "short": "A group of non-cancerous skin growths such as seborrhoeic "
        "keratoses and solar lentigines.",
    },
    "DF": {
        "name": "Dermatofibroma",
        "short": "A common, usually benign firm nodule in the skin.",
    },
    "VASC": {
        "name": "Vascular Lesions",
        "short": "Lesions formed by blood vessels, such as angiomas and "
        "haemorrhage-related spots.",
    },
}

LABEL_INDEX: Dict[str, int] = {label: i for i, label in enumerate(LABEL_ORDER)}

# ---------------------------------------------------------------------------
# Image / upload rules
# ---------------------------------------------------------------------------
IMG_SIZE: Tuple[int, int] = (224, 224)
IMG_CHANNELS: int = 3
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024  # 5 MB
ALLOWED_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png")
ALLOWED_MIME_TYPES: Tuple[str, ...] = ("image/jpeg", "image/png")
# Minimum edge length. HAM10000 images are 600x450 px; 64 px is a conservative
# lower bound for a meaningful dermatoscopic upload. Derived from the dataset
# size inspection recorded in data/README.md and docs/methodology.md.
MIN_IMAGE_SIDE: int = 64
# Near-uniform images (e.g. a blank page) are rejected by a plausibility check.
MIN_IMAGE_STD: float = 8.0

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = int(os.environ.get("RANDOM_SEED", "42"))

# ---------------------------------------------------------------------------
# Splitting — lesion-grouped, stratified, two stage
# ---------------------------------------------------------------------------
STAGE1_FOLDS: int = 7   # one seventh of all images becomes the test partition
STAGE2_FOLDS: int = 6   # one sixth of the remainder becomes validation
SPLIT_NAMES: Tuple[str, ...] = ("train", "val", "test")

# ---------------------------------------------------------------------------
# Training defaults (overridable from the command line)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TrainConfig:
    """Hyper-parameters for the two-stage transfer-learning recipe."""

    img_size: Tuple[int, int] = IMG_SIZE
    batch_size: int = 16
    stage1_epochs: int = 8
    stage2_epochs: int = 6
    stage1_learning_rate: float = 1e-3
    stage2_learning_rate: float = 1e-4
    dropout: float = 0.3
    dense_units: int = 0  # 0 = GlobalAveragePooling -> Dropout -> softmax
    unfreeze_last_n_layers: int = 30
    early_stopping_patience: int = 3
    reduce_lr_patience: int = 2
    label_smoothing: float = 0.0
    random_seed: int = RANDOM_SEED
    mixed_precision: bool = False


TRAIN_CONFIG = TrainConfig()

# ---------------------------------------------------------------------------
# Uncertainty — thresholds are fixed BEFORE tuning (see docs/methodology.md)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class UncertaintyConfig:
    """Pre-registered acceptance window for the uncertainty threshold τ.

    Selection rule (validation data only):
      1. Consider all observed top-softmax scores as candidate thresholds.
      2. Keep candidates with coverage >= min_coverage AND error <= max_error.
      3. Among those choose the highest threshold (lowest error); tie-break on
         higher coverage.
      4. If no candidate satisfies both constraints, choose the candidate with
         coverage >= min_coverage that minimises error and record that the
         pre-registered window could not be met (never silently relax it).
    """

    min_coverage: float = 0.85
    max_error: float = 0.25


UNCERTAINTY_CONFIG = UncertaintyConfig()

# ---------------------------------------------------------------------------
# LLM configuration (provider independent; read from environment)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LLMConfig:
    provider: str = os.environ.get("LLM_PROVIDER", "openai-compatible")
    api_key: str = os.environ.get("LLM_API_KEY", "")
    model: str = os.environ.get("LLM_MODEL", "")
    base_url: str = os.environ.get("LLM_BASE_URL", "https://api.openai.com/v1")
    timeout_seconds: float = float(os.environ.get("LLM_TIMEOUT_SECONDS", "6"))
    max_output_tokens: int = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "700"))
    temperature: float = float(os.environ.get("LLM_TEMPERATURE", "0.0"))
    max_retries: int = int(os.environ.get("LLM_MAX_RETRIES", "1"))
    input_cost_per_1k: float = float(
        os.environ.get("LLM_INPUT_COST_PER_1K_TOKENS") or 0.0
    )
    output_cost_per_1k: float = float(
        os.environ.get("LLM_OUTPUT_COST_PER_1K_TOKENS") or 0.0
    )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key and self.model and self.base_url)


def get_llm_config() -> LLMConfig:
    """Read the LLM configuration fresh from the environment."""

    return LLMConfig()


# ---------------------------------------------------------------------------
# Mandatory safety text
# ---------------------------------------------------------------------------
DISCLAIMER = (
    "DermaCheck AI is an educational AI system, not a medical diagnostic tool. "
    "Its predictions may be incorrect and must not be used for medical "
    "decisions. It does not replace a dermatologist or professional medical "
    "assessment. Please consult a qualified healthcare professional for "
    "concerns about your skin."
)

UPLOAD_SCOPE_NOTICE = (
    "Only dermatoscopic skin lesion images are supported. Ordinary phone "
    "photographs are not supported."
)
