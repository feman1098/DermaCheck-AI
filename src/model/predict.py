"""Real model inference (no fabricated predictions).

The Streamlit app loads the trained model once through this module and calls
:meth:`DermaCheckPredictor.predict`.  If no trained model exists the
predictor raises :class:`ModelUnavailable`; the UI then explains how to train
or obtain the model.  It never returns random or hard-coded labels.

On Streamlit Community Cloud a model binary is usually not committed to Git.
Operators can either commit it (Git LFS), place it at the configured path, or
set ``DERMACHECK_MODEL_URL`` so the file is downloaded once at startup and
cached on disk. ``DERMACHECK_MODEL_SHA256`` can be used to verify the download.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from config import config
from src.model import uncertainty as uncertainty_module
from src.utils.logging_config import get_logger

LOGGER = get_logger("dermacheck.predict")


class ModelUnavailable(RuntimeError):
    """Raised when the trained model file cannot be found or loaded."""


def _model_missing_message(model_path: Path) -> str:
    return (
        f"Trained model not found at {model_path}. "
        "Add the model file at that path, commit it (for example with Git LFS), "
        "or set DERMACHECK_MODEL_URL so it can be downloaded at startup. "
        "The application will not invent predictions without a trained model."
    )


def _looks_like_model_file(path: Path) -> bool:
    """Cheap sanity check so an HTML error page cannot be saved as a model."""

    try:
        with open(path, "rb") as handle:
            header = handle.read(8)
    except OSError:
        return False
    if path.suffix.lower() == ".h5":
        return header.startswith(b"\x89HDF")
    # ``.keras`` files are ZIP containers.
    return header.startswith(b"PK\x03\x04") or header.startswith(b"PK\x05\x06")


def _sha256_of(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_model(url: str, destination: Path) -> Path:
    """Download a model file from ``url`` to ``destination`` atomically."""

    import requests

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")

    LOGGER.info("Downloading model from configured URL to %s", destination)
    try:
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = 0
            with open(temporary, "wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    total += len(chunk)
                    if total > config.MAX_MODEL_BYTES:
                        raise ModelUnavailable(
                            "The model download exceeded the configured size limit "
                            f"({config.MAX_MODEL_BYTES} bytes)."
                        )
                    handle.write(chunk)
    except ModelUnavailable:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001
        temporary.unlink(missing_ok=True)
        raise ModelUnavailable(f"Could not download the model: {exc}") from exc

    if not _looks_like_model_file(temporary):
        temporary.unlink(missing_ok=True)
        raise ModelUnavailable(
            "The downloaded file is not a valid Keras (.keras) or HDF5 (.h5) "
            "model. Check that DERMACHECK_MODEL_URL points to the raw model file "
            "(for example a GitHub Release asset), not an HTML page."
        )

    if config.MODEL_SHA256:
        actual = _sha256_of(temporary)
        if actual.lower() != config.MODEL_SHA256.lower():
            temporary.unlink(missing_ok=True)
            raise ModelUnavailable(
                "The downloaded model failed the SHA-256 integrity check."
            )

    temporary.replace(destination)
    LOGGER.info("Model downloaded (%d bytes)", total)
    return destination


def ensure_model_file(model_path: Path) -> Path:
    """Return the model path, downloading it first when configured to do so."""

    model_path = Path(model_path)
    if model_path.exists():
        return model_path
    if not config.MODEL_URL:
        return model_path
    if model_path.suffix.lower() not in config.ALLOWED_MODEL_EXTENSIONS:
        raise ModelUnavailable(
            f"DERMACHECK_MODEL_URL is set but the model path {model_path.name} "
            f"does not end with one of {config.ALLOWED_MODEL_EXTENSIONS}."
        )
    return download_model(config.MODEL_URL, model_path)


class DermaCheckPredictor:
    """Load the frozen model once and serve predictions."""

    def __init__(
        self,
        model_path: Path = config.MODEL_PATH,
        tau: Optional[float] = None,
        tau_source: Optional[str] = None,
    ) -> None:
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            try:
                ensure_model_file(self.model_path)
            except ModelUnavailable:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ModelUnavailable(
                    f"Could not prepare the model file: {exc}"
                ) from exc

        if not self.model_path.exists():
            raise ModelUnavailable(_model_missing_message(self.model_path))

        try:
            import tensorflow  # noqa: F401
            from tensorflow.keras.models import load_model
        except ModuleNotFoundError as exc:
            raise ModelUnavailable(
                "TensorFlow is not installed in this environment, so the model "
                "cannot be loaded. Install the deployment requirements "
                "(`pip install -r requirements.txt`)."
            ) from exc
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(
                f"TensorFlow could not be imported: {exc}"
            ) from exc

        try:
            from src.model.keras_metrics import MacroF1

            self.model = load_model(
                self.model_path,
                compile=False,
                custom_objects={"MacroF1": MacroF1},
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelUnavailable(
                f"Could not load the model at {self.model_path}: {exc}"
            ) from exc

        if tau is None:
            tau, source = uncertainty_module.load_threshold()
        else:
            source = tau_source or "provided"
        self.tau = float(tau)
        self.tau_source = source
        LOGGER.info(
            "Loaded model %s (tau=%.3f, source=%s)",
            self.model_path.name,
            self.tau,
            self.tau_source,
        )

    def predict_array(self, rgb_array: np.ndarray) -> Dict[str, object]:
        """Predict from an RGB uint8 array (already decoded by the app)."""

        from src.data.preprocessing import preprocess_image_array

        if rgb_array.ndim != 3 or rgb_array.shape[-1] != 3:
            raise ValueError("Expected an RGB image array")
        batch = preprocess_image_array(np.asarray(rgb_array))[None, ...]
        probabilities = self.model.predict(batch, verbose=0)[0]
        result = uncertainty_module.apply_uncertainty(probabilities, self.tau)
        result["tau_source"] = self.tau_source
        result["all_scores"] = {
            code: float(probabilities[i]) for i, code in enumerate(config.LABEL_ORDER)
        }
        return result

    def predict_image(self, image) -> Dict[str, object]:
        """Predict from a PIL image (the Streamlit upload path)."""

        from PIL import Image

        if not isinstance(image, Image.Image):
            raise TypeError("predict_image expects a PIL.Image.Image")
        rgb = image.convert("RGB")
        target = config.IMG_SIZE
        if rgb.size != target:
            rgb = rgb.resize(target, Image.Resampling.BILINEAR)
        return self.predict_array(np.asarray(rgb, dtype=np.uint8))


def predict_batches(model, dataset, num_classes: int = config.NUM_CLASSES) -> np.ndarray:
    """Run inference over a batched tf.data dataset and return probabilities."""

    probabilities = model.predict(dataset, verbose=0)
    if probabilities.shape[-1] != num_classes:
        raise ValueError("Unexpected model output shape")
    return probabilities
