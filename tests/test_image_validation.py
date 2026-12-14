"""Tests for upload validation: FR1 and FR2 cases."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from config import config
from src.app.image_validator import validate_upload
from tests.conftest import image_bytes


def test_no_image_uploaded() -> None:
    result = validate_upload(None, None)
    assert not result.ok
    assert result.code == "no_image"
    assert result.message


def test_valid_jpeg_is_accepted() -> None:
    result = validate_upload("lesion.jpg", image_bytes(), "image/jpeg")
    assert result.ok, result.message
    assert result.image is not None
    assert result.image.mode == "RGB"
    assert result.plausibility in ("plausible", "uncertain")


def test_valid_png_is_accepted() -> None:
    result = validate_upload(
        "lesion.png", image_bytes(fmt="PNG"), "image/png"
    )
    assert result.ok, result.message


def test_ten_valid_images_are_accepted() -> None:
    accepted = 0
    for index in range(10):
        color = (90 + index * 10, 60 + index * 5, 50 + index * 3)
        data = image_bytes(color=color, add_shape=True)
        result = validate_upload(f"image_{index}.jpg", data, "image/jpeg")
        accepted += int(result.ok)
    assert accepted == 10


def test_unsupported_extension_is_rejected() -> None:
    result = validate_upload("image.gif", image_bytes(), "image/gif")
    assert not result.ok
    assert result.code == "unsupported_format"
    assert "JPG" in result.message or "PNG" in result.message


def test_unsupported_declared_mime_is_rejected() -> None:
    result = validate_upload("image.jpg", image_bytes(), "application/pdf")
    assert not result.ok
    assert result.code == "unsupported_format"


def test_file_too_large_is_rejected() -> None:
    data = image_bytes()
    result = validate_upload("large.jpg", data, "image/jpeg", max_bytes=50)
    assert not result.ok
    assert result.code == "file_too_large"
    assert "MB" in result.message


def test_corrupted_image_is_rejected() -> None:
    result = validate_upload("broken.jpg", b"\xff\xd8\xff" + b"0" * 200, "image/jpeg")
    assert not result.ok
    assert result.code == "corrupted_image"


def test_wrong_signature_is_rejected() -> None:
    result = validate_upload("fake.jpg", b"plain text pretending to be an image", "image/jpeg")
    assert not result.ok
    assert result.code == "invalid_signature"


def test_small_image_is_rejected() -> None:
    data = image_bytes(size=(32, 32))
    result = validate_upload("tiny.jpg", data, "image/jpeg")
    assert not result.ok
    assert result.code == "too_small"
    assert str(config.MIN_IMAGE_SIDE) in result.message


def test_blank_image_is_rejected() -> None:
    buffer = io.BytesIO()
    Image.new("RGB", (128, 128), (240, 240, 240)).save(buffer, format="PNG")
    result = validate_upload("blank.png", buffer.getvalue(), "image/png")
    assert not result.ok
    assert result.code == "blank_image"


def test_screenshot_like_image_is_rejected() -> None:
    array = np.full((300, 500, 3), 252, dtype=np.uint8)
    array[80:220, 40:460] = 30
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    result = validate_upload("screenshot.png", buffer.getvalue(), "image/png")
    assert not result.ok
    assert result.code == "not_dermoscopic"
    assert result.plausibility in {"uncertain", "reject"}
    assert result.warnings


def test_green_landscape_is_rejected() -> None:
    rng = np.random.default_rng(1)
    array = np.zeros((300, 400, 3), dtype=np.uint8)
    array[:, :, 1] = rng.integers(120, 240, size=(300, 400), dtype=np.uint8)
    array[:, :, 0] = 40
    array[:, :, 2] = 30
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG", quality=90)
    result = validate_upload("landscape.jpg", buffer.getvalue(), "image/jpeg")
    assert not result.ok
    assert result.code == "not_dermoscopic"
    assert result.plausibility in {"uncertain", "reject"}


def test_missing_filename_is_handled() -> None:
    result = validate_upload(None, image_bytes(), "image/jpeg")
    assert not result.ok
    assert result.code == "no_filename"


def test_truncated_png_is_rejected() -> None:
    data = image_bytes(fmt="PNG")
    result = validate_upload("truncated.png", data[: len(data) // 3], "image/png")
    assert not result.ok
    assert result.code == "corrupted_image"
