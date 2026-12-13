"""Tests for optional startup model download (no real model required)."""

from __future__ import annotations

from pathlib import Path

import pytest

from config import config
from src.model import predict


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._data = data

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, *exc_info) -> bool:
        return False

    def raise_for_status(self) -> None:
        return None

    def iter_content(self, chunk_size: int = 1024):
        yield self._data


def test_ensure_model_file_returns_path_without_url(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "MODEL_URL", "")
    target = tmp_path / "model.keras"
    assert predict.ensure_model_file(target) == target
    assert not target.exists()


def test_ensure_model_file_rejects_bad_extension(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(config, "MODEL_URL", "https://example.com/model.bin")
    with pytest.raises(predict.ModelUnavailable, match="DERMACHECK_MODEL_URL"):
        predict.ensure_model_file(tmp_path / "model.bin")


def test_download_model_writes_local_file(tmp_path: Path, monkeypatch) -> None:
    import requests

    data = b"PK\x03\x04" + b"0" * 128
    monkeypatch.setattr(config, "MODEL_URL", "https://example.com/model.keras")
    monkeypatch.setattr(config, "MODEL_SHA256", "")
    monkeypatch.setattr(requests, "get", lambda *args, **kwargs: _FakeResponse(data))

    target = tmp_path / "model.keras"
    returned = predict.ensure_model_file(target)
    assert returned.exists()
    assert returned.read_bytes() == data


def test_download_model_rejects_non_model_content(tmp_path: Path, monkeypatch) -> None:
    import requests

    monkeypatch.setattr(config, "MODEL_URL", "https://example.com/model.keras")
    monkeypatch.setattr(config, "MODEL_SHA256", "")
    monkeypatch.setattr(
        requests, "get", lambda *args, **kwargs: _FakeResponse(b"<html>not a model</html>")
    )

    target = tmp_path / "model.keras"
    with pytest.raises(predict.ModelUnavailable, match="not a valid Keras"):
        predict.ensure_model_file(target)
    assert not target.exists()
