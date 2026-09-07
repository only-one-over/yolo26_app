from __future__ import annotations

import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from yolo26_app.core.model_download import (
    HUGGINGFACE_SOURCE_KEY,
    OFFICIAL_SOURCE_KEY,
    ModelDownloadSource,
    ModelDownloadWorker,
    PRETRAINED_MODEL_SHA256,
    model_download,
    pretrained_model_filename,
)


class _FakeResponse:
    def __init__(self, data: bytes, url: str, content_length: int | None = None) -> None:
        self._data = data
        self._url = url
        self._offset = 0
        length = len(data) if content_length is None else content_length
        self.headers = {"Content-Length": str(length)}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False

    def geturl(self) -> str:
        return self._url

    def read(self, size: int) -> bytes:
        chunk = self._data[self._offset : self._offset + size]
        self._offset += len(chunk)
        return chunk


def test_registry_covers_every_supported_training_model():
    filenames = {
        pretrained_model_filename(family, task, size)
        for family in ("yolo26", "yolov8")
        for task in ("detect", "segment", "classify", "pose")
        for size in "nsmlx"
    }

    assert len(filenames) == 40
    assert filenames == set(PRETRAINED_MODEL_SHA256)
    assert all(len(digest) == 64 for digest in PRETRAINED_MODEL_SHA256.values())


def test_download_sources_are_filtered_by_official_repository_coverage():
    yolo26_sources = {source.key for source in model_download("yolo26n-seg.pt").sources}
    yolov8_sources = {source.key for source in model_download("yolov8n-seg.pt").sources}

    assert yolo26_sources == {OFFICIAL_SOURCE_KEY, HUGGINGFACE_SOURCE_KEY}
    assert yolov8_sources == {OFFICIAL_SOURCE_KEY}


def test_invalid_model_combination_is_rejected():
    with pytest.raises(ValueError, match="不支持"):
        pretrained_model_filename("unknown", "detect", "n")
    with pytest.raises(ValueError, match="不支持"):
        pretrained_model_filename("yolo26", "obb", "n")


def test_download_worker_verifies_hash_then_atomically_installs(tmp_path: Path, monkeypatch):
    data = b"verified-yolo-model"
    destination = tmp_path / "yolo26n.pt"
    monkeypatch.setitem(PRETRAINED_MODEL_SHA256, destination.name, hashlib.sha256(data).hexdigest())
    source = ModelDownloadSource(
        OFFICIAL_SOURCE_KEY,
        "official",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    )
    worker = ModelDownloadWorker(source, destination, hashlib.sha256(data).hexdigest())
    completed = []
    errors = []
    worker.completed.connect(completed.append)
    worker.error.connect(errors.append)

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(data, "https://release-assets.githubusercontent.com/model.pt"),
    ):
        worker.run()

    assert destination.read_bytes() == data
    assert completed == [str(destination)]
    assert errors == []
    assert not (tmp_path / ".yolo26n.pt.download.tmp").exists()


def test_download_worker_rejects_untrusted_redirect_and_cleans_partial_file(tmp_path: Path, monkeypatch):
    data = b"model"
    destination = tmp_path / "yolo26n.pt"
    monkeypatch.setitem(PRETRAINED_MODEL_SHA256, destination.name, hashlib.sha256(data).hexdigest())
    source = ModelDownloadSource(
        OFFICIAL_SOURCE_KEY,
        "official",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    )
    worker = ModelDownloadWorker(source, destination, hashlib.sha256(data).hexdigest())
    errors = []
    worker.error.connect(errors.append)

    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(data, "https://example.com/model.pt"),
    ):
        worker.run()

    assert errors and "未受信任" in errors[0]
    assert not destination.exists()
    assert not (tmp_path / ".yolo26n.pt.download.tmp").exists()


def test_download_worker_rejects_hash_mismatch_and_oversized_response(tmp_path: Path, monkeypatch):
    source = ModelDownloadSource(
        HUGGINGFACE_SOURCE_KEY,
        "huggingface",
        "https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26n.pt",
    )
    destination = tmp_path / "yolo26n.pt"
    monkeypatch.setitem(PRETRAINED_MODEL_SHA256, destination.name, "0" * 64)
    errors = []
    worker = ModelDownloadWorker(source, destination, "0" * 64)
    worker.error.connect(errors.append)
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(b"tampered", "https://us.aws.cdn.hf.co/model.pt"),
    ):
        worker.run()
    assert errors and "完整性校验失败" in errors[0]
    assert not destination.exists()

    errors.clear()
    worker = ModelDownloadWorker(source, destination, "0" * 64, max_bytes=4)
    worker.error.connect(errors.append)
    with patch(
        "urllib.request.urlopen",
        return_value=_FakeResponse(b"x", "https://us.aws.cdn.hf.co/model.pt", content_length=5),
    ):
        worker.run()
    assert errors and "最大大小" in errors[0]
    assert not destination.exists()


def test_download_worker_does_not_overwrite_existing_unverified_model(tmp_path: Path, monkeypatch):
    destination = tmp_path / "yolo26n.pt"
    destination.write_bytes(b"user-model")
    source = ModelDownloadSource(
        OFFICIAL_SOURCE_KEY,
        "official",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt",
    )
    digest = hashlib.sha256(b"official-model").hexdigest()
    monkeypatch.setitem(PRETRAINED_MODEL_SHA256, destination.name, digest)
    worker = ModelDownloadWorker(source, destination, digest)
    errors = []
    worker.error.connect(errors.append)

    with patch("urllib.request.urlopen") as urlopen:
        worker.run()

    urlopen.assert_not_called()
    assert errors and "未覆盖" in errors[0]
    assert destination.read_bytes() == b"user-model"


def test_download_worker_rejects_same_host_url_not_in_registry(tmp_path: Path):
    destination = tmp_path / "yolo26n.pt"
    source = ModelDownloadSource(
        OFFICIAL_SOURCE_KEY,
        "official",
        "https://github.com/ultralytics/assets/releases/download/v8.4.0/other.pt",
    )
    worker = ModelDownloadWorker(source, destination, PRETRAINED_MODEL_SHA256[destination.name])
    errors = []
    worker.error.connect(errors.append)

    with patch("urllib.request.urlopen") as urlopen:
        worker.run()

    urlopen.assert_not_called()
    assert errors and "可信注册表" in errors[0]
