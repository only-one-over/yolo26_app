import os
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QRectF

from yolo26_app.core.annotation_canvas import AnnotationItem
from yolo26_app.core.config import ClassItem
from yolo26_app.core.yolo_exporter import YOLOExporter


@pytest.fixture
def export_inputs(tmp_path):
    annotations = {}
    for index in range(3):
        path = tmp_path / f"图片{index}.jpg"
        ok, image = cv2.imencode(".jpg", np.zeros((24, 24, 3), dtype=np.uint8))
        assert ok
        image.tofile(str(path))
        annotations[str(path)] = [AnnotationItem(0, QRectF(1, 1, 10, 10))]
    return annotations, [ClassItem(name="object")]


@pytest.mark.parametrize("task", ["detect", "classify"])
def test_cancel_cleans_temporary_export(tmp_path, export_inputs, task):
    annotations, classes = export_inputs
    output = tmp_path / "dataset"
    stopped = [False]

    def progress(current, total):
        stopped[0] = True

    with pytest.raises(InterruptedError):
        YOLOExporter.export_dataset(
            annotations, classes, str(output), task=task,
            progress=progress, cancelled=lambda: stopped[0],
        )
    assert not output.exists()
    assert not list(tmp_path.glob(".dataset_tmp_*"))


@pytest.mark.parametrize("task", ["detect", "classify"])
def test_concurrently_created_target_is_never_deleted(tmp_path, export_inputs, task):
    annotations, classes = export_inputs
    output = tmp_path / "dataset"

    def progress(current, total):
        if current == 1:
            output.mkdir()
            (output / "important.txt").write_text("keep", encoding="utf-8")

    with pytest.raises(FileExistsError):
        YOLOExporter.export_dataset(
            annotations, classes, str(output), task=task, progress=progress,
        )
    assert (output / "important.txt").read_text(encoding="utf-8") == "keep"
    assert not list(tmp_path.glob(".dataset_tmp_*"))


@pytest.mark.parametrize("task", ["detect", "classify"])
def test_export_handles_chinese_paths(tmp_path, export_inputs, task):
    annotations, classes = export_inputs
    output = tmp_path / "数据集"
    yaml_path, stats = YOLOExporter.export_dataset(annotations, classes, str(output), task=task)
    assert stats["train_count"] + stats["val_count"] == 3
    data = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8"))
    assert data["path"] == str(output.resolve())
    assert len(list(output.rglob("*.jpg"))) == 3
