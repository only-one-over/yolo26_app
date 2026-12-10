import os
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QSignalSpy, QTest
from PyQt6.QtWidgets import QApplication

from yolo26_app.ui.inference_page.cache import create_batch, delete_batch, list_batches, read_batch
from yolo26_app.ui.inference_page.widget import TestWidget as InferenceWidget
from yolo26_app.ui.inference_page.workers import _BatchPredictWorker
from yolo26_app.ui.inference_page.workers import _BatchReadWorker
from yolo26_app.core.project_manager import ProjectManager


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_batch_disk_cache_history_and_navigation(app, tmp_path):
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    predictor = SimpleNamespace(model_path="model.pt", predict_image=Mock(
        return_value=(image, SimpleNamespace(boxes=[1, 2]))))
    root = tmp_path / "inference"
    worker = _BatchPredictWorker(predictor, ["a/x.jpg", "b/x.jpg", "c"], 0.25, 0.7, root)
    completed, progress = [], []
    worker.done_signal.connect(completed.append)
    worker.progress_signal.connect(progress.append)
    worker.run()
    path, manifest = completed[0]
    assert progress == [1, 2, 3]
    assert read_batch(path) == manifest
    assert manifest["model"] == "model.pt"
    assert manifest["parameters"]["conf"] == 0.25
    assert len(list_batches(root)) == 1
    assert cv2.imdecode(np.fromfile(str(path / "000001.png"), np.uint8), 1).shape == image.shape
    assert (path / "000002.png").exists()
    other = create_batch(root)
    assert path != other and other.name.startswith("002_")

    widget = InferenceWidget()
    widget._open_batch(path, manifest)
    widget.batch_slider.setValue(3)
    assert widget._batch_index == 2 and widget.batch_number.value() == 3
    widget.batch_number.setValue(2)
    assert widget._batch_index == 1 and widget.batch_slider.value() == 2
    widget._prev_batch_image()
    assert widget._batch_index == 0 and widget.det_count_label.text() == "检测数量: 2"
    QTest.keyClick(widget, Qt.Key.Key_Down)
    assert widget._batch_index == 1
    assert predictor.predict_image.call_count == 3
    widget.stop_batch_reader()
    app.processEvents()
    widget.deleteLater()
    delete_batch(root, path)
    assert not path.exists() and other.exists()
    with pytest.raises(ValueError):
        delete_batch(root, tmp_path / "outside")


def test_batch_failure_and_cancel_remove_partial_directory(tmp_path):
    root = tmp_path / "inference"
    predictor = SimpleNamespace(predict_image=Mock(return_value=(np.array([]), None)))
    worker = _BatchPredictWorker(predictor, ["bad.jpg"], 0.25, 0.7, root)
    errors, completed = [], []
    worker.error_signal.connect(errors.append)
    worker.done_signal.connect(completed.append)
    worker.run()
    assert "bad.jpg" in errors[0] and not completed and not list_batches(root)
    assert not any(path.is_dir() for path in root.iterdir())

    def predict(*args, **kwargs):
        worker.request_stop()
        return np.zeros((2, 2, 3), dtype=np.uint8), None

    predictor.predict_image = Mock(side_effect=predict)
    worker = _BatchPredictWorker(predictor, ["a", "b"], 0.25, 0.7, root)
    worker.run()
    assert predictor.predict_image.call_count == 1 and not any(path.is_dir() for path in root.iterdir())
    assert create_batch(root).name.startswith("003_")


def test_reader_reports_missing_image_and_stops(app, tmp_path):
    reader = _BatchReadWorker(tmp_path, [{"file": "000001.png"}])
    spy = QSignalSpy(reader.result_signal)
    reader.start()
    reader.request(0)
    assert spy.wait(3000)
    assert spy[0][0] == 0 and spy[0][1] is None and spy[0][2]
    reader.stop()
    assert reader.wait(3000)


def test_batch_scan_omits_cached_images_and_lists_legacy_history(tmp_path):
    root = tmp_path / "inference"
    legacy = create_batch(root)
    (legacy / "000001.png").touch()
    (legacy / "manifest.json").write_text(
        '{"images":[{"file":"000001.png","count":1,"source":"original.png"}]}', encoding="utf-8"
    )
    source = tmp_path / "original.png"
    source.touch()
    predictor = SimpleNamespace(predict_image=Mock(return_value=(np.zeros((8, 8, 3), np.uint8), None)))
    worker = _BatchPredictWorker(predictor, str(tmp_path), 0.25, 0.7, root)
    scanned = []
    worker.scanned_signal.connect(scanned.append)
    worker.run()
    assert scanned == [1]
    predictor.predict_image.assert_called_once_with(str(source), conf=0.25, iou=0.7)
    summaries = dict(list_batches(root, summaries=True))
    assert len(summaries) == 2 and summaries[legacy] == {"count": 1}


def test_new_project_creates_inference_directory(tmp_path, monkeypatch):
    monkeypatch.setattr(ProjectManager, "add_recent_project", lambda path: None)
    config = ProjectManager.create_project("sample", str(tmp_path))
    assert (tmp_path / "sample" / "inference").is_dir()
    assert config.project_path
