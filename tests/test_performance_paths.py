import os
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import QThread
from PyQt6.QtWidgets import QApplication

from yolo26_app.ui.annotation import _DatasetExportWorker
from yolo26_app.ui.training import TrainWidget


def test_export_runs_in_background_thread():
    app = QApplication.instance() or QApplication([])
    main_thread = QThread.currentThread()
    threads = []
    with patch("yolo26_app.core.yolo_exporter.YOLOExporter.export_dataset") as export:
        export.side_effect = lambda *args, **kwargs: (threads.append(QThread.currentThread()) or ("data.yaml", {}))
        worker = _DatasetExportWorker({}, [], "dataset", "detect", None)
        worker.start()
        assert worker.wait(5000)
    assert threads and threads[0] != main_thread
    assert app is not None


def test_unchanged_training_results_are_not_reparsed(tmp_path):
    app = QApplication.instance() or QApplication([])
    widget = TrainWidget()
    widget._current_save_dir = tmp_path
    (tmp_path / "results.csv").write_text("epoch,train/box_loss\n1,0.5\n", encoding="utf-8")
    with patch("yolo26_app.ui.training._PYQTGRAPH_AVAILABLE", True), patch(
        "yolo26_app.ui.training.parse_results_csv", return_value={"epoch": [1]}
    ) as parse:
        widget._refresh_curves()
        widget._refresh_curves()
    assert parse.call_count == 1
    widget.deleteLater()
    assert app is not None
