import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QGraphicsPixmapItem, QWidget

from yolo26_app.core.annotation_canvas import AnnotationItem, AnnotationScene
from yolo26_app.core.config import ClassItem, ProjectConfig
from yolo26_app.core.mask import decode_mask, encode_mask
from yolo26_app.core.yolo_exporter import YOLOExporter
from yolo26_app.ui.annotation import AnnotateWidget
from yolo26_app.ui.annotation_shortcuts import SHORTCUTS, validate_shortcuts


@pytest.fixture
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ring():
    result = np.zeros((32, 32), np.uint8)
    result[3:29, 3:29] = 255
    result[9:23, 9:23] = 0
    return result


def test_scene_preserves_hole_selects_and_undoes(app, ring):
    scene = AnnotationScene()
    scene.load_annotations([AnnotationItem(0, item_type="mask", mask_png=encode_mask(ring))])
    ann = scene.get_annotations()[0]
    assert ann.item_type == "mask"
    assert np.array_equal(decode_mask(ann.mask_png), ring)
    item = next(x for x in scene.items() if isinstance(x, QGraphicsPixmapItem))
    image = item.pixmap().toImage()
    assert item.offset() == QPointF(3, 3)
    assert (image.width(), image.height()) == (26, 26)
    assert image.pixelColor(12, 12).alpha() == 0
    assert image.pixelColor(1, 1).alpha() > 0
    scene._select_at(QPointF(15, 15))
    assert scene._selected_index == -1
    scene._select_at(QPointF(4, 4))
    assert scene._selected_index == 0
    scene.set_tool("select")
    scene.set_current_class(2)
    assert scene.get_annotations()[0].class_index == 2
    scene.undo()
    assert scene.get_annotations()[0].class_index == 0
    scene.delete_selected()
    scene.undo()
    assert np.array_equal(decode_mask(scene.get_annotations()[0].mask_png), ring)
    scene.redo()
    assert not scene.get_annotations()


def test_sam_prediction_completes_each_object_and_preserves_failed_points(app, ring):
    widget = AnnotateWidget()
    scene = widget._scene
    scene._sam_points.append(QPointF(4, 4))
    scene._sam_labels.append(1)
    widget._on_sam_predict_done((np.array([np.zeros_like(ring)]), np.array([1.0]), None))
    assert scene.get_sam_input_points() == ([[4, 4]], [1])
    assert not scene.get_annotations()
    widget._on_sam_predict_done((np.array([ring]), np.array([1.0]), None))
    assert scene.get_sam_input_points() == (None, None)
    scene._sam_points.append(QPointF(26, 26))
    scene._sam_labels.append(1)
    widget._on_sam_predict_done((np.array([ring]), np.array([1.0]), None))
    assert len(scene.get_annotations()) == 2
    assert scene.get_sam_input_points() == (None, None)
    assert scene.get_annotations()[0].item_type == "polygon"
    assert scene.get_annotations()[0].polygon.containsPoint(QPointF(15, 15), Qt.FillRule.OddEvenFill)
    scene.undo()
    assert len(scene.get_annotations()) == 1
    widget.deleteLater()


def test_sam_menu_preserves_holes_and_enter_can_finish_next_object(app, ring, monkeypatch):
    defaults = validate_shortcuts({key: default for key, _, default in SHORTCUTS})
    monkeypatch.setattr("yolo26_app.ui.annotation.load_shortcuts", lambda: defaults)
    widget = AnnotateWidget()
    scene = widget._scene
    widget._current_image_path = "frame.png"
    widget._loaded_image_path = widget._sam_encoded_image_path = "frame.png"
    widget._sam_instructions_shown = True
    predictor = SimpleNamespace(predict=lambda **kwargs: ([ring], [1.0], None))
    widget._sam_annotator = SimpleNamespace(available=True, _predictor=predictor)
    monkeypatch.setattr(widget, "_sam_set_image_async", lambda path: None)

    normal, hollow = widget._btn_sam.menu().actions()
    assert normal.isChecked()
    widget.show()
    widget._view.setFocus()
    app.processEvents()
    try:
        for action, expected_type in ((hollow, "mask"), (normal, "polygon")):
            action.trigger()
            assert action.isChecked() and action.text() in widget._btn_sam.text()
            scene._sam_points.append(QPointF(4, 4))
            scene._sam_labels.append(1)
            QTest.keyClick(widget._view, Qt.Key.Key_Return)
            worker = widget._sam_worker
            assert worker is not None and worker.wait(5000)
            app.processEvents()
            ann = widget._annotations_dict["frame.png"][-1]
            assert ann.item_type == expected_type
            assert scene.get_sam_input_points() == (None, None)
            if expected_type == "mask":
                assert np.array_equal(decode_mask(ann.mask_png), ring)
        assert [ann.item_type for ann in scene.get_annotations()] == ["mask", "polygon"]
    finally:
        widget.close()
        widget.deleteLater()


@pytest.mark.parametrize("preserve_holes", [False, True])
def test_batch_sam_uses_selected_mode_and_rgb(app, ring, tmp_path, preserve_holes):
    from yolo26_app.ui.annotation import _YoloSamBatchWorker

    class Array:
        def __init__(self, value): self.value = value
        def cpu(self): return self
        def numpy(self): return self.value
        def __len__(self): return len(self.value)

    class Predictor:
        def set_image(self, image): self.image = image
        def predict(self, **kwargs): return [ring], [1.0], None

    image_path = tmp_path / "image.png"
    image = np.zeros((32, 32, 3), np.uint8)
    image[:, :] = (1, 2, 3)
    cv2.imencode(".png", image)[1].tofile(str(image_path))
    class Boxes(SimpleNamespace):
        def __len__(self): return 1

    boxes = Boxes(xyxy=Array(np.array([[0, 0, 30, 30]])), cls=Array(np.array([0])))
    yolo = SimpleNamespace(predict_results=lambda *args, **kwargs: [SimpleNamespace(boxes=boxes)])
    predictor = Predictor()
    worker = _YoloSamBatchWorker([str(image_path)], yolo, predictor, 0.25, preserve_holes=preserve_holes)
    results = []
    worker.done_signal.connect(lambda data, total: results.append(data))
    worker.run()
    assert tuple(predictor.image[0, 0]) == (3, 2, 1)
    ann = results[0][str(image_path)][0]
    if preserve_holes:
        assert ann.item_type == "mask"
        assert np.array_equal(decode_mask(ann.mask_png), ring)
    else:
        assert ann.item_type == "polygon"
        assert ann.polygon.containsPoint(QPointF(15, 15), Qt.FillRule.OddEvenFill)


def test_filled_sam_results_export_as_yolo_segments(app, ring, tmp_path):
    images = {}
    for i in range(2):
        path = tmp_path / f"image{i}.png"
        cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tofile(str(path))
        scene = AnnotationScene()
        assert scene.apply_sam_result(np.array([ring]), np.array([1.0]))
        images[str(path)] = scene.get_annotations()
    output = tmp_path / "dataset"
    YOLOExporter.export_dataset(images, [ClassItem(name="frame")], str(output), task="segment")
    labels = list(output.rglob("*.txt"))
    assert len(labels) == 2
    for label in labels:
        values = label.read_text(encoding="utf-8").split()
        assert values[0] == "0" and len(values) >= 7


def test_project_journal_and_state_preserve_mask(app, ring, tmp_path):
    image = tmp_path / "image.png"
    cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tofile(str(image))
    host = QWidget()
    host.current_project_config = ProjectConfig(project_name="test", project_path=str(tmp_path))
    widget = AnnotateWidget(host)
    widget._image_list = [str(image)]
    widget._current_image_path = str(image)
    widget._loaded_image_path = str(image)
    widget._scene.load_annotations([AnnotationItem(0, item_type="mask", mask_png=encode_mask(ring))])
    widget._on_annotations_changed()
    widget._journal_list_dirty = True
    widget._queue_annotation_journal()
    widget._wait_annotation_journal()
    restored = AnnotateWidget(host)
    from unittest.mock import patch
    with patch.object(restored, "_populate_image_list_batched"):
        restored._load_annotations_from_project()
    assert np.array_equal(decode_mask(restored._annotations_dict[str(image)][0].mask_png), ring)
    assert widget._save_annotations_to_project(force=True)
    data = json.loads((tmp_path / "annotations.json").read_text(encoding="utf-8"))
    assert data["annotations"]["image.png"][0]["item_type"] == "mask"
    restored.deleteLater()
    widget.deleteLater()
    host.deleteLater()


def test_mask_export_and_yolo_failure_are_lossless(tmp_path, ring):
    annotations = {}
    for i in range(2):
        image = tmp_path / f"image{i}.png"
        cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tofile(str(image))
        annotations[str(image)] = [AnnotationItem(class_index=0, item_type="mask", mask_png=encode_mask(ring))]
    classes = [ClassItem(name="frame")]
    output = tmp_path / "masks_out"
    manifest_path, stats = YOLOExporter.export_dataset(annotations, classes, str(output), task="mask")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    assert stats["mask_count"] == 2
    exported = cv2.imdecode(np.fromfile(output / manifest["images"][0]["instances"][0]["mask"], np.uint8), 0)
    assert np.array_equal(exported, ring)
    with pytest.raises(ValueError, match="空洞"):
        YOLOExporter.export_dataset(annotations, classes, str(tmp_path / "yolo"), task="segment")
    assert not (tmp_path / "yolo").exists()


def test_corrupt_mask_rejected():
    with pytest.raises(ValueError, match="掩码"):
        decode_mask("invalid")


def test_corrupt_project_mask_blocks_autosave(app, tmp_path):
    image = tmp_path / "image.png"
    image.write_bytes(b"image")
    source = tmp_path / "annotations.json"
    source.write_text(json.dumps({"image_list": ["image.png"], "annotations": {
        "image.png": [{"class_index": 0, "item_type": "mask", "mask_png": "broken"}]
    }}), encoding="utf-8")
    before = source.read_bytes()
    host = QWidget()
    host.current_project_config = ProjectConfig(project_name="test", project_path=str(tmp_path))
    widget = AnnotateWidget(host)
    with pytest.raises(RuntimeError, match="已停止自动保存"):
        widget._load_annotations_from_project()
    with pytest.raises(OSError):
        widget.flush_autosave()
    assert source.read_bytes() == before
    widget.deleteLater()
    host.deleteLater()


def test_disconnected_mask_blocks_yolo_segment(tmp_path):
    mask = np.zeros((32, 32), np.uint8)
    mask[2:8, 2:8] = 255
    mask[20:26, 20:26] = 255
    images = {}
    for i in range(2):
        path = tmp_path / f"image{i}.png"
        cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tofile(str(path))
        images[str(path)] = [AnnotationItem(0, item_type="mask", mask_png=encode_mask(mask))]
    with pytest.raises(ValueError, match="分离区域"):
        YOLOExporter.export_dataset(images, [ClassItem(name="object")], str(tmp_path / "out"), task="segment")


def test_rectangular_mask_exports_detect_and_yolo_segment(tmp_path):
    mask = np.zeros((32, 32), np.uint8)
    mask[4:20, 5:25] = 255
    annotations = {}
    for i in range(2):
        image = tmp_path / f"image{i}.png"
        cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1].tofile(str(image))
        annotations[str(image)] = [AnnotationItem(0, item_type="mask", mask_png=encode_mask(mask))]
    classes = [ClassItem(name="object")]
    for task in ("detect", "segment"):
        output = tmp_path / task
        YOLOExporter.export_dataset(annotations, classes, str(output), task=task)
        assert len(list(output.rglob("*.txt"))) == 2
