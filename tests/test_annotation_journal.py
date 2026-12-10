import pytest
import os
import json
from unittest.mock import patch

from yolo26_app.core.annotation_journal import (
    JournalError, append_record, clear_journal, recover_partial_tail, replay_journal,
)


def test_replay_skips_records_already_in_snapshot(tmp_path):
    path = tmp_path / "annotations.journal"
    append_record(path, {"seq": 1, "annotations": {"a.jpg": [{"class_index": 0}]}})
    append_record(path, {"seq": 2, "annotations": {"b.jpg": []}})
    state, seq = replay_journal(
        {"journal_seq": 1, "annotations": {"a.jpg": [{"class_index": 1}]}}, path
    )
    assert seq == 2
    assert state["annotations"] == {"a.jpg": [{"class_index": 1}], "b.jpg": []}


def test_incomplete_tail_is_not_silently_discarded(tmp_path):
    path = tmp_path / "annotations.journal"
    append_record(path, {"seq": 1, "annotations": {}})
    with path.open("ab") as stream:
        stream.write(b'{"seq":2')
    with pytest.raises(JournalError):
        replay_journal({}, path)
    assert recover_partial_tail(path)
    assert len(list(tmp_path.glob("annotations.journal.damaged.*"))) == 1
    _, seq = replay_journal({}, path)
    assert seq == 1


def test_checkpoint_sequence_survives_journal_compaction(tmp_path):
    path = tmp_path / "annotations.journal"
    append_record(path, {"seq": 1, "annotations": {"a": []}})
    clear_journal(path)
    append_record(path, {"seq": 2, "annotations": {"b": []}})
    state, seq = replay_journal({"journal_seq": 1, "annotations": {"a": []}}, path)
    assert seq == 2
    assert state["annotations"] == {"a": [], "b": []}


def test_removing_images_removes_old_annotation_records(tmp_path):
    path = tmp_path / "annotations.journal"
    append_record(path, {"seq": 1, "annotations": {}, "image_list": []})
    state, _ = replay_journal({"image_list": ["a"], "annotations": {"a": [1]}}, path)
    assert state["annotations"] == {}


def test_widget_saves_incrementally_and_restores(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import QRectF
    from PyQt6.QtWidgets import QApplication, QWidget
    from yolo26_app.core.annotation_canvas import AnnotationItem
    from yolo26_app.core.config import ProjectConfig
    from yolo26_app.ui.annotation import AnnotateWidget

    app = QApplication.instance() or QApplication([])
    image = tmp_path / "image.jpg"
    image.write_bytes(b"test")
    host = QWidget()
    host.current_project_config = ProjectConfig(project_name="test", project_path=str(tmp_path))
    widget = AnnotateWidget(host)
    widget._image_list = [str(image)]
    widget._annotations_dict = {str(image): [AnnotationItem(0, QRectF(1, 2, 3, 4))]}
    widget._current_image_path = str(image)
    widget._journal_dirty_paths.add(str(image))
    widget._journal_list_dirty = True
    widget._queue_annotation_journal()
    widget._wait_annotation_journal()
    assert not (tmp_path / "annotations.json").exists()
    restored = AnnotateWidget(host)
    with patch.object(restored, "_populate_image_list_batched"):
        restored._load_annotations_from_project()
    assert restored._image_list == [str(image)]
    assert restored._annotations_dict[str(image)][0].rect == QRectF(1, 2, 3, 4)
    assert widget._save_annotations_to_project(force=True)
    assert json.loads((tmp_path / "annotations.json").read_text("utf-8"))["journal_seq"] == 1
    restored.deleteLater()
    widget.deleteLater()
    host.deleteLater()
    assert app is not None


def test_quick_navigation_does_not_replace_unloaded_annotations(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtCore import QRectF, Qt
    from PyQt6.QtGui import QImage
    from PyQt6.QtWidgets import QApplication, QListWidgetItem, QWidget
    from yolo26_app.core.annotation_canvas import AnnotationItem
    from yolo26_app.core.config import ProjectConfig
    from yolo26_app.ui.annotation import AnnotateWidget

    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.current_project_config = ProjectConfig(project_path=str(tmp_path))
    widget = AnnotateWidget(host)
    paths = [str(tmp_path / f"{name}.png") for name in "abc"]
    ann = AnnotationItem(0, QRectF(1, 2, 3, 4))
    widget._annotations_dict[paths[1]] = [ann]
    items = [QListWidgetItem(path) for path in paths]
    for item, path in zip(items, paths):
        item.setData(Qt.ItemDataRole.UserRole, path)

    image = QImage(10, 10, QImage.Format.Format_RGB32)
    with patch.object(widget, "_start_image_load"):
        widget._on_image_selected(items[0], None)
        widget._on_image_loaded(paths[0], image)
        widget._on_image_selected(items[1], items[0])
        widget._on_image_selected(items[2], items[1])
        widget._on_image_loaded(paths[1], image)
        widget.flush_autosave()

    assert widget._annotations_dict[paths[1]] == [ann]
    saved = json.loads((tmp_path / "annotations.json").read_text(encoding="utf-8"))
    assert saved["annotations"]["b.png"][0]["rect"] == [1, 2, 3, 4]
    assert not widget._journal_dirty_paths
    widget.deleteLater()
    host.deleteLater()
    assert app is not None


def test_failed_background_write_blocks_flush(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PyQt6")
    from PyQt6.QtWidgets import QApplication, QWidget
    from yolo26_app.core.config import ProjectConfig
    from yolo26_app.ui.annotation import AnnotateWidget

    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.current_project_config = ProjectConfig(project_name="test", project_path=str(tmp_path))
    widget = AnnotateWidget(host)
    widget._journal_list_dirty = True
    with patch("yolo26_app.ui.annotation.append_record", side_effect=OSError("disk full")):
        widget._queue_annotation_journal()
        with pytest.raises(OSError, match="disk full"):
            widget.flush_autosave()
    assert widget._journal_list_dirty
    assert not (tmp_path / "annotations.json").exists()
    widget.deleteLater()
    host.deleteLater()
    assert app is not None
