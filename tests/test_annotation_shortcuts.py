import os
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt, QSettings, QPointF, QRectF
from PyQt6.QtGui import QKeySequence
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QDialog, QLineEdit

from yolo26_app.ui.annotation import AnnotateWidget
from yolo26_app.ui.annotation_shortcuts import SHORTCUTS, ShortcutDialog, load_shortcuts, validate_shortcuts
from yolo26_app.core.annotation_canvas import AnnotationItem


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    from yolo26_app.ui import annotation, annotation_shortcuts

    class Settings:
        Status = QSettings.Status

        def __new__(cls, *args):
            return QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)

    monkeypatch.setattr(annotation, "QSettings", Settings)
    monkeypatch.setattr(annotation_shortcuts, "QSettings", Settings)


def test_canvas_shortcuts_switch_images_and_tools():
    app = QApplication.instance() or QApplication([])
    with patch.object(AnnotateWidget, "_sam_annotate") as sam:
        widget = AnnotateWidget()
        with patch.object(widget, "_load_image"):
            widget._add_image_item("first.jpg")
            widget._add_image_item("second.jpg")
            widget._image_list_widget.setCurrentRow(0)
            widget.show()
            widget._view.setFocus()
            app.processEvents()

            QTest.keyClick(widget._view, Qt.Key.Key_Down)
            assert widget._image_list_widget.currentRow() == 1
            QTest.keyClick(widget._view, Qt.Key.Key_Up)
            assert widget._image_list_widget.currentRow() == 0
            QTest.keyClick(widget._view, Qt.Key.Key_S)
            sam.assert_called_once()
            widget._set_tool("rect")
            QTest.keyClick(widget._view, Qt.Key.Key_A)
            assert widget._scene.current_tool == "select"
        widget.close()
        widget.deleteLater()


def test_shortcut_conflicts_and_restoring_defaults():
    app = QApplication.instance() or QApplication([])
    values = load_shortcuts()
    dialog = ShortcutDialog(values)
    dialog.editors["rect"].setKeySequence(QKeySequence("P"))
    with patch("yolo26_app.ui.annotation_shortcuts.QMessageBox.warning") as warning:
        dialog.accept()
        assert warning.call_count == 1
        assert dialog.result() != QDialog.DialogCode.Accepted
    dialog.restore_defaults()
    assert dialog.editors["rect"].keySequence().toString() == "R"
    dialog.accept()
    assert dialog.result() == QDialog.DialogCode.Accepted
    assert dialog.values == values
    dialog.deleteLater()
    assert app is not None


def test_dialog_records_pressed_key_and_cancel_does_not_save():
    app = QApplication.instance() or QApplication([])
    dialog = ShortcutDialog(load_shortcuts())
    dialog.show()
    editor = dialog.editors["rect"]
    editor.setFocus()
    app.processEvents()
    QTest.keyClick(editor, Qt.Key.Key_F5)
    assert editor.keySequence().toString() == "F5"
    dialog.reject()
    assert load_shortcuts()["rect"] == "R"
    dialog.deleteLater()


def test_shortcut_validation_rejects_reserved_and_empty_keys():
    defaults = {key: value for key, _, value in SHORTCUTS}
    for value in ("Ctrl+N", "Alt+F4", ""):
        invalid = dict(defaults, rect=value)
        with pytest.raises(ValueError):
            validate_shortcuts(invalid)


def test_custom_shortcuts_apply_persist_and_do_not_capture_typing(monkeypatch):
    from yolo26_app.ui import annotation

    app = QApplication.instance() or QApplication([])
    changed = dict(load_shortcuts(), rect="T", confirm="F2", next="F3", undo="U", cancel="F4")

    class Dialog:
        values = changed
        def __init__(self, values, parent): pass
        def exec(self): return QDialog.DialogCode.Accepted

    monkeypatch.setattr(annotation, "ShortcutDialog", Dialog)
    widget = AnnotateWidget()
    with patch.object(widget, "_load_image"):
        widget._add_image_item("first.jpg")
        widget._add_image_item("second.jpg")
        widget._image_list_widget.setCurrentRow(0)
        widget.show()
        widget._view.setFocus()
        app.processEvents()
        widget._edit_shortcuts()
        widget._set_tool("select")
        QTest.keyClick(widget._view, Qt.Key.Key_R)
        assert widget._scene.current_tool == "select"
        QTest.keyClick(widget._view, Qt.Key.Key_T)
        assert widget._scene.current_tool == "rect"
        QTest.keyClick(widget._view, Qt.Key.Key_Down)
        assert widget._image_list_widget.currentRow() == 0
        QTest.keyClick(widget._view, Qt.Key.Key_F3)
        assert widget._image_list_widget.currentRow() == 1
        widget._scene.set_tool("sam")
        with patch.object(widget, "_sam_predict_async") as predict:
            QTest.keyClick(widget._view, Qt.Key.Key_Return)
            predict.assert_not_called()
            QTest.keyClick(widget._view, Qt.Key.Key_F2)
            predict.assert_called_once()
        widget._scene._sam_points.append(QPointF(3, 3))
        widget._scene._sam_labels.append(1)
        QTest.keyClick(widget._view, Qt.Key.Key_Escape)
        assert widget._scene.get_sam_input_points() != (None, None)
        QTest.keyClick(widget._view, Qt.Key.Key_F4)
        assert widget._scene.current_tool == "select"
        ann = AnnotationItem(0, QRectF(1, 1, 10, 10))
        widget._scene._annotations.append(ann)
        widget._scene._undo_stack.append(("add", 0, ann))
        widget._scene._draw_annotation(ann, 0)
        QTest.keyClick(widget._view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier)
        assert len(widget._scene.get_annotations()) == 1
        QTest.keyClick(widget._view, Qt.Key.Key_U)
        assert not widget._scene.get_annotations()
        QTest.keyClick(widget._view, Qt.Key.Key_Z, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier)
        assert len(widget._scene.get_annotations()) == 1
        assert "T" in widget._btn_rect.toolTip()
        field = QLineEdit(widget)
        widget.layout().addWidget(field)
        field.show()
        field.setFocus()
        app.processEvents()
        QTest.keyClicks(field, "t")
        assert field.text() == "t"
        assert widget._scene.current_tool == "select"
    assert load_shortcuts()["rect"] == "T"
    widget.close()
    widget.deleteLater()
    replacement = AnnotateWidget()
    assert replacement._shortcut_values["rect"] == "T"
    replacement.close()
    replacement.deleteLater()
