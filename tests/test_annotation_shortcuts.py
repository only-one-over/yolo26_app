import os
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from yolo26_app.ui.annotation import AnnotateWidget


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
