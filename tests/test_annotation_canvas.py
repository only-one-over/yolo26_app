from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

try:
    from PyQt6.QtCore import QPointF, QRectF
    from PyQt6.QtGui import QPolygonF
except ImportError as exc:
    pytest.skip("PyQt6 is required for annotation canvas tests", allow_module_level=True)

from yolo26_app.core.annotation_canvas import AnnotationItem, _clone_annotation


def test_clone_annotation_copies_qt_geometry_without_deepcopy():
    polygon = QPolygonF([QPointF(1, 2), QPointF(3, 4), QPointF(5, 6)])
    original = AnnotationItem(
        class_index=2,
        rect=QRectF(10, 20, 30, 40),
        polygon=polygon,
        item_type="obb",
        keypoints=[QPointF(7, 8)],
        angle=0.75,
    )

    clone = _clone_annotation(original)

    assert clone is not original
    assert clone.class_index == original.class_index
    assert clone.rect == original.rect
    assert clone.polygon == original.polygon
    assert clone.keypoints == original.keypoints
    assert clone.angle == original.angle
    clone.polygon[0] = QPointF(99, 100)
    clone.keypoints[0] = QPointF(101, 102)
    assert original.polygon.at(0) == QPointF(1, 2)
    assert original.keypoints[0] == QPointF(7, 8)
