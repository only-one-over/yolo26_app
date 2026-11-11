import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

try:
    from PyQt6.QtWidgets import QLineEdit
except ImportError:
    pytest.skip("PyQt6 is required for annotation export tests", allow_module_level=True)

from yolo26_app.ui.annotation import AnnotateWidget


class _ExportWidgetStub:
    _annotations_dict = {
        "image.jpg": [SimpleNamespace(item_type="rect")],
    }
    _label_manager = SimpleNamespace(get_all_classes=lambda: ["person"])

    def _save_current_annotations(self):
        pass

    def window(self):
        return SimpleNamespace(current_project_config=object())

    def _generate_default_dataset_name(self, datasets_dir):
        return "dataset1"


def test_export_dataset_uses_pyqt6_line_edit_echo_mode(tmp_path):
    with (
        patch(
            "yolo26_app.ui.annotation.ProjectManager.get_dataset_dir",
            return_value=tmp_path,
        ),
        patch(
            "yolo26_app.ui.annotation.QInputDialog.getText",
            return_value=("", False),
        ) as get_text,
    ):
        AnnotateWidget._export_dataset(_ExportWidgetStub())

    assert get_text.call_args.args[3] is QLineEdit.EchoMode.Normal
