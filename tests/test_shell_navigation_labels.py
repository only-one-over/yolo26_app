import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication
except ImportError as exc:
    raise unittest.SkipTest("PyQt6 is required for shell UI tests") from exc

from yolo26_app.ui.shell.window import MainWindow


class ShellNavigationLabelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_navigation_and_workspace_actions_have_visible_labels_and_icons(self):
        with patch("yolo26_app.ui.shell.window.QTimer.singleShot"):
            window = MainWindow()

        try:
            self.assertEqual(
                [button.text() for button in window.nav_buttons],
                ["标注", "训练", "测试"],
            )
            self.assertTrue(all(not button.icon().isNull() for button in window.nav_buttons))
            self.assertTrue(
                all(
                    button.toolButtonStyle()
                    == Qt.ToolButtonStyle.ToolButtonTextUnderIcon
                    for button in window.nav_buttons
                )
            )
            self.assertEqual(window._settings_btn.text(), "设置")
            self.assertFalse(window._settings_btn.icon().isNull())
            self.assertEqual(
                window._settings_btn.toolButtonStyle(),
                Qt.ToolButtonStyle.ToolButtonTextUnderIcon,
            )
            self.assertEqual(window._new_btn.text(), "新建")
            self.assertFalse(window._new_btn.icon().isNull())
            self.assertEqual(window._refresh_btn.text(), "刷新")
            self.assertFalse(window._refresh_btn.icon().isNull())
            self.assertEqual(window._sidebar.width(), 80)
        finally:
            window.deleteLater()


if __name__ == "__main__":
    unittest.main()
