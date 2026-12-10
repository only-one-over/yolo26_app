"""User-configurable shortcuts for the annotation workspace."""

import json

from PyQt6.QtCore import QSettings
from PyQt6.QtGui import QKeySequence
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QKeySequenceEdit, QLabel, QMessageBox,
    QScrollArea, QVBoxLayout, QWidget,
)


SHORTCUTS = (
    ("rect", "矩形标注", "R"),
    ("obb", "旋转框", "O"),
    ("polygon", "多边形标注", "P"),
    ("keypoint", "关键点", "K"),
    ("select", "选择", "A"),
    ("sam", "SAM 分割", "S"),
    ("previous", "上一张图片", "Up"),
    ("next", "下一张图片", "Down"),
    ("next_alt", "下一张图片（备用）", "Shift+Space"),
    ("delete", "删除标注", "Space"),
    ("delete_alt", "删除标注（备用）", "Delete"),
    ("undo", "撤销", "Ctrl+Z"),
    ("redo", "重做", "Ctrl+Shift+Z"),
    ("confirm", "确认标注", "Return"),
    ("confirm_alt", "确认标注（数字键盘）", "Enter"),
    ("cancel", "取消当前操作", "Esc"),
)
SETTINGS_KEY = "annotation/shortcuts"
RESERVED = {"Ctrl+N", "Ctrl+O", "Ctrl+Q", "Alt+F4"}


def validate_shortcuts(values):
    seen = {}
    normalized = {}
    reserved = {QKeySequence(key).toString(QKeySequence.SequenceFormat.PortableText) for key in RESERVED}
    for key, label, _ in SHORTCUTS:
        sequence = QKeySequence(values.get(key, ""), QKeySequence.SequenceFormat.PortableText)
        text = sequence.toString(QKeySequence.SequenceFormat.PortableText)
        if sequence.isEmpty() or sequence.count() != 1 or not text:
            raise ValueError(f"“{label}”需要一个有效快捷键")
        if text in reserved:
            raise ValueError(f"“{text}”已被程序菜单使用，请选择其他快捷键")
        if text in seen:
            raise ValueError(f"“{label}”和“{seen[text]}”使用了相同的快捷键：{text}")
        seen[text] = label
        normalized[key] = text
    return normalized


def load_shortcuts():
    defaults = {key: default for key, _, default in SHORTCUTS}
    settings = QSettings("YOLO26", "YOLO26 App")
    try:
        stored = json.loads(str(settings.value(SETTINGS_KEY, "{}")))
        if not isinstance(stored, dict):
            return validate_shortcuts(defaults)
        defaults.update({key: value for key, value in stored.items() if key in defaults and isinstance(value, str)})
        return validate_shortcuts(defaults)
    except (ValueError, TypeError):
        return validate_shortcuts({key: default for key, _, default in SHORTCUTS})


class ShortcutDialog(QDialog):
    def __init__(self, values, parent=None):
        super().__init__(parent)
        self.setWindowTitle("标注快捷键设置")
        self.resize(440, 600)
        self.values = dict(values)
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("点击输入框后按下需要的按键组合；按“确定”保存。"))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        fields = QWidget()
        form = QFormLayout(fields)
        self.editors = {}
        for key, label, _ in SHORTCUTS:
            editor = QKeySequenceEdit(QKeySequence(values[key], QKeySequence.SequenceFormat.PortableText))
            editor.setMaximumSequenceLength(1)
            editor.setAccessibleName(label)
            self.editors[key] = editor
            form.addRow(label, editor)
        scroll.setWidget(fields)
        layout.addWidget(scroll)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel | QDialogButtonBox.StandardButton.RestoreDefaults)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("确定")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).setText("恢复默认")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults).clicked.connect(self.restore_defaults)
        layout.addWidget(buttons)

    def restore_defaults(self):
        for key, _, default in SHORTCUTS:
            self.editors[key].setKeySequence(QKeySequence(default))

    def accept(self):
        try:
            self.values = validate_shortcuts({
                key: editor.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
                for key, editor in self.editors.items()
            })
        except ValueError as exc:
            QMessageBox.warning(self, "快捷键冲突", str(exc))
            return
        super().accept()
