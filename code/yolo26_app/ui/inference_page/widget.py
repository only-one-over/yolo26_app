import time
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap, QCloseEvent
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from yolo26_app.core.config import ProjectConfig
from yolo26_app.core.logger import get_logger
from yolo26_app.core.predictor import YOLOPredictor
from yolo26_app.core.realsense_camera import RealSenseCamera
from yolo26_app.ui import styles
from yolo26_app.ui.export_dialog import ExportDialog
from yolo26_app.ui.inference_page.cache import cache_root

logger = get_logger(__name__)


from yolo26_app.ui.inference_page.workers import (
    _ExportWorker,
    _BatchHistoryWorker,
    _BatchPredictWorker,
    _BatchReadWorker,
    _CaptureWorker,
    _ImagePredictWorker,
    _InferenceWorker,
    _ModelLoadWorker,
    _ValidateWorker,
)


class TestWidget(QWidget):
    model_loaded = pyqtSignal(object)

    # 模型任务状态机
    STATE_IDLE = "idle"
    STATE_LOADING = "loading"
    STATE_PREDICTING = "predicting"
    STATE_VALIDATING = "validating"
    STATE_EXPORTING = "exporting"

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.predictor = YOLOPredictor()
        self._capture_worker = None
        self._retired_capture_workers = []
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_timeout)
        self._capture_fps = 0.0
        self._inference_started = 0.0
        self._inference_count = 0
        self._awaiting_inference = False
        self._project_config: Optional[ProjectConfig] = None
        self.rs_camera = RealSenseCamera()
        self._show_depth = False
        self._batch_images: List[str] = []
        self._batch_index: int = 0
        self._batch_cache = []
        self._batch_predict_worker = None
        self._batch_history_worker = None
        self._batch_reader = None
        self._retired_batch_readers = []
        self._batch_path = None
        self._inference_worker: Optional[_InferenceWorker] = None
        self._retired_inference_workers: List[_InferenceWorker] = []
        self._last_frame: Optional[np.ndarray] = None
        self._image_predict_worker: Optional[_ImagePredictWorker] = None
        self._model_load_worker: Optional[_ModelLoadWorker] = None
        self._validate_worker: Optional[_ValidateWorker] = None
        self._export_worker: Optional[_ExportWorker] = None
        self._model_state: str = self.STATE_IDLE
        self._init_ui()

    def _init_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left panel: controls (minimum 360px, scrollable, resizable via splitter)
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.Shape.NoFrame)
        left_scroll.setMinimumWidth(360)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        # Right panel: results (elastic)
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 12, 12, 12)
        right_layout.setSpacing(8)

        model_group = QGroupBox("模型设置")
        model_group.setObjectName("configCard")
        model_form = QFormLayout()
        model_form.setSpacing(4)
        model_group.setLayout(model_form)

        path_layout = QHBoxLayout()
        self.model_path_edit = QLineEdit()
        self.model_path_edit.setPlaceholderText(
            "选择模型文件 (.pt/.onnx/.torchscript/.xml/.engine)"
        )
        path_layout.addWidget(self.model_path_edit)
        self.browse_btn = QPushButton("浏览")
        self.browse_btn.clicked.connect(self._on_browse_model)
        path_layout.addWidget(self.browse_btn)
        model_form.addRow("模型路径:", path_layout)

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.01, 1.0)
        self.conf_spin.setValue(0.25)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setDecimals(2)
        model_form.addRow("置信度阈值:", self.conf_spin)

        self.iou_spin = QDoubleSpinBox()
        self.iou_spin.setRange(0.01, 1.0)
        self.iou_spin.setValue(0.7)
        self.iou_spin.setSingleStep(0.05)
        self.iou_spin.setDecimals(2)
        model_form.addRow("IoU阈值:", self.iou_spin)

        # 高级预测参数（可折叠）
        self._advanced_widgets: list = []
        self._advanced_toggle_btn = QPushButton("高级参数 ▼")
        self._advanced_toggle_btn.setCheckable(True)
        self._advanced_toggle_btn.setChecked(False)
        self._advanced_toggle_btn.clicked.connect(self._toggle_advanced_params)
        model_form.addRow(self._advanced_toggle_btn)

        self.imgsz_spin = QSpinBox()
        self.imgsz_spin.setRange(32, 2048)
        self.imgsz_spin.setValue(640)
        self.imgsz_spin.setSingleStep(32)
        model_form.addRow("推理尺寸 (imgsz):", self.imgsz_spin)
        self._advanced_widgets.append(self.imgsz_spin)

        self.device_combo = QComboBox()
        self.device_combo.addItem("自动", "")
        self.device_combo.addItem("CPU", "cpu")
        self.device_combo.addItem("GPU (0)", "0")
        model_form.addRow("设备 (device):", self.device_combo)
        self._advanced_widgets.append(self.device_combo)

        self.max_det_spin = QSpinBox()
        self.max_det_spin.setRange(1, 1000)
        self.max_det_spin.setValue(300)
        model_form.addRow("最大检测数 (max_det):", self.max_det_spin)
        self._advanced_widgets.append(self.max_det_spin)

        # 初始隐藏高级参数控件
        for w in self._advanced_widgets:
            w.setVisible(False)

        self.load_model_btn = QPushButton("加载模型")
        self.load_model_btn.clicked.connect(self._on_load_model)
        model_form.addRow(self.load_model_btn)

        self.model_state_label = QLabel("状态: 空闲")
        model_form.addRow(self.model_state_label)

        input_group = QGroupBox("推理输入")
        input_group.setObjectName("configCard")
        input_layout = QHBoxLayout()
        input_group.setLayout(input_layout)

        self.image_btn = QPushButton("选择图片")
        self.image_btn.clicked.connect(self._on_select_image)
        input_layout.addWidget(self.image_btn)

        self.dir_btn = QPushButton("选择图片目录")
        self.dir_btn.clicked.connect(self._select_image_directory)
        input_layout.addWidget(self.dir_btn)

        self.video_btn = QPushButton("选择视频")
        self.video_btn.clicked.connect(self._on_select_video)
        input_layout.addWidget(self.video_btn)

        self.camera_btn = QPushButton("打开摄像头")
        self.camera_btn.clicked.connect(self._on_open_camera)
        input_layout.addWidget(self.camera_btn)

        realsense_group = QGroupBox("RealSense")
        realsense_group.setObjectName("configCard")
        rs_layout = QVBoxLayout(realsense_group)
        rs_layout.setSpacing(4)

        self.rs_device_combo = QComboBox()
        self.rs_device_combo.setPlaceholderText("选择 RealSense 设备")
        self.rs_device_combo.setMinimumWidth(160)
        rs_layout.addWidget(self.rs_device_combo)

        self.rs_refresh_btn = QPushButton("刷新设备")
        self.rs_refresh_btn.clicked.connect(self._on_refresh_rs_devices)
        rs_layout.addWidget(self.rs_refresh_btn)

        self.rs_camera_btn = QPushButton("打开 RealSense")
        self.rs_camera_btn.clicked.connect(self._on_open_rs_camera)
        rs_layout.addWidget(self.rs_camera_btn)

        self.depth_check = QCheckBox("显示深度图")
        self.depth_check.toggled.connect(self._on_depth_check_toggled)
        rs_layout.addWidget(self.depth_check)

        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self._on_stop)
        self.stop_btn.setEnabled(False)
        rs_layout.addWidget(self.stop_btn)

        self.result_label = QLabel("等待推理...")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.result_label.setStyleSheet(styles.RESULT_LABEL_STYLE)

        results_group = QGroupBox("结果与指标")
        results_layout = QVBoxLayout()
        results_layout.setSpacing(4)
        results_group.setLayout(results_layout)

        stats_layout = QHBoxLayout()
        self.det_count_label = QLabel("检测数量: 0")
        stats_layout.addWidget(self.det_count_label)
        self.fps_label = QLabel("FPS: 0")
        stats_layout.addWidget(self.fps_label)
        self.prev_btn = QPushButton("上一张")
        self.prev_btn.clicked.connect(self._prev_batch_image)
        self.prev_btn.setVisible(False)
        stats_layout.addWidget(self.prev_btn)
        self.next_btn = QPushButton("下一张")
        self.next_btn.clicked.connect(self._next_batch_image)
        self.next_btn.setVisible(False)
        stats_layout.addWidget(self.next_btn)
        self.history_btn = QPushButton("历史结果")
        self.history_btn.clicked.connect(self._open_batch_history)
        stats_layout.addWidget(self.history_btn)
        self.clear_cache_btn = QPushButton("清理缓存")
        self.clear_cache_btn.clicked.connect(self._delete_batch_history)
        stats_layout.addWidget(self.clear_cache_btn)
        self.validate_btn = QPushButton("验证模型")
        self.validate_btn.clicked.connect(self._on_validate)
        stats_layout.addWidget(self.validate_btn)
        self.export_btn = QPushButton("导出模型")
        self.export_btn.clicked.connect(self._on_export_clicked)
        stats_layout.addWidget(self.export_btn)
        results_layout.addLayout(stats_layout)

        self.batch_progress = QProgressBar()
        self.batch_progress.setVisible(False)
        results_layout.addWidget(self.batch_progress)
        self.batch_navigation = QWidget()
        batch_nav_layout = QHBoxLayout(self.batch_navigation)
        batch_nav_layout.setContentsMargins(0, 0, 0, 0)
        self.batch_slider = QSlider(Qt.Orientation.Horizontal)
        self.batch_slider.setTracking(False)
        self.batch_slider.valueChanged.connect(self._go_to_batch_image)
        batch_nav_layout.addWidget(self.batch_slider)
        self.batch_number = QSpinBox()
        self.batch_number.setKeyboardTracking(False)
        self.batch_number.valueChanged.connect(self._go_to_batch_image)
        batch_nav_layout.addWidget(self.batch_number)
        self.batch_total_label = QLabel()
        batch_nav_layout.addWidget(self.batch_total_label)
        self.batch_navigation.setVisible(False)
        results_layout.addWidget(self.batch_navigation)

        self.val_result_group = QGroupBox("验证结果")
        val_layout = QVBoxLayout()
        self.val_result_group.setLayout(val_layout)
        # detect/segment/pose 通用标签
        self.val_map50_label = QLabel("mAP50: -")
        val_layout.addWidget(self.val_map50_label)
        self.val_map50_95_label = QLabel("mAP50-95: -")
        val_layout.addWidget(self.val_map50_95_label)
        # segment 任务额外显示 box 指标
        self.val_box_map50_label = QLabel("Box mAP50: -")
        self.val_box_map50_label.setVisible(False)
        val_layout.addWidget(self.val_box_map50_label)
        self.val_box_map50_95_label = QLabel("Box mAP50-95: -")
        self.val_box_map50_95_label.setVisible(False)
        val_layout.addWidget(self.val_box_map50_95_label)
        # classify 任务显示准确率
        self.val_top1_label = QLabel("Top-1 Acc: -")
        self.val_top1_label.setVisible(False)
        val_layout.addWidget(self.val_top1_label)
        self.val_top5_label = QLabel("Top-5 Acc: -")
        self.val_top5_label.setVisible(False)
        val_layout.addWidget(self.val_top5_label)
        # 任务类型标签
        self.val_task_label = QLabel("任务类型: -")
        val_layout.addWidget(self.val_task_label)
        self.val_result_group.setVisible(False)
        results_layout.addWidget(self.val_result_group)

        # --- Left panel: controls ---
        left_layout.addWidget(model_group)
        left_layout.addWidget(input_group)
        left_layout.addWidget(realsense_group)
        left_layout.addStretch()

        # --- Right panel: results ---
        right_layout.addWidget(self.result_label, 1)
        right_layout.addWidget(results_group)

        left_scroll.setWidget(left_container)
        splitter.addWidget(left_scroll)
        splitter.addWidget(right_panel)
        splitter.setSizes([360, 800])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        outer_layout.addWidget(splitter)

    def _toggle_advanced_params(self) -> None:
        visible = self._advanced_toggle_btn.isChecked()
        for w in self._advanced_widgets:
            w.setVisible(visible)
        self._advanced_toggle_btn.setText("高级参数 ▲" if visible else "高级参数 ▼")

    def _get_advanced_params(self) -> dict:
        """获取高级预测参数"""
        return {
            "imgsz": self.imgsz_spin.value(),
            "device": self.device_combo.currentData() or "",
            "max_det": self.max_det_spin.value(),
        }

    def set_project_config(self, config: Optional[ProjectConfig]) -> None:
        if self._capture_worker is not None:
            self._on_stop()
        if self._batch_history_worker is not None:
            self._batch_history_worker.cancelled = True
        self._clear_batch()
        if config is None:
            # 自由空间模式:清空
            self._project_config = None
            self.model_path_edit.setText("")
            if hasattr(self, "_batch_images"):
                self._batch_images = []
            if hasattr(self, "_batch_index"):
                self._batch_index = 0
            if hasattr(self, "prev_btn"):
                self.prev_btn.setVisible(False)
            if hasattr(self, "next_btn"):
                self.next_btn.setVisible(False)
            return
        self._project_config = config
        # 清空模型路径(无论新工作区间是否有 best.pt)
        runs_dir = Path(config.project_path) / "runs"
        best_path = ""
        if runs_dir.exists():
            best_paths = list(runs_dir.rglob("best.pt"))
            if best_paths:
                best_paths.sort(key=lambda p: p.stat().st_mtime, reverse=True)
                best_path = str(best_paths[0])
        self.model_path_edit.setText(best_path)
        # 清空批量推理图片列表
        if hasattr(self, "_batch_images"):
            self._batch_images = []
        if hasattr(self, "_batch_index"):
            self._batch_index = 0
        if hasattr(self, "prev_btn"):
            self.prev_btn.setVisible(False)
        if hasattr(self, "next_btn"):
            self.next_btn.setVisible(False)

    def _get_project_subdir(self, subdir: str) -> str:
        """返回工作区间下指定子目录路径,若不存在则回退到用户主目录。"""
        if self._project_config is not None:
            candidate = Path(self._project_config.project_path) / subdir
            if candidate.is_dir():
                return str(candidate)
        return str(Path.home())

    def _on_browse_model(self) -> None:
        start_dir = str(Path.home())
        if self._project_config is not None:
            models_dir = Path(self._project_config.project_path) / "models"
            runs_dir = Path(self._project_config.project_path) / "runs"
            if models_dir.is_dir():
                start_dir = str(models_dir)
            elif runs_dir.is_dir():
                start_dir = str(runs_dir)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择模型文件",
            start_dir,
            "模型文件 (*.pt *.onnx *.torchscript *.xml *.engine);;PyTorch (*.pt);;ONNX (*.onnx);;TorchScript (*.torchscript);;OpenVINO (*.xml);;TensorRT (*.engine);;所有文件 (*)",
        )
        if path:
            self.model_path_edit.setText(path)

    _STATE_TEXTS = {
        "idle": "空闲",
        "loading": "加载中",
        "predicting": "推理中",
        "validating": "验证中",
        "exporting": "导出中",
    }

    def _set_model_state(self, state: str) -> None:
        """Update model task state and refresh the UI label."""
        self._model_state = state
        self.predictor.session.set_state(state, self.device_combo.currentData() or "")
        text = self._STATE_TEXTS.get(state, state)
        self.model_state_label.setText(f"状态: {text}")

    def _check_model_busy(self) -> bool:
        """检查是否有模型任务正在运行，弹窗提示并返回 True。"""
        state_labels = {
            self.STATE_LOADING: "模型加载中",
            self.STATE_PREDICTING: "实时推理中，请先点击停止",
            self.STATE_VALIDATING: "模型验证中",
            self.STATE_EXPORTING: "模型导出中",
        }
        label = state_labels.get(self._model_state)
        if self._batch_history_worker is not None:
            label = "正在处理缓存历史"
        elif any(worker.isRunning() for worker in self._retired_capture_workers):
            label = "正在停止视频采集"
        if label:
            QMessageBox.warning(self, "提示", f"{label}，请等待完成后再操作")
            return True
        return False

    def _on_load_model(self) -> None:
        model_path = self.model_path_edit.text().strip()
        if not model_path:
            QMessageBox.warning(self, "验证失败", "请先输入或选择模型路径")
            return
        if self._check_model_busy():
            return
        if model_path.lower().endswith((".pt", ".pth")):
            trusted = QMessageBox.warning(
                self,
                "确认模型来源",
                "PyTorch 权重可能在加载时执行序列化代码。"
                "请仅加载由你训练或来自可信官方来源的模型。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if trusted != QMessageBox.StandardButton.Yes:
                return
        # For ONNX files, try to infer or ask for task type (UI thread, 快速操作)
        task = ""
        if model_path.lower().endswith(".onnx"):
            task = self.predictor._guess_onnx_task(model_path)
            if not task:
                items = ["detect", "segment", "pose", "obb", "classify"]
                item, ok = QInputDialog.getItem(
                    self,
                    "选择任务类型",
                    "无法自动推断 ONNX 模型的任务类型，请选择：\n\n"
                    "• detect — 目标检测\n"
                    "• segment — 实例分割\n"
                    "• pose — 关键点检测\n"
                    "• obb — 旋转框检测\n"
                    "• classify — 图像分类",
                    items,
                    0,
                    False,
                )
                if ok:
                    task = item
                else:
                    task = "detect"
        # 后台线程加载模型，避免 ONNX warmup / CUDA 初始化阻塞 UI
        self.load_model_btn.setEnabled(False)
        self.load_model_btn.setText("加载中...")
        self._set_model_state(self.STATE_LOADING)
        self._model_load_worker = _ModelLoadWorker(self.predictor, model_path, task)
        self._model_load_worker.finished_signal.connect(self._on_model_loaded)
        self._model_load_worker.start()

    def _on_model_loaded(
        self, success: bool, model_path: str, info: dict, error_message: str = ""
    ) -> None:
        self.load_model_btn.setEnabled(True)
        self.load_model_btn.setText("加载模型")
        self._model_load_worker = None
        self._set_model_state(self.STATE_IDLE)
        if success:
            self._clear_batch()
            task = info.get("task", "unknown")
            names = info.get("class_names", [])
            ext = Path(model_path).suffix.lower()
            format_names = {
                ".pt": "PyTorch",
                ".onnx": "ONNX",
                ".torchscript": "TorchScript",
                ".xml": "OpenVINO",
                ".engine": "TensorRT",
            }
            model_format = format_names.get(ext, ext)
            msg = f"模型加载成功\n格式: {model_format}\n任务类型: {task}\n类别数: {len(names)}"
            if names:
                msg += f"\n类别: {', '.join(names[:10])}"
                if len(names) > 10:
                    msg += "..."
            self.model_loaded.emit(self.predictor.session)
            QMessageBox.information(self, "成功", msg)
        else:
            self._show_model_load_error(error_message)

    def _show_model_load_error(self, error_message: str = "") -> None:
        detail = error_message or self.predictor.get_last_load_error() or "未获取到底层错误信息。"
        QMessageBox.critical(self, "模型加载失败", f"模型加载失败：\n{detail}")

    def _on_select_image(self) -> None:
        if self._check_model_busy():
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择图片",
            self._get_project_subdir("images"),
            "图片文件 (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)",
        )
        if not path:
            return
        self._clear_batch()
        self._run_image_predict(path)

    def _select_image_directory(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "提示", "请先加载模型")
            return
        if self._check_model_busy():
            return
        dir_path = QFileDialog.getExistingDirectory(
            self, "选择图片目录", self._get_project_subdir("images")
        )
        if not dir_path:
            return
        self._clear_batch()
        self._set_model_state(self.STATE_PREDICTING)
        self.batch_progress.setRange(0, 0)
        self.batch_progress.setFormat("预处理图片: %v/%m")
        self.batch_progress.setVisible(True)
        self.stop_btn.setEnabled(True)
        self.result_label.setText("正在扫描图片目录...")
        self._batch_predict_worker = _BatchPredictWorker(
            self.predictor, dir_path, self.conf_spin.value(),
            self.iou_spin.value(), cache_root(self._project_config), **self._get_advanced_params()
        )
        worker = self._batch_predict_worker
        worker.scanned_signal.connect(self._on_batch_scanned)
        worker.progress_signal.connect(self.batch_progress.setValue)
        worker.done_signal.connect(self._on_batch_done)
        worker.error_signal.connect(self._on_batch_error)
        worker.stop_status_signal.connect(self._on_stop_status)
        worker.finished.connect(self._on_batch_finished)
        worker.finished.connect(worker.deleteLater)
        worker.start()

    def _on_batch_scanned(self, total: int) -> None:
        worker = self._batch_predict_worker
        if worker is not None and not worker.stop_requested:
            self.batch_progress.setRange(0, total)
            self.batch_progress.setValue(0)
            self.result_label.setText("正在预处理图片...")
    def _clear_batch(self) -> None:
        if self._batch_predict_worker is not None:
            self._batch_predict_worker.request_stop()
        self._clear_batch_reader_only()
        self._batch_path = None
        self._batch_images = []
        self._batch_cache = []
        self._batch_index = 0
        self.prev_btn.setVisible(False)
        self.next_btn.setVisible(False)
        self.batch_navigation.setVisible(False)
        self.batch_progress.setVisible(False)
        self.result_label.setText("等待推理...")
        self.det_count_label.setText("检测数量: 0")
        self.fps_label.setText("FPS: 0")

    def _dispose_batch_reader(self, reader) -> None:
        if reader in self._retired_batch_readers:
            self._retired_batch_readers.remove(reader)
        reader.deleteLater()

    def _on_batch_done(self, batch) -> None:
        if self._batch_predict_worker is None or self._batch_predict_worker.stop_requested:
            return
        self._open_batch(*batch)

    def _open_batch(self, path, manifest) -> None:
        self._clear_batch_reader_only()
        self._batch_path = path
        self._batch_cache = manifest["images"]
        self._batch_images = [item["source"] for item in self._batch_cache]
        self._batch_index = 0
        self._batch_reader = _BatchReadWorker(path, self._batch_cache)
        self._batch_reader.result_signal.connect(self._on_batch_image_read)
        self._batch_reader.start()
        total = len(self._batch_cache)
        self.batch_slider.setRange(1, total)
        self.batch_number.setRange(1, total)
        self.batch_total_label.setText(f"/ {total}")
        self.prev_btn.setVisible(True)
        self.next_btn.setVisible(True)
        self.batch_navigation.setVisible(True)
        self.batch_progress.setVisible(False)
        self._show_batch_image()

    def _clear_batch_reader_only(self) -> None:
        reader, self._batch_reader = self._batch_reader, None
        if reader is not None:
            reader.stop()
            self._retired_batch_readers.append(reader)
            reader.finished.connect(lambda: self._dispose_batch_reader(reader))

    def stop_batch_reader(self) -> None:
        reader = self._batch_reader
        self._clear_batch_reader_only()
        if reader is not None:
            reader.wait(500)

    def _start_history_worker(self, operation, action, path=None, *, readers=()):
        worker = _BatchHistoryWorker(cache_root(self._project_config), operation, path, readers=readers)
        self._batch_history_worker = worker
        worker.finished.connect(lambda: self._on_history_finished(worker, action))
        worker.start()

    def _on_history_finished(self, worker, action):
        self._batch_history_worker = None
        worker.deleteLater()
        if worker.cancelled:
            return
        if worker.error is not None:
            QMessageBox.warning(self, "缓存错误", worker.error)
        elif worker.operation == "open":
            self._open_batch(*worker.result)
        elif worker.operation == "list":
            self._choose_history(worker.result, action)

    def _choose_history(self, batches, action):
        if not batches:
            QMessageBox.information(self, "提示", "没有可用的历史结果")
            return
        title = "历史结果" if action == "open" else "清理缓存"
        labels = [f"{path.name}（{data['count']} 张）" for path, data in batches]
        label, ok = QInputDialog.getItem(self, title, "选择批次:", labels, 0, False)
        if not ok or label not in labels:
            return
        path, _ = batches[labels.index(label)]
        if action == "delete":
            if QMessageBox.question(self, "确认清理", f"删除缓存 {path.name}？") != QMessageBox.StandardButton.Yes:
                return
            if self._batch_path == path:
                self._clear_batch()
            readers = [reader for reader in self._retired_batch_readers if reader.batch == path and reader.isRunning()]
        else:
            readers = []
        self._start_history_worker(action, action, path, readers=readers)

    def _open_batch_history(self) -> None:
        if self._check_model_busy():
            return
        self._start_history_worker("list", "open")

    def _delete_batch_history(self) -> None:
        if self._check_model_busy():
            return
        self._start_history_worker("list", "delete")

    def _on_batch_error(self, message: str) -> None:
        worker = self._batch_predict_worker
        if worker is None or worker.stop_requested:
            return
        self._clear_batch()
        self.result_label.setText("图片预处理失败")
        QMessageBox.warning(self, "警告", f"图片预处理出错:\n{message}")

    def _on_batch_finished(self) -> None:
        self._batch_predict_worker = None
        self.stop_btn.setEnabled(False)
        self._set_model_state(self.STATE_IDLE)

    def _go_to_batch_image(self, number: int) -> None:
        if self._batch_cache and 1 <= number <= len(self._batch_cache):
            self._batch_index = number - 1
            self._show_batch_image()

    def _show_batch_image(self) -> None:
        if not self._batch_cache:
            return
        if self._batch_reader is None:
            self._batch_reader = _BatchReadWorker(self._batch_path, self._batch_cache)
            self._batch_reader.result_signal.connect(self._on_batch_image_read)
            self._batch_reader.start()
        self._batch_reader.request(self._batch_index)
        self.det_count_label.setText(f"检测数量: {self._batch_cache[self._batch_index]['count']}")
        self.fps_label.setText(f"图片: {self._batch_index + 1}/{len(self._batch_cache)}")
        for control in (self.batch_slider, self.batch_number):
            control.blockSignals(True)
            control.setValue(self._batch_index + 1)
            control.blockSignals(False)

    def _on_batch_image_read(self, index, image, error) -> None:
        if self.sender() is not self._batch_reader or index != self._batch_index:
            return
        if error:
            self.result_label.setText(f"缓存图片读取失败: {error}")
        else:
            self._display_np_image(image)

    def keyPressEvent(self, event) -> None:
        if self._batch_cache and not self.batch_number.hasFocus():
            if event.key() == Qt.Key.Key_Up:
                self._prev_batch_image()
                return
            if event.key() == Qt.Key.Key_Down:
                self._next_batch_image()
                return
        super().keyPressEvent(event)

    def _prev_batch_image(self) -> None:
        if self._batch_index > 0:
            self._batch_index -= 1
            self._show_batch_image()

    def _next_batch_image(self) -> None:
        if self._batch_index < len(self._batch_images) - 1:
            self._batch_index += 1
            self._show_batch_image()

    def _run_image_predict(self, path: str) -> None:
        if self._check_model_busy():
            return
        self.result_label.setText("推理中...")
        self.image_btn.setEnabled(False)
        self.prev_btn.setEnabled(False)
        self.next_btn.setEnabled(False)
        self._set_model_state(self.STATE_PREDICTING)
        adv_params = self._get_advanced_params()
        self._image_predict_worker = _ImagePredictWorker(
            self.predictor,
            path,
            self.conf_spin.value(),
            self.iou_spin.value(),
            imgsz=adv_params["imgsz"],
            device=adv_params["device"],
            max_det=adv_params["max_det"],
        )
        self._image_predict_worker.done_signal.connect(self._on_image_predict_done)
        self._image_predict_worker.error_signal.connect(self._on_image_predict_error)
        self._image_predict_worker.stop_status_signal.connect(self._on_stop_status)
        self._image_predict_worker.start()
        self._image_predict_worker.finished.connect(self._image_predict_worker.deleteLater)
        self._image_predict_worker.finished.connect(
            lambda: setattr(self, "_image_predict_worker", None)
        )

    def _on_image_predict_done(self, annotated: np.ndarray, results: object) -> None:
        self.image_btn.setEnabled(True)
        self.prev_btn.setEnabled(True)
        self.next_btn.setEnabled(True)
        self._set_model_state(self.STATE_IDLE)
        if annotated is not None and annotated.size > 0:
            self._display_np_image(annotated)
            count = 0
            if results is not None:
                try:
                    count = len(results.boxes)
                except Exception:
                    count = 0
            self.det_count_label.setText(f"检测数量: {count}")
            if self._batch_images:
                self.fps_label.setText(f"图片: {self._batch_index + 1}/{len(self._batch_images)}")
            else:
                self.fps_label.setText("FPS: -")
        else:
            QMessageBox.warning(self, "警告", "图片读取或推理失败")

    def _on_image_predict_error(self, msg: str) -> None:
        self.image_btn.setEnabled(True)
        self.prev_btn.setEnabled(True)
        self.next_btn.setEnabled(True)
        self._set_model_state(self.STATE_IDLE)
        QMessageBox.warning(self, "警告", f"图片推理出错:\n{msg}")

    def _on_select_video(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "选择视频",
            self._get_project_subdir("images"),
            "视频文件 (*.mp4 *.avi *.mkv *.mov *.wmv *.flv)",
        )
        if not path:
            return
        self._start_capture(path)

    def _on_open_camera(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        self._start_capture(0)

    def _create_inference_worker(self) -> None:
        worker = _InferenceWorker(self.predictor, parent=None)
        worker.result_signal.connect(self._on_inference_result)
        self._inference_worker = worker

    def _start_inference_worker(self) -> None:
        if self._inference_worker is None:
            self._create_inference_worker()
        worker = self._inference_worker
        if worker is not None and not worker.isRunning():
            worker.start()

    def _dispose_inference_worker(self, worker: _InferenceWorker) -> None:
        if worker in self._retired_inference_workers:
            self._retired_inference_workers.remove(worker)
        worker.deleteLater()

    def _stop_inference_worker(self) -> None:
        worker = self._inference_worker
        self._inference_worker = None
        if worker is None:
            return
        if worker.isRunning():
            self._retired_inference_workers.append(worker)
            worker.finished.connect(lambda: self._dispose_inference_worker(worker))
            worker.stop()
        else:
            worker.deleteLater()

    def _start_capture(self, source: Union[str, int], *, realsense=False) -> None:
        if self._check_model_busy():
            return
        self._on_stop()
        self._clear_batch()
        self._capture_fps = 0.0
        self._inference_started = 0.0
        self._inference_count = 0
        self._awaiting_inference = False
        self._last_frame = None
        worker = _CaptureWorker(source, self.rs_camera if realsense else None)
        self._capture_worker = worker
        self._start_inference_worker()
        self._set_model_state(self.STATE_PREDICTING)
        self.stop_btn.setEnabled(True)
        self.image_btn.setEnabled(False)
        self.video_btn.setEnabled(False)
        self.camera_btn.setEnabled(False)
        self.rs_camera_btn.setEnabled(False)
        self.rs_device_combo.setEnabled(False)
        self.rs_refresh_btn.setEnabled(False)
        worker.start()
        self.timer.start(10)

    def _dispose_capture_worker(self, worker: _CaptureWorker) -> None:
        if worker in self._retired_capture_workers:
            self._retired_capture_workers.remove(worker)
        worker.deleteLater()

    def _stop_capture_worker(self) -> None:
        worker, self._capture_worker = self._capture_worker, None
        if worker is None:
            return
        if worker.isRunning():
            self._retired_capture_workers.append(worker)
            worker.finished.connect(lambda: self._dispose_capture_worker(worker))
            worker.stop()
        else:
            worker.deleteLater()

    def _on_refresh_rs_devices(self) -> None:
        self.rs_device_combo.clear()
        if not RealSenseCamera.is_available():
            self.rs_device_combo.addItem("未安装 pyrealsense2")
            self.rs_camera_btn.setEnabled(False)
            QMessageBox.warning(
                self, "提示", "未检测到 pyrealsense2 库，请先安装:\npip install pyrealsense2"
            )
            return
        devices = RealSenseCamera.list_devices()
        if not devices:
            self.rs_device_combo.addItem("未检测到设备")
            self.rs_camera_btn.setEnabled(False)
            return
        for dev in devices:
            self.rs_device_combo.addItem(f"{dev.name} ({dev.serial})", dev.serial)
        self.rs_camera_btn.setEnabled(True)

    def _on_open_rs_camera(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        serial = self.rs_device_combo.currentData()
        if serial is None:
            QMessageBox.warning(self, "警告", "请先选择一个 RealSense 设备")
            return
        self._start_capture(serial, realsense=True)

    def _on_depth_check_toggled(self, checked: bool) -> None:
        self._show_depth = checked
        if self._capture_worker is not None:
            self._capture_worker.set_show_depth(checked)

    def _on_inference_result(self, annotated: np.ndarray, results: object) -> None:
        if self.sender() is not self._inference_worker or self._capture_worker is None:
            return
        self._awaiting_inference = False
        if self._show_depth and self._capture_worker.realsense is not None:
            return
        if annotated is not None and annotated.size > 0:
            self._display_np_image(annotated)
        elif self._last_frame is not None and self._last_frame.size > 0:
            self._display_np_image(self._last_frame)
        try:
            count = len(results.boxes) if results is not None else 0
        except (TypeError, AttributeError):
            count = 0
        self.det_count_label.setText(f"检测数量: {count}")
        self._inference_count += 1
        now = time.monotonic()
        if not self._inference_started:
            self._inference_started = now
        elapsed = now - self._inference_started
        fps = (self._inference_count - 1) / elapsed if elapsed > 0 else 0.0
        self._set_capture_stats(f"{fps:.1f}")

    def _set_capture_stats(self, inference_fps: str) -> None:
        capture_label = "采集" if self._capture_worker.latest_only else "解码"
        self.fps_label.setText(f"{capture_label}: {self._capture_fps:.1f} FPS | 推理: {inference_fps} FPS")

    def _on_timer_timeout(self) -> None:
        capture = self._capture_worker
        worker = self._inference_worker
        if capture is None or worker is None or self._awaiting_inference:
            return
        item = capture.take_frame()
        if item is None:
            if not capture.isRunning():
                error = capture.error
                self._on_stop()
                if error:
                    QMessageBox.warning(self, "视频读取失败", error)
            return

        frame, depth_image, self._capture_fps = item
        self._last_frame = frame
        if self._show_depth and depth_image is not None:
            self._display_np_image(depth_image)
            self.det_count_label.setText("深度画面")
            self._set_capture_stats("—")
            return
        self._awaiting_inference = True
        worker.submit(frame, self.conf_spin.value(), self.iou_spin.value(), **self._get_advanced_params())

    def _on_stop(self) -> None:
        if self._batch_predict_worker is not None:
            self._clear_batch()
            self.result_label.setText("图片预处理已取消")
            return
        self.timer.stop()
        self._stop_inference_worker()
        self._stop_capture_worker()
        self._last_frame = None
        self._awaiting_inference = False
        # 仅当处于实时推理状态时才重置，避免覆盖 validate/export 状态
        if self._model_state == self.STATE_PREDICTING:
            self._set_model_state(self.STATE_IDLE)
        self.stop_btn.setEnabled(False)
        self.image_btn.setEnabled(True)
        self.video_btn.setEnabled(True)
        self.camera_btn.setEnabled(True)
        self.rs_camera_btn.setEnabled(True)
        self.rs_device_combo.setEnabled(True)
        self.rs_refresh_btn.setEnabled(True)
        self.depth_check.setChecked(False)
        self._show_depth = False

    def has_running_background_workers(self) -> bool:
        workers = [
            self._inference_worker,
            self._capture_worker,
            *self._retired_capture_workers,
            *self._retired_inference_workers,
            self._model_load_worker,
            self._validate_worker,
            self._export_worker,
            self._image_predict_worker,
            self._batch_predict_worker,
            self._batch_history_worker,
            self._batch_reader,
            *self._retired_batch_readers,
        ]
        return any(worker is not None and worker.isRunning() for worker in workers)

    def request_stop_background_workers(self) -> None:
        self._on_stop()
        self._clear_batch_reader_only()
        if self._batch_history_worker is not None:
            self._batch_history_worker.cancelled = True
        for worker in (self._validate_worker, self._export_worker, self._image_predict_worker):
            if worker is not None:
                worker.request_stop()

    def _on_stop_status(self, message: str) -> None:
        """Show that a blocking model operation is still finishing after cancellation."""
        self.model_state_label.setText(f"状态: {message}")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.request_stop_background_workers()
        if self.has_running_background_workers():
            QMessageBox.warning(
                self,
                "任务仍在停止",
                "已请求停止；当前验证、导出或单图推理无法立即取消，将在本阶段完成后停止。",
            )
            event.ignore()
            return
        super().closeEvent(event)

    def _on_validate(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        if self._check_model_busy():
            return
        data_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择验证数据集配置文件",
            self._validation_dialog_start_path(),
            "YAML (*.yaml *.yml)",
        )
        if not data_path:
            return
        self.validate_btn.setEnabled(False)
        self.validate_btn.setText("验证中...")
        self._set_model_state(self.STATE_VALIDATING)
        self._validate_worker = _ValidateWorker(self.predictor, data_path)
        self._validate_worker.done_signal.connect(self._on_validate_done)
        self._validate_worker.error_signal.connect(self._on_validate_error)
        self._validate_worker.stop_status_signal.connect(self._on_stop_status)
        self._validate_worker.finished.connect(lambda: setattr(self, "_validate_worker", None))
        self._validate_worker.start()
        self._validate_worker.finished.connect(self._validate_worker.deleteLater)

    def _validation_dialog_start_path(self) -> str:
        """Choose a useful initial file or directory while always requiring user confirmation."""
        training_data = self.predictor.get_training_data_path()
        if training_data:
            return training_data
        return self._get_project_subdir("datasets")

    def _on_validate_done(self, metrics: dict) -> None:
        self.validate_btn.setEnabled(True)
        self.validate_btn.setText("验证模型")
        self._set_model_state(self.STATE_IDLE)
        if metrics:
            task = metrics.get("task", "detect")
            self.val_task_label.setText(f"任务类型: {task}")
            # 先隐藏所有特定任务标签
            self.val_map50_label.setVisible(False)
            self.val_map50_95_label.setVisible(False)
            self.val_box_map50_label.setVisible(False)
            self.val_box_map50_95_label.setVisible(False)
            self.val_top1_label.setVisible(False)
            self.val_top5_label.setVisible(False)
            # 根据任务类型显示对应指标
            if task == "detect":
                self.val_map50_label.setText(f"mAP50 (box): {metrics.get('map50', 0.0):.4f}")
                self.val_map50_95_label.setText(
                    f"mAP50-95 (box): {metrics.get('map50_95', 0.0):.4f}"
                )
                self.val_map50_label.setVisible(True)
                self.val_map50_95_label.setVisible(True)
            elif task == "segment":
                self.val_map50_label.setText(f"mAP50 (mask): {metrics.get('map50', 0.0):.4f}")
                self.val_map50_95_label.setText(
                    f"mAP50-95 (mask): {metrics.get('map50_95', 0.0):.4f}"
                )
                self.val_map50_label.setVisible(True)
                self.val_map50_95_label.setVisible(True)
                # 可选显示 box 指标
                if "box_map50" in metrics:
                    self.val_box_map50_label.setText(
                        f"mAP50 (box): {metrics.get('box_map50', 0.0):.4f}"
                    )
                    self.val_box_map50_label.setVisible(True)
                if "box_map50_95" in metrics:
                    self.val_box_map50_95_label.setText(
                        f"mAP50-95 (box): {metrics.get('box_map50_95', 0.0):.4f}"
                    )
                    self.val_box_map50_95_label.setVisible(True)
            elif task == "pose":
                self.val_map50_label.setText(f"mAP50 (pose): {metrics.get('map50', 0.0):.4f}")
                self.val_map50_95_label.setText(
                    f"mAP50-95 (pose): {metrics.get('map50_95', 0.0):.4f}"
                )
                self.val_map50_label.setVisible(True)
                self.val_map50_95_label.setVisible(True)
            elif task == "classify":
                self.val_top1_label.setText(f"Top-1 Acc: {metrics.get('top1', 0.0):.4f}")
                self.val_top5_label.setText(f"Top-5 Acc: {metrics.get('top5', 0.0):.4f}")
                self.val_top1_label.setVisible(True)
                self.val_top5_label.setVisible(True)
            else:
                # 其他任务（如 obb）使用 box 指标
                self.val_map50_label.setText(f"mAP50: {metrics.get('map50', 0.0):.4f}")
                self.val_map50_95_label.setText(f"mAP50-95: {metrics.get('map50_95', 0.0):.4f}")
                self.val_map50_label.setVisible(True)
                self.val_map50_95_label.setVisible(True)
            self.val_result_group.setVisible(True)
        else:
            QMessageBox.warning(self, "警告", "模型验证失败，请检查数据集配置")

    def _on_validate_error(self, msg: str) -> None:
        self.validate_btn.setEnabled(True)
        self.validate_btn.setText("验证模型")
        self._set_model_state(self.STATE_IDLE)
        QMessageBox.warning(self, "警告", f"模型验证出错:\n{msg}")

    def _on_export_clicked(self) -> None:
        if self.predictor.model is None:
            QMessageBox.warning(self, "警告", "请先加载模型")
            return
        if self._check_model_busy():
            return
        task = self.predictor.get_model_info().get("task", "")
        dlg = ExportDialog(task=task, parent=self)
        dlg.export_requested.connect(self._on_dialog_export)
        self._export_dialog = dlg
        dlg.exec()

    def _on_dialog_export(self, fmt: str, kwargs: dict) -> None:
        output_dir = ""
        if self._project_config is not None:
            output_dir = str(Path(self._project_config.project_path) / "models")
        if not output_dir:
            output_dir = QFileDialog.getExistingDirectory(self, "选择导出目录")
        if not output_dir:
            return
        self._set_model_state(self.STATE_EXPORTING)
        self._export_worker = _ExportWorker(self.predictor, fmt, output_dir, **kwargs)
        self._export_worker.done_signal.connect(self._on_export_done)
        self._export_worker.error_signal.connect(self._on_export_error)
        self._export_worker.stop_status_signal.connect(self._on_stop_status)
        self._export_worker.start()
        self._export_worker.finished.connect(self._export_worker.deleteLater)
        self._export_worker.finished.connect(lambda: setattr(self, "_export_worker", None))

    def _on_export_done(self, exported_path: str, success: bool, error_msg: str) -> None:
        self._set_model_state(self.STATE_IDLE)
        dlg = getattr(self, "_export_dialog", None)
        if dlg is not None:
            dlg.accept()
        if exported_path:
            task = self.predictor.get_model_info().get("task", "")
            if success:
                reply = QMessageBox.question(
                    self,
                    "导出成功",
                    f"模型已导出至:\n{exported_path}\n\n是否加载导出模型进行测试？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.Yes,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self.model_path_edit.setText(exported_path)
                    success_load = self.predictor.load_model(exported_path, task=task)
                    if success_load:
                        self._clear_batch()
                        info = self.predictor.get_model_info()
                        model_task = info.get("task", "unknown")
                        names = info.get("class_names", [])
                        format_name = self._exported_format_name(exported_path)
                        msg = f"模型加载成功\n格式: {format_name}\n任务类型: {model_task}\n类别数: {len(names)}"
                        if names:
                            msg += f"\n类别: {', '.join(names[:10])}"
                            if len(names) > 10:
                                msg += "..."
                        self.model_loaded.emit(self.predictor.session)
                        QMessageBox.information(self, "成功", msg)
                    else:
                        self._show_model_load_error()
            else:
                # Export succeeded but verification failed
                reply = QMessageBox.question(
                    self,
                    "导出成功但验证失败",
                    f"模型已导出至:\n{exported_path}\n\n验证失败: {error_msg}\n\n"
                    f"导出的模型文件可能无法正常推理，是否仍要加载测试？",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self.model_path_edit.setText(exported_path)
                    success_load = self.predictor.load_model(exported_path, task=task)
                    if success_load:
                        self._clear_batch()
                        info = self.predictor.get_model_info()
                        model_task = info.get("task", "unknown")
                        names = info.get("class_names", [])
                        format_name = self._exported_format_name(exported_path)
                        msg = f"模型加载成功\n格式: {format_name}\n任务类型: {model_task}\n类别数: {len(names)}"
                        if names:
                            msg += f"\n类别: {', '.join(names[:10])}"
                            if len(names) > 10:
                                msg += "..."
                        self.model_loaded.emit(self.predictor.session)
                        QMessageBox.information(self, "成功", msg)
                    else:
                        self._show_model_load_error()
        else:
            QMessageBox.critical(self, "错误", "模型导出失败")

    def _on_export_error(self, msg: str) -> None:
        self._set_model_state(self.STATE_IDLE)
        dlg = getattr(self, "_export_dialog", None)
        if dlg is not None:
            dlg._confirm_btn.setEnabled(True)
            dlg._confirm_btn.setText("确认导出")
        QMessageBox.critical(self, "错误", f"模型导出出错:\n{msg}")

    @staticmethod
    def _exported_format_name(path: str) -> str:
        return {
            ".onnx": "ONNX",
            ".engine": "TensorRT",
            ".torchscript": "TorchScript",
            ".xml": "OpenVINO",
        }.get(Path(path).suffix.lower(), Path(path).suffix.lstrip(".").upper())

    def _display_np_image(self, image_np: np.ndarray) -> None:
        if image_np.ndim == 2:
            image_format = QImage.Format.Format_Grayscale8
        else:
            if image_np.shape[2] == 4:
                image_np = cv2.cvtColor(image_np, cv2.COLOR_BGRA2BGR)
            image_format = QImage.Format.Format_BGR888
        image_np = np.ascontiguousarray(image_np)
        height, width = image_np.shape[:2]
        image = QImage(image_np.data, width, height, image_np.strides[0], image_format)
        scaled = image.scaled(
            self.result_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.result_label.setPixmap(QPixmap.fromImage(scaled))
