import os
import time
from pathlib import Path
from typing import List, Optional, Union

import cv2
import numpy as np
from PyQt6.QtCore import QMutex, QObject, QThread, QWaitCondition, Qt, QTimer, pyqtSignal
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
    QScrollArea,
    QSizePolicy,
    QSpinBox,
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

logger = get_logger(__name__)


class _ValidateWorker(QThread):
    done_signal = pyqtSignal(dict)
    error_signal = pyqtSignal(str)
    stop_status_signal = pyqtSignal(str)

    def __init__(self, predictor: YOLOPredictor, data_path: str) -> None:
        super().__init__()
        self.predictor = predictor
        self.data_path = data_path
        self._stop_flag = False

    def request_stop(self) -> str:
        """Request cancellation and report whether the current operation can stop now."""
        self._stop_flag = True
        message = (
            "已请求停止；当前模型验证无法立即取消，将在本阶段完成后停止。"
            if self.isRunning()
            else "模型验证已取消。"
        )
        self.stop_status_signal.emit(message)
        return message

    @property
    def stop_requested(self) -> bool:
        return self._stop_flag

    def run(self) -> None:
        if self._stop_flag:
            self.error_signal.emit("任务已取消")
            return
        try:
            result = self.predictor.validate_model(self.data_path)
            if self._stop_flag:
                self.error_signal.emit("任务已取消")
            else:
                self.done_signal.emit(result)
        except Exception as e:
            if not self._stop_flag:
                self.error_signal.emit(str(e))


class _ExportWorker(QThread):
    done_signal = pyqtSignal(str, bool, str)  # path, success, error_msg
    stop_status_signal = pyqtSignal(str)
    error_signal = pyqtSignal(str)

    def __init__(self, predictor: YOLOPredictor, format: str, output_dir: str, **kwargs) -> None:
        super().__init__()
        self.predictor = predictor
        self.format = format
        self.output_dir = output_dir
        self.kwargs = kwargs
        self._stop_flag = False

    def request_stop(self) -> str:
        """Request cancellation and report whether the current operation can stop now."""
        self._stop_flag = True
        message = (
            "已请求停止；当前模型导出无法立即取消，将在本阶段完成后停止。"
            if self.isRunning()
            else "模型导出已取消。"
        )
        self.stop_status_signal.emit(message)
        return message

    @property
    def stop_requested(self) -> bool:
        return self._stop_flag

    def run(self) -> None:
        if self._stop_flag:
            self.error_signal.emit("任务已取消")
            return
        try:
            exported_path, success, error_msg = self.predictor.export_model(
                self.format, self.output_dir, **self.kwargs
            )
            if self._stop_flag:
                self.error_signal.emit("任务已取消")
            else:
                self.done_signal.emit(exported_path, success, error_msg)
        except Exception as e:
            if not self._stop_flag:
                self.error_signal.emit(str(e))


class _ImagePredictWorker(QThread):
    done_signal = pyqtSignal(np.ndarray, object)
    error_signal = pyqtSignal(str)
    stop_status_signal = pyqtSignal(str)

    def __init__(
        self,
        predictor,
        image_path: str,
        conf: float,
        iou: float,
        imgsz: int = 640,
        device: str = "",
        max_det: int = 300,
    ) -> None:
        super().__init__()
        self.predictor = predictor
        self.image_path = image_path
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.device = device
        self.max_det = max_det
        self._stop_flag = False

    def request_stop(self) -> str:
        """Request cancellation and report whether the current operation can stop now."""
        self._stop_flag = True
        message = (
            "已请求停止；当前图片推理无法立即取消，将在本阶段完成后停止。"
            if self.isRunning()
            else "图片推理已取消。"
        )
        self.stop_status_signal.emit(message)
        return message

    @property
    def stop_requested(self) -> bool:
        return self._stop_flag

    def run(self) -> None:
        if self._stop_flag:
            self.error_signal.emit("任务已取消")
            return
        try:
            annotated, results = self.predictor.predict_image(
                self.image_path,
                conf=self.conf,
                iou=self.iou,
                imgsz=self.imgsz,
                device=self.device,
                max_det=self.max_det,
            )
            if self._stop_flag:
                self.error_signal.emit("任务已取消")
            else:
                self.done_signal.emit(annotated, results)
        except Exception as e:
            if not self._stop_flag:
                self.error_signal.emit(str(e))


class _InferenceWorker(QThread):
    result_signal = pyqtSignal(np.ndarray, object)

    def __init__(self, predictor: YOLOPredictor, parent: Optional[QObject] = None) -> None:
        super().__init__(parent)
        self._predictor = predictor
        self._mutex = QMutex()
        self._cond = QWaitCondition()
        self._frame: Optional[np.ndarray] = None
        self._conf: float = 0.25
        self._iou: float = 0.7
        self._imgsz: int = 640
        self._device: str = ""
        self._max_det: int = 300
        self._busy: bool = False
        self._stop_flag: bool = False

    @property
    def is_busy(self) -> bool:
        return self._busy

    def submit(
        self,
        frame: np.ndarray,
        conf: float,
        iou: float,
        imgsz: int = 640,
        device: str = "",
        max_det: int = 300,
    ) -> None:
        self._mutex.lock()
        self._frame = frame.copy()
        self._conf = conf
        self._iou = iou
        self._imgsz = imgsz
        self._device = device
        self._max_det = max_det
        self._busy = True
        self._cond.wakeOne()
        self._mutex.unlock()

    def stop(self) -> None:
        """请求停止线程，不阻塞 UI 线程，不重置 _stop_flag。

        线程真正退出后由 finished 信号触发清理。
        若需同步等待（如 closeEvent），调用方应自行 wait()。
        """
        self._mutex.lock()
        self._stop_flag = True
        self._cond.wakeOne()
        self._mutex.unlock()

    def run(self) -> None:
        while True:
            self._mutex.lock()
            while self._frame is None and not self._stop_flag:
                self._cond.wait(self._mutex)
            if self._stop_flag:
                self._mutex.unlock()
                break
            frame = self._frame
            conf = self._conf
            iou = self._iou
            imgsz = self._imgsz
            device = self._device
            max_det = self._max_det
            self._frame = None
            self._mutex.unlock()

            try:
                annotated, results = self._predictor.predict_frame(
                    frame, conf=conf, iou=iou, imgsz=imgsz, device=device, max_det=max_det
                )
            except Exception:
                annotated = frame
                results = None
            self.result_signal.emit(annotated, results)

            self._mutex.lock()
            self._busy = False
            self._mutex.unlock()


class _ModelLoadWorker(QThread):
    """后台加载模型，避免 ONNX warmup / CUDA 初始化阻塞 UI。"""

    finished_signal = pyqtSignal(bool, str, dict, str)  # success, model_path, model_info, error

    def __init__(self, predictor: YOLOPredictor, model_path: str, task: str = "") -> None:
        super().__init__()
        self._predictor = predictor
        self._model_path = model_path
        self._task = task

    def run(self) -> None:
        try:
            success = self._predictor.load_model(self._model_path, task=self._task)
            info = self._predictor.get_model_info() if success else {}
            error = "" if success else self._predictor.get_last_load_error()
            self.finished_signal.emit(success, self._model_path, info, error)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            self.finished_signal.emit(False, self._model_path, {}, error)
