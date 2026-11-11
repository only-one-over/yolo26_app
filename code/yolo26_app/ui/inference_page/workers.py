import json
import shutil
from collections import OrderedDict
from typing import Optional

import cv2
import numpy as np
from PyQt6.QtCore import QMutex, QObject, QThread, QWaitCondition, pyqtSignal

from yolo26_app.core.logger import get_logger
from yolo26_app.core.predictor import YOLOPredictor
from yolo26_app.ui.inference_page.cache import create_batch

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


class _BatchPredictWorker(QThread):
    progress_signal = pyqtSignal(int)
    done_signal = pyqtSignal(object)
    error_signal = pyqtSignal(str)
    stop_status_signal = pyqtSignal(str)

    def __init__(self, predictor, paths, conf, iou, cache_root, **kwargs):
        super().__init__()
        self.predictor, self.paths = predictor, paths
        self.conf, self.iou, self.kwargs = conf, iou, kwargs
        self.cache_root = cache_root
        self._stop_flag = False

    def request_stop(self):
        self._stop_flag = True
        self.stop_status_signal.emit("已请求停止，正在等待当前图片处理完成。")

    def run(self):
        batch = None
        completed = False
        try:
            batch = create_batch(self.cache_root)
            items = []
            for index, path in enumerate(self.paths, 1):
                if self._stop_flag:
                    return
                annotated, results = self.predictor.predict_image(
                    path, conf=self.conf, iou=self.iou, **self.kwargs
                )
                if annotated is None or not annotated.size:
                    raise ValueError(f"图片读取或推理失败: {path}")
                ok, encoded = cv2.imencode('.png', annotated)
                if not ok:
                    raise ValueError(f"无法缓存图片: {path}")
                try:
                    count = len(results.boxes) if results is not None else 0
                except (TypeError, AttributeError):
                    count = 0
                filename = f"{index:06d}.png"
                (batch / filename).write_bytes(encoded.tobytes())
                items.append({"source": path, "file": filename, "count": count})
                self.progress_signal.emit(index)
            if self._stop_flag:
                return
            manifest = {"created_at": batch.name, "model": str(getattr(self.predictor, "model_path", "")),
                        "parameters": {"conf": self.conf, "iou": self.iou, **self.kwargs}, "images": items}
            with (batch / "manifest.json").open("w", encoding="utf-8") as stream:
                json.dump(manifest, stream, ensure_ascii=False)
            if not self._stop_flag:
                completed = True
                self.done_signal.emit((batch, manifest))
        except Exception as exc:
            if not self._stop_flag:
                self.error_signal.emit(str(exc))
        finally:
            if batch is not None and not completed:
                try:
                    shutil.rmtree(batch)
                except OSError as exc:
                    self.error_signal.emit(f"清理未完成缓存失败: {batch}: {exc}")


class _BatchReadWorker(QThread):
    result_signal = pyqtSignal(int, object, str)

    def __init__(self, batch, items):
        super().__init__()
        self.batch, self.items = batch, items
        self._mutex = QMutex()
        self._condition = QWaitCondition()
        self._requested = None
        self._stopped = False

    def request(self, index):
        self._mutex.lock()
        self._requested = index
        self._condition.wakeOne()
        self._mutex.unlock()

    def stop(self):
        self._mutex.lock()
        self._stopped = True
        self._condition.wakeOne()
        self._mutex.unlock()

    def run(self):
        cache = OrderedDict()
        while True:
            self._mutex.lock()
            while self._requested is None and not self._stopped:
                self._condition.wait(self._mutex)
            if self._stopped:
                self._mutex.unlock()
                return
            index, self._requested = self._requested, None
            self._mutex.unlock()
            for current in (index, index - 1, index + 1):
                if not 0 <= current < len(self.items):
                    continue
                try:
                    if current not in cache:
                        path = self.batch / self.items[current]["file"]
                        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
                        if image is None:
                            raise ValueError("图片损坏或无法解码")
                        cache[current] = image
                        while len(cache) > 3:
                            cache.popitem(last=False)
                    else:
                        cache.move_to_end(current)
                    if current == index:
                        self.result_signal.emit(index, cache[current], "")
                except Exception as exc:
                    if current == index:
                        self.result_signal.emit(index, None, f"{self.items[current]['file']}: {exc}")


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
