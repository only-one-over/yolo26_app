from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import yaml

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from yolo26_app.core.predictor import YOLOPredictor


class _PoseMetric:
    map50 = 0.75
    map = 0.5


class _PoseModel:
    task = "pose"
    kpt_shape = [3, 3]

    def __init__(self) -> None:
        self.validation_yaml = ""

    def val(self, data: str, verbose: bool = False):
        self.validation_yaml = data
        loaded = yaml.safe_load(Path(data).read_text(encoding="utf-8"))
        assert loaded["kpt_shape"] == [3, 3]
        assert Path(loaded["path"]).is_absolute()
        return SimpleNamespace(pose=_PoseMetric())


def test_pose_validation_temporarily_supplies_missing_kpt_shape(tmp_path: Path):
    label_dir = tmp_path / "labels" / "val"
    label_dir.mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir(parents=True)
    (label_dir / "sample.txt").write_text(
        "0 0.5 0.5 0.5 0.5 0.1 0.1 2 0.2 0.2 2 0.3 0.3 2\n",
        encoding="utf-8",
    )
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": ".",
                "train": "images/train",
                "val": "images/val",
                "names": {0: "object"},
            }
        ),
        encoding="utf-8",
    )
    predictor = YOLOPredictor()
    model = _PoseModel()
    predictor.model = model
    predictor.model_path = "pose.pt"
    predictor._model_task = "pose"

    result = predictor.validate_model(str(data_yaml))

    assert result == {"task": "pose", "map50": 0.75, "map50_95": 0.5}
    assert model.validation_yaml != str(data_yaml.resolve())
    assert not Path(model.validation_yaml).exists()
    original = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    assert "kpt_shape" not in original


def test_pose_validation_keeps_valid_dataset_yaml(tmp_path: Path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "object"},
                "kpt_shape": [3, 3],
            }
        ),
        encoding="utf-8",
    )
    predictor = YOLOPredictor()
    model = _PoseModel()
    predictor.model = model
    predictor.model_path = "pose.pt"
    predictor._model_task = "pose"

    predictor.validate_model(str(data_yaml))

    assert model.validation_yaml == str(data_yaml.resolve())


def test_loaded_checkpoint_exposes_existing_training_dataset(tmp_path: Path):
    data_yaml = tmp_path / "pose-data.yaml"
    data_yaml.write_text("kpt_shape: [3, 3]\n", encoding="utf-8")
    predictor = YOLOPredictor()
    predictor.model = SimpleNamespace(overrides={"data": str(data_yaml)})

    assert predictor.get_training_data_path() == str(data_yaml.resolve())


def test_loaded_checkpoint_ignores_missing_training_dataset(tmp_path: Path):
    predictor = YOLOPredictor()
    predictor.model = SimpleNamespace(overrides={"data": str(tmp_path / "missing.yaml")})

    assert predictor.get_training_data_path() == ""


def test_pose_validation_rejects_detection_labels_when_kpt_shape_is_missing(tmp_path: Path):
    label_dir = tmp_path / "labels" / "val"
    label_dir.mkdir(parents=True)
    (tmp_path / "images" / "val").mkdir(parents=True)
    (label_dir / "sample.txt").write_text("0 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": str(tmp_path),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "object"},
            }
        ),
        encoding="utf-8",
    )
    predictor = YOLOPredictor()
    predictor.model = _PoseModel()
    predictor.model_path = "pose.pt"
    predictor._model_task = "pose"

    try:
        predictor.validate_model(str(data_yaml))
    except RuntimeError as exc:
        assert "选择了检测数据集" in str(exc)
    else:
        raise AssertionError("Detection labels must not be validated as pose labels")


def test_draw_results_falls_back_to_pose_keypoints_when_native_plot_fails():
    predictor = YOLOPredictor()

    class _KeypointData:
        def cpu(self):
            return self

        def numpy(self):
            return np.array([[[5, 5, 0.9], [15, 15, 0.8]]], dtype=np.float32)

    result = SimpleNamespace(
        plot=lambda: (_ for _ in ()).throw(RuntimeError("plot failed")),
        boxes=None,
        masks=None,
        keypoints=SimpleNamespace(data=_KeypointData()),
    )
    image = np.zeros((24, 24, 3), dtype=np.uint8)

    annotated = predictor._draw_results(image, result)

    assert np.count_nonzero(annotated) > 0
