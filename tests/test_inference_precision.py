from unittest.mock import patch

import cv2
import numpy as np
import pytest
import torch
import ultralytics.cfg

from yolo26_app.core.auto_annotator import YOLOPreAnnotator
from yolo26_app.core.inference_precision import _precision_argument, fp16_inference_kwargs
from yolo26_app.core.model_session import ModelSession
from yolo26_app.core.predictor import YOLOPredictor


@pytest.mark.parametrize("config,expected", [
    ({"quantize": None}, {"quantize": 16}),
    ({"half": False}, {"half": True}),
    ({}, {}),
])
def test_fp16_uses_supported_configuration(monkeypatch, config, expected):
    monkeypatch.setattr(ultralytics.cfg, "DEFAULT_CFG_DICT", config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    _precision_argument.cache_clear()
    try:
        assert fp16_inference_kwargs("weights.pt") == expected
        assert fp16_inference_kwargs("weights.pt", "cpu") == {}
        assert fp16_inference_kwargs("weights.onnx") == {}
        assert fp16_inference_kwargs("weights.engine") == {}
        assert fp16_inference_kwargs("") == {}
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert fp16_inference_kwargs("weights.pt") == {}
    finally:
        _precision_argument.cache_clear()


@pytest.mark.parametrize("option", [{"half": True}, {"quantize": 16}])
def test_image_frame_and_auto_annotation_use_compatible_args(tmp_path, option):
    class Model:
        ckpt_path = "weights.pt"

        def __init__(self):
            self.calls = []

        def predict(self, **kwargs):
            assert kwargs.get("half") == option.get("half")
            assert kwargs.get("quantize") == option.get("quantize")
            self.calls.append(kwargs)
            return []

    image = np.zeros((16, 16, 3), dtype=np.uint8)
    image_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(image_path), image)
    model = Model()
    predictor = YOLOPredictor()
    predictor.model = model
    predictor.model_path = model.ckpt_path
    predictor.session.set_model(model)
    annotator = YOLOPreAnnotator()
    annotator.set_model_session(predictor.session)
    with patch("yolo26_app.core.predictor.fp16_inference_kwargs", return_value=option), \
         patch("yolo26_app.core.auto_annotator.fp16_inference_kwargs", return_value=option):
        predictor.predict_image(str(image_path))
        predictor.predict_frame(image)
        annotator.predict_results(image)
    assert len(model.calls) == 3


def test_preannotator_supports_direct_model_and_respects_session_device(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = type("Model", (), {"ckpt_path": "weights.pt", "predict": lambda self, **kw: kw})()
    session = ModelSession()
    session.set_model(model)
    session.set_state("idle", device="cpu")
    annotator = YOLOPreAnnotator()
    annotator.set_model_session(session)
    assert "half" not in annotator.predict_results(np.zeros((2, 2, 3)))
    assert "quantize" not in annotator.predict_results(np.zeros((2, 2, 3)))
    annotator.set_model(model)
    with patch("yolo26_app.core.inference_precision._precision_argument", return_value="half"):
        assert annotator.predict_results(np.zeros((2, 2, 3)))["half"] is True


@pytest.mark.parametrize("model_path", ["weights.onnx", "weights.engine"])
def test_exported_runtime_does_not_receive_pytorch_precision(tmp_path, monkeypatch, model_path):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = type("Model", (), {"ckpt_path": model_path, "predict": lambda self, **kw: [kw]})()
    predictor = YOLOPredictor()
    predictor.model = model
    predictor.model_path = model_path
    predictor._is_onnx = model_path.endswith(".onnx")
    predictor._model_task = "detect"
    image = np.zeros((16, 16, 3), np.uint8)
    image_path = tmp_path / "sample.png"
    assert cv2.imwrite(str(image_path), image)
    with patch.object(predictor, "_draw_results", side_effect=lambda image, result: image):
        _, image_args = predictor.predict_image(str(image_path), device="0")
        _, frame_args = predictor.predict_frame(image, device="0")
    annotator = YOLOPreAnnotator()
    annotator.set_model(model)
    for args in (image_args, frame_args, annotator.predict_results(image)[0]):
        assert "half" not in args and "quantize" not in args


def test_prediction_errors_are_not_hidden():
    predictor = YOLOPredictor()
    predictor.model = type("Broken", (), {"predict": lambda self, **kw: (_ for _ in ()).throw(RuntimeError("broken model"))})()
    with pytest.raises(RuntimeError, match="broken model"):
        predictor.predict_frame(np.zeros((2, 2, 3), np.uint8))
