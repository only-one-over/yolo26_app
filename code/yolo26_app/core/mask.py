"""Lossless storage for instance masks."""

import base64

import cv2
import numpy as np


def encode_mask(mask) -> str:
    data = np.asarray(mask)
    if data.ndim != 2 or not data.size or not np.any(data):
        raise ValueError("掩码为空或尺寸无效")
    ok, encoded = cv2.imencode(".png", (data != 0).astype(np.uint8) * 255)
    if not ok:
        raise ValueError("掩码编码失败")
    return base64.b64encode(encoded).decode("ascii")


def decode_mask(encoded: str) -> np.ndarray:
    try:
        raw = base64.b64decode(encoded, validate=True)
        image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception as exc:
        raise ValueError("掩码数据损坏") from exc
    if image is None or image.ndim != 2 or not image.size or not np.all((image == 0) | (image == 255)) or not np.any(image):
        raise ValueError("掩码数据损坏或为空")
    return image
