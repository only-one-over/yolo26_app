"""Select an FP16 inference option supported by the installed Ultralytics."""

import os
from functools import lru_cache


@lru_cache(maxsize=1)
def _precision_argument() -> str:
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT
        if "quantize" in DEFAULT_CFG_DICT:
            return "quantize"
        if "half" in DEFAULT_CFG_DICT:
            return "half"
    except (ImportError, AttributeError):
        pass
    return ""


def fp16_inference_kwargs(model_path, device="") -> dict:
    if not isinstance(model_path, (str, os.PathLike)):
        return {}
    if not os.fspath(model_path).lower().endswith((".pt", ".torchscript")):
        return {}
    if str(device).strip().lower().startswith(("cpu", "mps", "npu", "xpu")):
        return {}
    try:
        import torch
        if not torch.cuda.is_available():
            return {}
    except ImportError:
        return {}
    argument = _precision_argument()
    if argument == "quantize":
        return {"quantize": 16}
    if argument == "half":
        return {"half": True}
    return {}
