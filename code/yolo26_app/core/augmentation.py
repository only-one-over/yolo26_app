"""UI-independent training augmentation helpers.

Extracted from the Qt ``YOLOTrainer`` so the web worker can build the exact same
Ultralytics augmentation kwargs without importing PyQt. The desktop trainer
delegates here, keeping both code paths identical.
"""
from __future__ import annotations

from yolo26_app.core.config import TrainConfig

# Keys forwarded to Ultralytics when augmentation is enabled.
_AUG_KEYS = (
    "hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear",
    "perspective", "flipud", "fliplr", "mosaic", "mixup", "cutmix",
    "copy_paste", "erasing",
)


def build_augmentation_kwargs(config: TrainConfig) -> dict:
    """Return Ultralytics augmentation kwargs for a TrainConfig.

    When augmentation is disabled every parameter is explicitly zeroed so
    Ultralytics defaults cannot leak in (matches desktop behaviour).
    """
    if config.augmentation_enabled:
        kwargs = {key: getattr(config, key) for key in _AUG_KEYS}
        kwargs["auto_augment"] = config.auto_augment if config.auto_augment else None
        return kwargs
    kwargs = {key: 0.0 for key in _AUG_KEYS}
    kwargs["auto_augment"] = None
    return kwargs