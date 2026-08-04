"""Compatibility entry point for the inference page."""
from yolo26_app.ui.inference_page import widget as _widget
import sys

sys.modules[__name__] = _widget
