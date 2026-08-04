"""Compatibility entry point for the application shell."""
from yolo26_app.ui.shell import window as _window
import sys

sys.modules[__name__] = _window
