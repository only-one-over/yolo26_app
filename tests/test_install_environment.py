"""Checks for the dependency profiles and installation bootstrap policy."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "tools" / "install_environment.py"


def _load_install_module():
    spec = importlib.util.spec_from_file_location("install_environment", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_install_bootstrap_supports_only_tested_python_range() -> None:
    module = _load_install_module()

    assert module.MIN_PYTHON == (3, 11)
    assert module.MAX_PYTHON_EXCLUSIVE == (3, 13)

    for version in ((3, 11), (3, 12)):
        with patch.object(module.sys, "version_info", version):
            module.check_system_python()
    for version in ((3, 10), (3, 13)):
        with patch.object(module.sys, "version_info", version), pytest.raises(RuntimeError):
            module.check_system_python()


def test_cpu_and_cuda_profiles_use_distinct_runtime_builds() -> None:
    cpu = (PROJECT_ROOT / "requirements-lock-cpu.txt").read_text(encoding="utf-8")
    cuda = (PROJECT_ROOT / "requirements-lock-cuda-cu121.txt").read_text(encoding="utf-8")

    assert "torch==2.3.1+cpu" in cpu
    assert "torchvision==0.18.1+cpu" in cpu
    assert "torch==2.3.1+cu121" in cuda
    assert "torchvision==0.18.1+cu121" in cuda
    assert "onnxruntime==1.18.1" in cpu
    assert "onnxruntime-gpu==1.18.1" in cuda
    assert "cu124" not in cpu + cuda


def test_compatibility_lock_defaults_to_cpu_profile() -> None:
    lock = (PROJECT_ROOT / "requirements-lock.txt").read_text(encoding="utf-8")

    assert "-r requirements-lock-cpu.txt" in lock
    assert "onnxruntime-gpu" not in lock
