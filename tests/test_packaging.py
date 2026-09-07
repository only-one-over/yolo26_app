from importlib.resources import files
from pathlib import Path


def test_package_resources_are_available() -> None:
    package_root = files("yolo26_app")

    assert package_root.joinpath("core/config_template.yaml").is_file()
    assert package_root.joinpath("ui/icons/nav-annotate.svg").is_file()


def test_gui_entry_point_is_importable() -> None:
    from yolo26_app.app import main

    assert callable(main)


def test_windows_entrypoint_enables_multiprocessing_freeze_support() -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "main.py"
    source = entrypoint.read_text(encoding="utf-8")

    assert "import multiprocessing" in source
    assert "multiprocessing.freeze_support()" in source
