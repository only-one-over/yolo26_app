from importlib.resources import files
from pathlib import Path

import yaml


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


def test_pypi_workflow_skips_versions_that_already_exist() -> None:
    workflow_path = (
        Path(__file__).resolve().parents[1]
        / ".github"
        / "workflows"
        / "publish-pypi.yml"
    )
    workflow = yaml.safe_load(workflow_path.read_text(encoding="utf-8"))

    build_job = workflow["jobs"]["build"]
    check_job = workflow["jobs"]["check_pypi"]
    publish_job = workflow["jobs"]["publish"]

    assert build_job["outputs"]["version"] == "${{ steps.package.outputs.version }}"
    assert check_job["needs"] == "build"
    assert check_job["outputs"]["exists"] == (
        "${{ steps.pypi_version.outputs.exists }}"
    )
    assert publish_job["needs"] == ["build", "check_pypi"]
    assert publish_job["if"] == "needs.check_pypi.outputs.exists == 'false'"

    check_script = check_job["steps"][0]["run"]
    assert "https://pypi.org/pypi/yolo26-app/${VERSION}/json" in check_script
    assert '"%{http_code}" --retry 3' in check_script
    assert "already exists on PyPI; upload skipped" in check_script
    assert 'echo "exists=true"' in check_script
    assert 'echo "exists=false"' in check_script
