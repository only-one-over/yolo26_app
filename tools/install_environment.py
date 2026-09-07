"""Create a reproducible YOLO26 App environment from a source checkout.

The script deliberately uses only the Python standard library so it can run
before the project dependencies are installed.  The shell wrappers provide a
small, platform-specific entry point while this file owns the installation
policy.
"""
from __future__ import annotations

import argparse
import os
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Sequence


MIN_PYTHON = (3, 10)
MAX_PYTHON_EXCLUSIVE = (3, 13)
DEFAULT_VENV_DIR = "venv"
CUDA_PROFILE = "cuda"
CPU_PROFILE = "cpu"


def command_text(command: Sequence[str]) -> str:
    """Return a readable command for logs without invoking a shell."""
    if os.name == "nt":
        return subprocess.list2cmdline([str(item) for item in command])
    return shlex.join(str(item) for item in command)


def run(command: Sequence[str], repo_root: Path, dry_run: bool = False) -> None:
    """Print and execute one command in the repository root."""
    print(f"+ {command_text(command)}")
    if not dry_run:
        subprocess.run(list(command), cwd=repo_root, check=True)


def check_system_python() -> None:
    """Fail early when the interpreter is outside the tested range."""
    current = sys.version_info[:2]
    if not (MIN_PYTHON <= current < MAX_PYTHON_EXCLUSIVE):
        supported = f"{MIN_PYTHON[0]}.{MIN_PYTHON[1]}-{MAX_PYTHON_EXCLUSIVE[0]}.{MAX_PYTHON_EXCLUSIVE[1] - 1}"
        raise RuntimeError(
            f"需要 Python {supported}，当前为 {platform.python_version()}。"
        )


def venv_python(venv_dir: Path) -> Path:
    """Return the Python executable inside a virtual environment."""
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def nvidia_available() -> bool:
    """Detect a usable NVIDIA driver without parsing a CUDA version string."""
    executable = shutil.which("nvidia-smi")
    if executable is None:
        return False
    result = subprocess.run(
        [executable, "-L"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def resolve_profile(requested: str) -> str:
    """Resolve the automatic profile to CPU or the tested CUDA profile."""
    if requested != "auto":
        return requested
    profile = CUDA_PROFILE if nvidia_available() else CPU_PROFILE
    print(f"[检测] 自动选择安装配置: {profile.upper()}")
    return profile


def powershell_quote(value: str) -> str:
    """Quote a string literal for a PowerShell command."""
    return "'" + value.replace("'", "''") + "'"


def create_windows_shortcut(repo_root: Path, python_path: Path, dry_run: bool) -> None:
    """Create a desktop shortcut that survives launching from Explorer."""
    if os.name != "nt":
        return

    launcher = python_path.parent / "yolo26-app.exe"
    if launcher.exists() or dry_run:
        target = launcher
        arguments = ""
        icon = f"{launcher},0"
    else:
        pythonw = python_path.with_name("pythonw.exe")
        target = pythonw if pythonw.exists() else python_path
        arguments = str(repo_root / "main.py")
        icon = f"{target},0"

    script = "; ".join(
        [
            "$ErrorActionPreference = 'Stop'",
            "$shell = New-Object -ComObject WScript.Shell",
            "$desktop = $shell.SpecialFolders.Item('Desktop')",
            "$shortcut = $shell.CreateShortcut((Join-Path $desktop 'YOLO26 App.lnk'))",
            f"$shortcut.TargetPath = {powershell_quote(str(target))}",
            f"$shortcut.Arguments = {powershell_quote(arguments)}",
            f"$shortcut.WorkingDirectory = {powershell_quote(str(repo_root))}",
            f"$shortcut.IconLocation = {powershell_quote(icon)}",
            "$shortcut.Save()",
        ]
    )
    powershell = shutil.which("powershell.exe") or shutil.which("powershell")
    if powershell is None:
        raise RuntimeError("未找到 PowerShell，无法创建桌面快捷方式。可使用 --no-shortcut 跳过。")
    run([powershell, "-NoProfile", "-NonInteractive", "-Command", script], repo_root, dry_run)


def install_optional_packages(
    python_path: Path, repo_root: Path, options: argparse.Namespace, dry_run: bool
) -> None:
    """Install optional integrations explicitly selected by the user."""
    packages: list[str] = []
    if options.with_sam:
        packages.append("sam2")
    if options.with_dino:
        packages.append("groundingdino-pip")
    if options.with_realsense:
        packages.append("pyrealsense2>=2.50.0")
    if options.with_tensorrt:
        packages.append("tensorrt>=8.6,<11")

    for package in packages:
        run([str(python_path), "-m", "pip", "install", package], repo_root, dry_run)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Install YOLO26 App into an isolated, reproducible virtual environment."
    )
    parser.add_argument(
        "--profile",
        choices=("auto", CPU_PROFILE, CUDA_PROFILE),
        default="auto",
        help="Runtime profile. auto selects CUDA only when nvidia-smi is usable.",
    )
    parser.add_argument(
        "--venv",
        default=DEFAULT_VENV_DIR,
        help=f"Virtual environment directory (default: {DEFAULT_VENV_DIR}).",
    )
    parser.add_argument("--with-sam", action="store_true", help="Install SAM2 support.")
    parser.add_argument("--with-dino", action="store_true", help="Install Grounding DINO support.")
    parser.add_argument(
        "--with-realsense", action="store_true", help="Install Intel RealSense support."
    )
    parser.add_argument(
        "--with-tensorrt", action="store_true", help="Install the optional TensorRT package."
    )
    parser.add_argument(
        "--no-shortcut", action="store_true", help="Do not create a Windows desktop shortcut."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print installation commands without changing the environment."
    )
    return parser


def install(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[1]
    venv_dir = Path(args.venv)
    if not venv_dir.is_absolute():
        venv_dir = repo_root / venv_dir
    python_path = venv_python(venv_dir)
    profile = resolve_profile(args.profile)
    profile_file = repo_root / (
        "requirements-lock-cuda-cu121.txt"
        if profile == CUDA_PROFILE
        else "requirements-lock-cpu.txt"
    )

    if not profile_file.is_file():
        raise RuntimeError(f"缺少依赖锁定文件: {profile_file}")

    print(f"[配置] Python: {platform.python_version()}")
    print(f"[配置] 虚拟环境: {venv_dir}")
    print(f"[配置] 运行配置: {profile.upper()}")
    if profile == CUDA_PROFILE and not nvidia_available():
        print("[警告] 未检测到可用 NVIDIA 驱动，将仍按 CUDA 12.1 配置安装。")

    if not python_path.is_file():
        run([sys.executable, "-m", "venv", str(venv_dir)], repo_root, args.dry_run)
    run([str(python_path), "-m", "pip", "install", "--upgrade", "pip"], repo_root, args.dry_run)
    run(
        [str(python_path), "-m", "pip", "install", "-r", str(profile_file)],
        repo_root,
        args.dry_run,
    )
    run(
        [str(python_path), "-m", "pip", "install", "--no-deps", str(repo_root)],
        repo_root,
        args.dry_run,
    )
    install_optional_packages(python_path, repo_root, args, args.dry_run)
    run([str(python_path), "-m", "pip", "check"], repo_root, args.dry_run)
    if not args.no_shortcut:
        create_windows_shortcut(repo_root, python_path, args.dry_run)

    print("安装完成。启动命令：")
    launcher = python_path.parent / "yolo26-app.exe"
    if launcher.exists() or args.dry_run:
        print(f"  {launcher}")
    else:
        main_script = repo_root / "main.py"
        print(f"  {python_path} {main_script}")
    if os.name == "nt" and not args.no_shortcut:
        print("已尝试创建桌面快捷方式：YOLO26 App.lnk")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        check_system_python()
        return install(args)
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f"[错误] 安装失败: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
