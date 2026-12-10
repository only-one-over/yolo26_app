import json
import re
import shutil
from datetime import datetime
from pathlib import Path

from yolo26_app.core.paths import DEFAULT_PROJECT_DIR

_BATCH_NAME = re.compile(r"\d+_\d{8}_\d{6}\Z")


def cache_root(config):
    return Path(config.project_path if config and config.project_path else DEFAULT_PROJECT_DIR) / "inference"


def create_batch(root):
    root.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name.split('_', 1)[0]) for p in root.iterdir() if _BATCH_NAME.fullmatch(p.name)]
    counter = root / ".sequence"
    try:
        previous = int(counter.read_text(encoding="utf-8"))
    except FileNotFoundError:
        previous = 0
    number = max([previous, *numbers]) + 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    while True:
        path = root / f"{number:03d}_{stamp}"
        try:
            path.mkdir()
            try:
                counter.write_text(str(number), encoding="utf-8")
            except OSError:
                path.rmdir()
                raise
            return path
        except FileExistsError:
            number += 1


def read_batch(path):
    if path.is_symlink() or not _BATCH_NAME.fullmatch(path.name):
        raise ValueError("无效的缓存目录")
    with (path / "manifest.json").open(encoding="utf-8") as stream:
        data = json.load(stream)
    items = data["images"]
    if not isinstance(items, list) or not items:
        raise ValueError("缓存清单没有图片")
    for index, item in enumerate(items, 1):
        if (item["file"] != f"{index:06d}.png" or not isinstance(item["count"], int)
                or not isinstance(item["source"], str)):
            raise ValueError("缓存清单格式错误")
    return data


def list_batches(root, *, summaries=False):
    if not root.is_dir():
        return []
    batches = []
    for path in root.iterdir():
        try:
            if path.is_symlink() or not _BATCH_NAME.fullmatch(path.name):
                continue
            if summaries and (path / "summary.json").is_file():
                if not (path / "manifest.json").is_file():
                    continue
                with (path / "summary.json").open(encoding="utf-8") as stream:
                    data = json.load(stream)
                if type(data["count"]) is not int or data["count"] < 1:
                    continue
            else:
                data = read_batch(path)
                if summaries:
                    data = {"count": len(data["images"])}
            batches.append((path, data))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return sorted(batches, key=lambda item: item[0].name.split("_", 1)[1], reverse=True)


def delete_batch(root, path):
    if path.parent != root or path.is_symlink() or not _BATCH_NAME.fullmatch(path.name):
        raise ValueError("无效的缓存目录")
    shutil.rmtree(path)
