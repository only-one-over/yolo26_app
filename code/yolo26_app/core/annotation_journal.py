"""Durable incremental records for an annotations.json snapshot."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


class JournalError(RuntimeError):
    """The annotation journal cannot be safely read or written."""


def replay_journal(snapshot: dict[str, Any], path: Path) -> tuple[dict[str, Any], int]:
    """Replay complete records newer than the snapshot and reject damaged records."""
    result = dict(snapshot)
    result["annotations"] = dict(snapshot.get("annotations", {}))
    result["image_list"] = list(snapshot.get("image_list", []))
    last_seq = int(snapshot.get("journal_seq", 0))
    if not path.exists():
        return result, last_seq
    with path.open("rb") as stream:
        for raw in stream:
            if not raw.endswith(b"\n"):
                raise JournalError("标注日志末尾不完整，需恢复后才能继续保存")
            try:
                record = json.loads(raw)
                seq = record["seq"]
                if not isinstance(seq, int) or seq < 1:
                    raise ValueError("invalid sequence")
                if seq <= int(snapshot.get("journal_seq", 0)):
                    continue
                if seq != last_seq + 1:
                    raise ValueError("non-contiguous sequence")
                changes = record["annotations"]
                if not isinstance(changes, dict):
                    raise ValueError("invalid annotations")
                result["annotations"].update(changes)
                if "image_list" in record:
                    result["image_list"] = record["image_list"]
                    allowed = set(record["image_list"])
                    result["annotations"] = {
                        name: value for name, value in result["annotations"].items()
                        if name in allowed
                    }
                if "current_image_path" in record:
                    result["current_image_path"] = record["current_image_path"]
                last_seq = seq
            except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                raise JournalError("标注日志损坏，未覆盖原始数据") from exc
    return result, last_seq


def append_record(path: Path, record: dict[str, Any]) -> None:
    """Append and sync one complete record before reporting success."""
    payload = (json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def recover_partial_tail(path: Path) -> bool:
    """Preserve a damaged journal before removing an incomplete trailing record."""
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as stream:
        stream.seek(-1, os.SEEK_END)
        if stream.read(1) == b"\n":
            return False
        stream.seek(0)
        complete_end = 0
        while line := stream.readline():
            if line.endswith(b"\n"):
                complete_end = stream.tell()
            else:
                break
    backup_fd, backup_name = tempfile.mkstemp(
        prefix=path.name + ".damaged.", dir=str(path.parent)
    )
    with os.fdopen(backup_fd, "wb") as backup, path.open("rb") as source:
        shutil.copyfileobj(source, backup)
        backup.flush()
        os.fsync(backup.fileno())
    with path.open("r+b") as stream:
        stream.truncate(complete_end)
        stream.flush()
        os.fsync(stream.fileno())
    return bool(backup_name)


def clear_journal(path: Path) -> None:
    """Atomically replace a merged journal with an empty file."""
    if not path.exists():
        return
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".new.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
