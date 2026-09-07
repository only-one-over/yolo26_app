"""Resolve and securely download pretrained YOLO weights used for training."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from PyQt6.QtCore import QThread, pyqtSignal

from yolo26_app.core.bundled_models import resolve_model_path
from yolo26_app.core.model_registry import MODEL_FAMILY_TASK_MODEL_MAP
from yolo26_app.core.paths import SYSTEM_MODEL_SUBDIRS


MAX_MODEL_DOWNLOAD_BYTES = 1_100_000_000
OFFICIAL_SOURCE_KEY = "official"
HUGGINGFACE_SOURCE_KEY = "huggingface"


@dataclass(frozen=True)
class ModelDownloadSource:
    key: str
    label: str
    url: str


@dataclass(frozen=True)
class PretrainedModelDownload:
    filename: str
    sha256: str
    sources: tuple[ModelDownloadSource, ...]


# SHA-256 values published with the official Ultralytics assets v8.4.0 release.
PRETRAINED_MODEL_SHA256 = {
    "yolo26n.pt": "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef",
    "yolo26n-seg.pt": "361fbfabab285c3237700b6bb91d7ecfa602cd945fffda8dbe1242829b71e73f",
    "yolo26n-cls.pt": "0dd6f8dbc448870ac98a3cbb7156f923f7ce21fed3755d4019169ffffd279e81",
    "yolo26n-pose.pt": "eb3bb8268828aeaf515cec23a4bfafd793944a86fe9af94ba7823609c14522a9",
    "yolo26s.pt": "646f8bc3fe0a656803d95c294f7852321748cb29d13466a1af8862e2db384a1b",
    "yolo26s-seg.pt": "3da1d83e31caec96f9300eb4064f4f62882c133c7c264d63dfe61a7c197837a4",
    "yolo26s-cls.pt": "816790029d5df3fef358f03c8144b96339d8824ee25577aeda8be0963e5c5f09",
    "yolo26s-pose.pt": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646",
    "yolo26m.pt": "401cea9ab23ad19246ff7744859816bc599f350e93c9dd30367b6f0a0745d0b7",
    "yolo26m-seg.pt": "16b636f04e8fb6a325b3370f22dc5e5535ff473e384f4d041fd28d788f6ee9f5",
    "yolo26m-cls.pt": "9f6546f33a70d910e2cd6dcca5265c4617b5670b19a1f287c39e99258bade01a",
    "yolo26m-pose.pt": "2fbf16367022256a226035695c5c389384c6706e8bb8ab8fcd0e7976f05443c4",
    "yolo26l.pt": "9fe3c544f2b19bebad7ea41e76d7ad3d88b7c2f10d11d24430c5311f6b32db26",
    "yolo26l-seg.pt": "636024306410afa1732692322fba57d22ea2b1c2f07613fcee131a93d7dd380c",
    "yolo26l-cls.pt": "7a3aebb7de6f5d79f0153da627a5f68bd3d7df30e648c0fdb7f9217986ee129e",
    "yolo26l-pose.pt": "ad33da8a29ea5772318c4c980844e47b56792d2b63815ad4e8e09c078c7d1abf",
    "yolo26x.pt": "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92",
    "yolo26x-seg.pt": "92b3de0065766a17180d6219858717dc9d03cdce8a3ca9576c97fd75aabb64f3",
    "yolo26x-cls.pt": "ee88a0c71e9596cdfdbb71892725929cb4489b874d24fb581d20bffe79724386",
    "yolo26x-pose.pt": "08ed9e01d22a6f248b04f2f9992016aca9a32250b9ab57057d886a09d026700d",
    "yolov8n.pt": "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36",
    "yolov8n-seg.pt": "a7cd8f929e1903d78a12a48efecab430209f18dc46cb96c3599a5980c63c423c",
    "yolov8n-cls.pt": "11fa19f2aea79bc960d680a13f82f22105982b325eb9e17a4a5e1a9f8245980a",
    "yolov8n-pose.pt": "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212",
    "yolov8s.pt": "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a",
    "yolov8s-seg.pt": "0bac0770b55e5eb5b76a61bc535673288dcec36c2bc0cd25ee0d584c632f3413",
    "yolov8s-cls.pt": "8079e739ded3ce0837ceaade760d6d17d496f38aaa4ed73c3da5b91ee5a9ca3c",
    "yolov8s-pose.pt": "234314cd8baf62616791aceb9ea6ad5c19f26cf6c0d8f3a1bfce1e23b186cfb3",
    "yolov8m.pt": "5d4a90cdc7a21786cc59cd19778e9eafff836df9e2da32524737c7ee6efe4fe5",
    "yolov8m-seg.pt": "51fa7e5ef385efa6d5b1d8e31b73399be6ed5d7ca71bda4bd4b2794bb445c4f4",
    "yolov8m-cls.pt": "864010e833b46be542ed849b2eb0fdacf51e4679dc677c18dcc4505244d08ec1",
    "yolov8m-pose.pt": "dbe539ea268db2534390942cfdf206e521f376f19e5415967a57f6a2ddfa3c90",
    "yolov8l.pt": "64c9115303f6a25575f82200d1b22ec409fa6bd7d08d0313884fc20d919478cd",
    "yolov8l-seg.pt": "ca3ec94c445aeaf79c2b57982fb451060f18a7561e2c20b4d26bb9dc1fcabf93",
    "yolov8l-cls.pt": "d8c5632820bd627110f8dee97fe42edbc30f0f8c097d42bd41a3a83dda20bd84",
    "yolov8l-pose.pt": "4be6ab6c6eca601cb1b7356751cd93af42990abde92cab02c79652159f1dcf42",
    "yolov8x.pt": "3df4ada6b4dad6d657868f2fdf7faecfb34dcfccf3a25c4b82079064718524c8",
    "yolov8x-seg.pt": "c333d6a7aff884ec821050eacdab29871f3edd10d996cf48746a02f8e01f1b5d",
    "yolov8x-cls.pt": "78eee110c8dddafcd5b0b7742eba9a351f117a2f67944c86019bd53138f00954",
    "yolov8x-pose.pt": "7a9bf952c2fc1c07d4a1da00dbb4cfab5ed71f89cbe8824d51a8f7a61cee5825",
}


def pretrained_model_filename(family: str, task: str, size: str) -> str:
    family_map = MODEL_FAMILY_TASK_MODEL_MAP.get(family)
    if family_map is None or task not in family_map or size not in "nsmlx":
        raise ValueError(f"不支持的预训练模型组合: {family}/{task}/{size}")
    return family_map[task].format(size=size)


def pretrained_model_path(filename: str) -> Path:
    return resolve_model_path(SYSTEM_MODEL_SUBDIRS["yolo"], filename)


def model_download(filename: str) -> PretrainedModelDownload:
    digest = PRETRAINED_MODEL_SHA256.get(filename)
    if digest is None:
        raise ValueError(f"没有模型 {filename} 的官方完整性校验信息")
    sources = [
        ModelDownloadSource(
            OFFICIAL_SOURCE_KEY,
            "官方直连（GitHub Release）",
            f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{filename}",
        )
    ]
    # Ultralytics' official YOLO26 repository contains all task/size variants.
    if filename.startswith("yolo26"):
        sources.append(
            ModelDownloadSource(
                HUGGINGFACE_SOURCE_KEY,
                "官方备用（Hugging Face）",
                f"https://huggingface.co/Ultralytics/YOLO26/resolve/main/{filename}",
            )
        )
    return PretrainedModelDownload(filename, digest, tuple(sources))


def _trusted_download_url(url: str, *, initial: bool) -> bool:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if initial:
        return host in {"github.com", "huggingface.co"}
    return host in {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
        "huggingface.co",
    } or host.endswith(".hf.co") or host.endswith(".xethub.hf.co")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ModelDownloadWorker(QThread):
    progress = pyqtSignal(int)
    completed = pyqtSignal(str)
    cancelled = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(
        self,
        source: ModelDownloadSource,
        destination: Path,
        expected_sha256: str,
        parent=None,
        max_bytes: int = MAX_MODEL_DOWNLOAD_BYTES,
        timeout_seconds: float = 30.0,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._destination = Path(destination)
        self._expected_sha256 = expected_sha256.lower()
        self._max_bytes = max_bytes
        self._timeout_seconds = timeout_seconds
        self._stop_flag = False

    def stop(self) -> None:
        self._stop_flag = True

    def run(self) -> None:
        temporary = self._destination.with_name(f".{self._destination.name}.download.tmp")
        try:
            import urllib.request

            registered = model_download(self._destination.name)
            registered_urls = {source.url for source in registered.sources}
            if self._source.url not in registered_urls:
                raise ValueError("模型下载地址不在内置可信注册表中")
            if self._expected_sha256 != registered.sha256:
                raise ValueError("模型 SHA-256 与内置可信注册表不一致")
            if not _trusted_download_url(self._source.url, initial=True):
                raise ValueError("仅允许从已登记的 Ultralytics 官方 HTTPS 地址下载模型")
            if len(self._expected_sha256) != 64:
                raise ValueError("缺少有效的模型 SHA-256 校验值")
            if self._destination.exists():
                if _sha256_file(self._destination) == self._expected_sha256:
                    self.completed.emit(str(self._destination))
                    return
                raise FileExistsError("目标模型已存在但未通过完整性校验，未覆盖现有文件")

            self._destination.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(
                self._source.url,
                headers={"User-Agent": "YOLO26-App/1.0"},
            )
            hasher = hashlib.sha256()
            downloaded = 0
            with urllib.request.urlopen(request, timeout=self._timeout_seconds) as response:
                if not _trusted_download_url(response.geturl(), initial=False):
                    raise ValueError("模型下载被重定向到未受信任的地址")
                try:
                    total_size = int(response.headers.get("Content-Length", "0"))
                except (TypeError, ValueError):
                    total_size = 0
                if total_size > self._max_bytes:
                    raise ValueError("模型文件超过允许的最大大小")

                with temporary.open("wb") as output:
                    while True:
                        if self._stop_flag:
                            raise InterruptedError
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        downloaded += len(chunk)
                        if downloaded > self._max_bytes:
                            raise ValueError("模型文件超过允许的最大大小")
                        output.write(chunk)
                        hasher.update(chunk)
                        if total_size > 0:
                            self.progress.emit(min(int(downloaded / total_size * 100), 99))

            if hasher.hexdigest() != self._expected_sha256:
                raise ValueError("模型完整性校验失败，下载文件可能损坏或被替换")
            if self._stop_flag:
                raise InterruptedError
            if self._destination.exists():
                if _sha256_file(self._destination) == self._expected_sha256:
                    self.completed.emit(str(self._destination))
                    return
                raise FileExistsError("目标模型已由其他任务创建但未通过校验，未覆盖现有文件")
            os.replace(temporary, self._destination)
            self.progress.emit(100)
            self.completed.emit(str(self._destination))
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:
            self.error.emit(str(exc))
        finally:
            temporary.unlink(missing_ok=True)
