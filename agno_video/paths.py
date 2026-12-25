"""Local file selection for tools whose video is unknown at construction time."""

import os
import stat
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from threading import Lock
from uuid import uuid4

import av

from agno_video.decoder import ReadError, Video, file_stamp, probe

Roots = str | Path | Iterable[str | Path]


def _local(value: str | Path) -> Path:
    raw = os.fspath(value)
    path = Path(raw)
    if (
        not raw.strip()
        or "\0" in raw
        or raw.replace("\\", "/").startswith("//")
        or ":" in raw[len(path.drive) :]
        or (os.name == "nt" and (path.drive or path.root) and not path.is_absolute())
    ):
        raise ReadError("Expected a local file path without URLs or network shares.")
    return path


class PathVideos:
    """Resolve paths against a fixed base and cache only the last 128 video descriptors."""

    def __init__(self, allowed_roots: Roots | None = None, allow_any_local_path: bool = False):
        if not isinstance(allow_any_local_path, bool):
            raise TypeError("allow_any_local_path must be a boolean.")
        if allow_any_local_path and allowed_roots is not None:
            raise ValueError("Choose allowed_roots or allow_any_local_path, not both.")
        roots = (Path.cwd(),) if allowed_roots is None else allowed_roots
        if isinstance(roots, (str, Path)):
            roots = (roots,)
        resolved = tuple(_local(_local(root).resolve(strict=True)) for root in roots)
        if not resolved or any(not root.is_dir() for root in resolved):
            raise ValueError("allowed_roots requires at least one existing directory.")
        self.base = resolved[0]
        self.roots = () if allow_any_local_path else resolved
        self._entries: OrderedDict[Path, tuple[str, Video]] = OrderedDict()
        self._lock = Lock()

    def _resolve(self, value: str | Path):
        try:
            path = _local((self.base / _local(value)).resolve(strict=True))
            if self.roots and not any(path.is_relative_to(root) for root in self.roots):
                raise ReadError("Path outside allowed directories.")
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise ReadError("Expected a regular local video file.")
            return path, file_stamp(info)
        except ReadError:
            raise
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            raise ReadError("Video file not found or inaccessible.") from exc

    def open(self, value: str | Path) -> tuple[str, Video]:
        path, stamp = self._resolve(value)
        with self._lock:
            entry = self._entries.get(path)
            if entry is not None and entry[1].stamp == stamp:
                self._entries.move_to_end(path)
                return entry
            self._entries.pop(path, None)
            try:
                video = probe(path, stamp)
            except (av.FFmpegError, OSError, ValueError, OverflowError) as exc:
                raise ReadError(
                    "Cannot open this video. Choose a readable, self-contained video file."
                ) from exc
            entry = ("video_" + uuid4().hex, video)
            self._entries[path] = entry
            if len(self._entries) > 128:
                self._entries.popitem(last=False)
            return entry

    def get(self, ref: str) -> Video | None:
        """Native reads only accept previously opened IDs. Never rebind an ID to a changed file."""
        with self._lock:
            video = next((v for key, v in self._entries.values() if key == ref), None)
            if video is None:
                return None
            try:
                path, stamp = self._resolve(video.path)
            except ReadError:
                return None
            if path != video.path or stamp != video.stamp:
                self._entries.pop(video.path)
                return None
            self._entries.move_to_end(path)
            return video
