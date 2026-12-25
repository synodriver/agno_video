"""Only the host application can register paths."""

from pathlib import Path

from agno_video.decoder import Video, probe


class VideoRegistry:
    def __init__(self, files=()):
        self._videos: dict[str, Video] = {}
        for file in [files] if isinstance(files, (str, Path)) else files:
            self.register(file)

    def register(self, file: str | Path) -> str:
        path = Path(file).resolve(strict=True)
        if not path.is_file():
            raise ValueError("Expected a local video file.")
        ref = f"video_{len(self._videos) + 1}"
        self._videos[ref] = probe(path)
        return ref

    def snapshot(self) -> "VideoRegistry":
        """Freeze the set of authorized IDs for one toolkit without probing the files again."""
        registry = VideoRegistry()
        registry._videos = self._videos.copy()
        return registry

    @property
    def ids(self):
        return tuple(self._videos)

    def get(self, ref):
        return self._videos.get(ref) if isinstance(ref, str) else None


def as_registry(files):
    return files if isinstance(files, VideoRegistry) else VideoRegistry(files)
