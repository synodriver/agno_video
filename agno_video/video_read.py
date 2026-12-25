"""Client executor for the native Responses video_read tool."""

import json
import math

import av
from agno.tools.function import ToolResult

from agno_video.decoder import MAX_FRAMES, ReadError, read_audio, read_frames
from agno_video.paths import PathVideos
from agno_video.registry import as_registry


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _segment(video, start, end, modes, frames):
    if not _number(start) or not _number(end):
        raise ReadError("Specify finite start_seconds and end_seconds.")
    end = min(end, video.info["duration_seconds"])
    if not 0 <= start < end:
        raise ReadError("Specify a nonempty interval within the video.")
    if (
        not modes
        or len(modes) > 2
        or any(m not in ("frames", "audio") for m in modes)
        or ("frames" in modes) != (frames is not None)
    ):
        raise ReadError("Specify frames options exactly when requesting frames.")
    images, clip = [], None
    if "frames" in modes:
        fps = frames.get("fps") if isinstance(frames, dict) else None
        if not _number(fps) or fps <= 0:
            raise ReadError("Specify a positive frame rate.")
        if (end - start) * fps > MAX_FRAMES + 1e-9:
            raise ReadError("More than 16,384 frames. Reduce fps or shorten the interval.")
        count = max(1, math.ceil((end - start) * fps - 1e-9))
        images = read_frames(video, start, end, fps, count, size=frames.get("size"), crop=frames.get("crop"))
        if not images:
            raise ReadError("No frames in this interval. Try a wider interval.")
    if "audio" in modes:
        clip = read_audio(video, start, end - start)
        if not clip and video.info["has_audio"]:
            raise ReadError("No usable audio. Request at least 12.5 ms within the audio track.")
    if not images and not clip:
        raise ReadError("This video has no audio track.")
    summary = {"frame_count": len(images), "audio_seconds": clip.duration if clip else 0}
    return ToolResult(content=json.dumps(summary), images=images or None, audios=[clip] if clip else None)


def make_video_open(paths: PathVideos):
    def video_open(path: str) -> ToolResult:
        """Open a local video before using native video_read. Returns video_id and metadata.

        Args:
            path: Local video path obtained from the user or another tool.
        """
        try:
            ref, video = paths.open(path)
        except ReadError as exc:
            return ToolResult(content=str(exc))
        return ToolResult(content=json.dumps({"video_id": ref, **video.info}))

    return video_open


def make_video_read(file):
    registry = file if isinstance(file, PathVideos) else as_registry(file)

    def video_read(
        action: str,
        video_id: str,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        modalities: list[str] | None = None,
        frames: dict | None = None,
    ) -> ToolResult:
        """Execute a native metadata or segment request against an attached video."""
        video = registry.get(video_id)
        if video is None:
            if isinstance(registry, PathVideos):
                return ToolResult(content="Unknown or changed video_id. Call video_open again.")
            return ToolResult(content="Unknown video_id. Use an attached video.")
        if action == "metadata":
            return ToolResult(content=json.dumps(video.info))
        if action != "read":
            return ToolResult(content="Expected metadata or read.")
        try:
            return _segment(video, start_seconds, end_seconds, modalities, frames)
        except ReadError as exc:
            return ToolResult(content=str(exc))
        except (av.FFmpegError, OSError, ValueError, OverflowError):
            return ToolResult(content="Cannot decode this interval. Try a different window.")

    return video_read
