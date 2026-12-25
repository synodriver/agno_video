"""Paginated function tool for image-capable Responses backends."""

import hashlib
import json
import math
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

import av
from agno.tools.function import ToolResult

from agno_video.decoder import AUDIO_RATE, ReadError, dimensions, read_audio, read_frames
from agno_video.paths import PathVideos
from agno_video.registry import as_registry
from agno_video.responses import VideoResponses

FRAMES_PER_PAGE = 12
SAMPLES_PER_PAGE = 24 * AUDIO_RATE


def _js_number(value):
    # JSON.stringify emits decimal numbers in this range, including integral floats.
    value = float(value)
    if value.is_integer():
        return str(int(value))
    if abs(value) >= 1e-6:
        return format(Decimal(str(value)), "f")
    return str(value).replace("e-0", "e-")


def _cursor_key(ref, start, end, fps, modes, resolution):
    def compact(value):
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    parts = [
        compact(ref),
        _js_number(start),
        _js_number(end),
        _js_number(fps),
        compact(modes),
        compact(resolution),
    ]
    return hashlib.sha256(("[" + ",".join(parts) + "]").encode()).hexdigest()[:24]


def _offsets(cursor, key, frames, samples):
    if cursor is None:
        return 0, 0
    parts = cursor.split(".")
    if (
        len(parts) == 3
        and parts[0] == key
        and len(cursor) <= 96
        and parts[1].isdecimal()
        and parts[2].isdecimal()
    ):
        frame, sample = int(parts[1]), int(parts[2])
        page = max(frame // FRAMES_PER_PAGE, sample // SAMPLES_PER_PAGE)
        if (
            page >= 1
            and frame == min(frames, page * FRAMES_PER_PAGE)
            and sample == min(samples, page * SAMPLES_PER_PAGE)
            and (frame < frames or sample < samples)
        ):
            return frame, sample
    raise ReadError("Invalid cursor. Restart this window without cursor.")


def make_video_view(file):
    registry = as_registry(file)

    def video_view(
        source_ref: str,
        start: float = 0,
        end: float | None = None,
        fps: float = 1,
        resolution: int | dict[str, int] = 360,
        modalities: list[str] | None = None,
        cursor: str | None = None,
        agent=None,
    ) -> ToolResult:
        """Inspect an attached video. Up to 12 images per page, plus 24s of audio on supported adapters.

        Args:
            source_ref: Attachment ID such as video_1.
            start: Inclusive start in seconds, default 0.
            end: Exclusive end in seconds, default start + 600, clipped to duration.
            fps: Frames per second, above 0 up to 60, default 1.
            resolution: Short side in pixels or exact {width, height}, 16 to 2048, default 360.
            modalities: [] for metadata, ["frames"] (default), ["audio"], or both.
            cursor: Copy next_cursor and repeat all other arguments unchanged.
        """
        video = registry.get(source_ref)
        if video is None:
            return ToolResult(content="Unknown attachment. Use a registered source_ref.")
        return _page(video, source_ref, start, end, fps, resolution, modalities, cursor, agent)

    return video_view


@lru_cache(maxsize=4)
def _cwd_videos(cwd: Path):
    return PathVideos(cwd)


def make_path_view(paths: PathVideos | None = None):
    def video_view(
        path: str,
        start: float = 0,
        end: float | None = None,
        fps: float = 1,
        resolution: int | dict[str, int] = 360,
        modalities: list[str] | None = None,
        cursor: str | None = None,
        agent=None,
    ) -> ToolResult:
        """Inspect a local video by path. Each page has up to 12 frames and 24s of audio on supported adapters.

        Args:
            path: Local video path obtained from the user or another tool.
            start: Inclusive start in seconds, default 0.
            end: Exclusive end in seconds, default start + 600, clipped to duration.
            fps: Frames per second, above 0 up to 60, default 1.
            resolution: Short side in pixels or exact {width, height}, 16 to 2048, default 360.
            modalities: [] for metadata, ["frames"] (default), ["audio"], or both.
            cursor: Copy next_cursor and repeat all other arguments unchanged.
        """
        try:
            ref, video = (paths or _cwd_videos(Path.cwd())).open(path)
        except ReadError as exc:
            return ToolResult(content=str(exc))
        return _page(video, ref, start, end, fps, resolution, modalities, cursor, agent)

    return video_view


video_view = make_path_view()


def _page(video, source_ref, start, end, fps, resolution, modalities, cursor, agent):
    info = video.info
    duration = video.video_duration
    modes = ["frames"] if modalities is None else modalities
    if len(modes) > 2 or any(m not in ("frames", "audio") for m in modes):
        return ToolResult(content="Use frames and/or audio.")
    if modes and agent is not None and not agent.send_media_to_model:
        return ToolResult(content="Media input is disabled. Use modalities=[] for metadata only.")

    end = min(start + 600 if end is None else end, duration)
    if not (0 <= start < end and end - start <= 10800):
        return ToolResult(content=f"Choose a nonempty window up to 3 hours within {duration}s.")
    if not 0 < fps <= 60:
        return ToolResult(content="Choose a positive fps up to 60.")
    rate = min(fps, info["source_fps"])
    total = max(1, math.ceil((end - start) * rate - 1e-9)) if "frames" in modes else 0
    first = math.floor(start * AUDIO_RATE + 0.5)
    wants_audio = "audio" in modes
    # Agno injects the running Agent, never a model-supplied argument. A plain
    # adapter can pass images on, but can't reliably deliver audio to the model.
    portable = agent is not None and not isinstance(agent.model, VideoResponses)
    samples = (
        math.floor(end * AUDIO_RATE + 0.5) - first
        if wants_audio and info["has_audio"] and not portable
        else 0
    )
    images, clip = [], None
    try:
        if type(resolution) is int and 16 <= resolution <= 2048:
            w, h = info["width"], info["height"]
            scale = min(1, resolution / min(w, h))
            size = {
                "width": max(1, math.floor(w * scale + 0.5)),
                "height": max(1, math.floor(h * scale + 0.5)),
            }
        else:
            dimensions(resolution, 16, 2048)
            size = resolution
        key = _cursor_key(source_ref, start, end, fps, modes, resolution)
        offset, sample = _offsets(cursor, key, total, samples)
        next_frame = min(total, offset + FRAMES_PER_PAGE)
        next_sample = min(samples, sample + SAMPLES_PER_PAGE)
        if offset < next_frame:
            images = read_frames(
                video,
                start + offset / rate,
                min(end, start + next_frame / rate),
                rate,
                next_frame - offset,
                size=size,
                png=True,
            )
            if not images:
                raise ReadError("No frame falls inside this interval. Try a wider interval.")
        if sample < next_sample:
            clip = read_audio(video, (first + sample) / AUDIO_RATE, (next_sample - sample) / AUDIO_RATE)
            if not clip:
                raise ReadError("No usable audio in this interval.")
            clip.metadata.update(sample_start=first + sample, sample_end=first + next_sample)
    except ReadError as exc:
        return ToolResult(content=str(exc))
    except (av.FFmpegError, OSError, ValueError, OverflowError):
        return ToolResult(content="Cannot decode this interval. Try a different window.")
    cursor_out = f"{key}.{next_frame}.{next_sample}" if next_frame < total or next_sample < samples else None
    status = (
        "not_requested"
        if not wants_audio
        else "no_audio_stream"
        if not info["has_audio"]
        else "present"
        if clip
        else "complete"
    )
    header = {
        "duration_seconds": duration,
        "video_duration_seconds": duration,
        "width": info["width"],
        "height": info["height"],
        "source_fps": info["source_fps"],
        "has_audio": info["has_audio"],
        "window_seconds": [start, end],
        "frame_count": len(images),
        "audio_status": status,
        "timestamp_basis": "research_fps_grid",
        "next_cursor": cursor_out,
    }
    # Keep local convenience fields off the wire so the header matches OMP.
    metadata = {
        "frame_times_seconds": [img.metadata["video_time"] for img in images],
        "audio_seconds": [(first + sample) / AUDIO_RATE, (first + next_sample) / AUDIO_RATE]
        if clip
        else None,
    }
    if portable:
        # Other adapters may move every image into a single follow-up message.
        header["frame_times_seconds"] = metadata["frame_times_seconds"]
        header["audio_input_supported"] = False
        if wants_audio and info["has_audio"]:
            header["audio_status"] = "unsupported"
    return ToolResult(
        content=json.dumps(header, separators=(",", ":")),
        metadata=metadata,
        images=images or None,
        audios=[clip] if clip else None,
    )
