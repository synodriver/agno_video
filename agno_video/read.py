"""Register a local file from application code and optionally generate a small preview."""

import io
import json
from pathlib import Path

from agno.media import Image
from agno.tools.function import ToolResult
from PIL import Image as PILImage
from PIL import ImageDraw, ImageOps

from agno_video.decoder import read_frames
from agno_video.registry import VideoRegistry


def read_video(registry: VideoRegistry, file: str | Path, preview=True) -> ToolResult:
    """Host-side attachment helper. Do not expose its path argument to the model."""
    ref = registry.register(file)
    video = registry.get(ref)
    info = video.info
    content = json.dumps({"source_ref": ref, **info})
    if not preview:
        return ToolResult(content=content)
    duration = video.video_duration
    fps = min(info["source_fps"], 6 / duration)
    scale = min(1, 240 / info["width"], 135 / info["height"])
    size = {key: max(1, round(info[key] * scale)) for key in ("width", "height")}
    frames = read_frames(video, 0, duration, fps, 6, size=size, png=True)
    if not frames:
        return ToolResult(content=content)
    cols = min(3, len(frames))
    sheet = PILImage.new("RGB", (cols * 240, ((len(frames) + cols - 1) // cols) * 156), "#121212")
    draw = ImageDraw.Draw(sheet)
    for i, frame in enumerate(frames):
        x, y = i % cols * 240, i // cols * 156
        with PILImage.open(io.BytesIO(frame.content)) as img:
            sheet.paste(ImageOps.pad(img, (240, 135), color="#121212"), (x, y))
        draw.text((x + 6, y + 137), f"{frame.metadata['video_time']:.3f} s", fill="white")
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=88)
    return ToolResult(content=content, images=[Image(content=buf.getvalue(), mime_type="image/jpeg")])
