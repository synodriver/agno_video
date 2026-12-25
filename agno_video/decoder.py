"""Shared PyAV decoder. Crop coordinates refer to the displayed, rotated frame."""

import io
import math
import os
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import av
from agno.media import Audio, Image

AUDIO_RATE = 24000
MAX_FRAMES = 16384
MAX_INLINE = 512 * 1024**2 - 1
MAX_ITEM = 50 * 1024**2
MAX_PCM = 64 * 1024**2


class ReadError(ValueError):
    """A diagnostic that is safe to show to the model."""


@dataclass(frozen=True)
class Video:
    path: Path
    info: dict
    video_duration: float
    origin: float
    video_stream: int
    audio_stream: int | None
    stamp: tuple[int, ...] | None = None


def url_size(mime, length):
    return len(f"data:{mime};base64,") + 4 * ((length + 2) // 3)


@dataclass
class Budget:
    inline: int = MAX_INLINE
    pcm: int = MAX_PCM

    def reserve(self, media):
        size = sum(url_size(m.mime_type, len(m.content)) for m in media)
        pcm = sum(round(m.duration * m.sample_rate) * 2 for m in media if isinstance(m, Audio))
        if size > self.inline or pcm > self.pcm:
            raise ReadError("Media budget exceeded. Request fewer or smaller frames or shorter audio.")
        self.inline -= size
        self.pcm -= pcm


def file_stamp(stat: os.stat_result) -> tuple[int, ...]:
    # On Windows ctime can differ between path.stat() and fstat() for the same file.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def _open(path, stamp):
    if stamp is None:
        with av.open(str(path), options={"protocol_whitelist": "file"}) as source:
            yield source
        return
    # Model-selected files must be self-contained. Do not let FFmpeg open
    # extra files or URLs referenced by a playlist or an image sequence.
    with path.open("rb") as stream:
        if file_stamp(os.fstat(stream.fileno())) != stamp:
            raise ReadError("Video changed. Open it again and restart without a cursor.")
        with av.open(stream, options={"protocol_whitelist": "none"}) as source:
            yield source


def probe(path: Path, stamp: tuple[int, ...] | None = None) -> Video:
    with _open(path, stamp) as source:
        videos = [s for s in source.streams.video if not s.disposition & av.stream.Disposition.attached_pic]
        if not videos:
            raise ValueError("No video stream found.")
        video = max(videos, key=lambda s: bool(s.disposition & av.stream.Disposition.default))
        audio = source.streams.best("audio")
        # A recording can continue playing audio after its last image.
        stream_duration = float(video.duration * video.time_base) if video.duration else 0
        duration = source.duration / av.time_base if source.duration else stream_duration
        rate = video.average_rate or video.guessed_rate or video.base_rate
        if duration <= 0 or not rate or rate <= 0:
            raise ValueError("This video needs a measurable duration and frame rate.")
        first = next(source.decode(video), None)
        if first is None:
            raise ValueError("Cannot decode the first frame.")
        origin = (
            float(video.start_time * video.time_base) if video.start_time is not None else first.time or 0
        )
        w = max(1, math.floor(first.width * (video.sample_aspect_ratio or 1) + 0.5))
        h = first.height
        if first.rotation % 90:
            raise ValueError("Only right-angle display rotations are supported.")
        if first.rotation % 180 == 90:
            w, h = h, w
        info = {
            "duration_seconds": duration,
            "width": w,
            "height": h,
            "source_fps": float(rate),
            "has_audio": audio is not None,
        }
        return Video(
            path,
            info,
            stream_duration or duration,
            origin,
            video.index,
            audio.index if audio else None,
            stamp,
        )


def dimensions(size, minimum=1, maximum=8192):
    if not isinstance(size, dict) or set(size) != {"width", "height"}:
        raise ReadError("Specify width and height.")
    w, h = size["width"], size["height"]
    if any(type(n) is not int or not minimum <= n <= maximum for n in (w, h)) or w * h > 33554432:
        raise ReadError("Invalid frame dimensions. Request smaller frames.")
    return w, h


def _filter(graph, frames):
    """Drain each push, then signal EOF so fps and aresample release their tails."""
    for frame in chain(frames, [None]):
        graph.push(frame)
        while True:
            try:
                yield graph.pull()
            except av.BlockingIOError:
                break
            except av.EOFError:
                return


def _video_graph(first, video, fps, size, crop, png, trim, duration):
    graph = av.filter.Graph()
    graph.threads = 2
    nodes = [graph.add_buffer(template=first)]
    rotation = first.rotation % 360
    if rotation == 180:
        nodes.extend([graph.add("hflip"), graph.add("vflip")])
    elif rotation:
        nodes.append(graph.add("transpose", "cclock" if rotation == 90 else "clock"))
    # OMP places fps before resizing for view, after cropping and scaling for native reads.
    if png:
        nodes.append(graph.add("fps", f"fps={fps}:start_time=0:round=up:eof_action=pass"))
    w, h = video.info["width"], video.info["height"]
    if (w, h) != ((first.height, first.width) if rotation % 180 else (first.width, first.height)):
        nodes.append(graph.add("scale", f"{w}:{h}:flags=bilinear"))
    if crop is not None:
        x, y, w, h = crop
        nodes.append(graph.add("crop", f"{w}:{h}:{x}:{y}"))
    if size != (w, h):
        nodes.append(graph.add("scale", f"{size[0]}:{size[1]}:flags=lanczos"))
    if not png:
        nodes.append(graph.add("fps", f"fps={fps}:start_time=0:round=near"))
        # Match output-side -ss/-t in the native ffmpeg command, after fps resampling.
        nodes.append(graph.add("trim", f"start={trim:.6f}:duration={duration:.6f}"))
    nodes.append(graph.add("format", "pix_fmts=rgb24" if png else "pix_fmts=yuvj420p"))
    graph.link_nodes(*nodes, graph.add("buffersink"))
    graph.configure()
    return graph


def _image_encoder(frame, png):
    codec = av.CodecContext.create("png" if png else "mjpeg", "w")
    codec.width, codec.height = frame.width, frame.height
    codec.time_base = frame.time_base
    codec.pix_fmt = frame.format.name
    if not png:
        codec.qscale = True
        codec.global_quality = 5
    codec.thread_count = 1
    codec.open()
    return codec


def _video_input(source, stream, origin, seek, stop):
    if seek > 0:
        source.seek(math.floor((origin + seek) / stream.time_base), stream=stream)
    shift = round((origin + seek) / stream.time_base)
    for frame in source.decode(stream):
        if frame.pts is None or frame.pts < shift:
            continue
        if stop is not None and frame.time - origin >= stop - 1e-9:
            break
        frame.pts -= shift
        yield frame


def read_frames(video, start, end, fps, count, *, size=None, crop=None, png=False):
    if count > MAX_FRAMES:
        raise ReadError("More than 16,384 frames. Reduce fps or shorten the interval.")
    w, h = video.info["width"], video.info["height"]
    box = None
    if crop is not None:
        if not isinstance(crop, dict) or set(crop) != {"x", "y", "width", "height"}:
            raise ReadError("Specify crop x, y, width and height.")
        x, y, cw, ch = (crop[k] for k in ("x", "y", "width", "height"))
        if any(type(n) is not int for n in (x, y, cw, ch)) or not (
            0 <= x < x + cw <= w and 0 <= y < y + ch <= h
        ):
            raise ReadError("Choose a crop inside the display dimensions.")
        box = (x, y, cw, ch)
        if size is None:
            size = {"width": cw, "height": ch}
    output_size = dimensions(size) if size is not None else dimensions({"width": w, "height": h})

    seek = start if png else start - 1.5 if start > 2 else 0
    trim = start - seek
    images = []
    budget = Budget()
    with _open(video.path, video.stamp) as source:
        stream = source.streams[video.video_stream]
        frames = _video_input(source, stream, video.origin, seek, end if png else None)
        first = next(frames, None)
        if first is None:
            return []
        graph = _video_graph(first, video, fps, output_size, box, png, trim, end - start)
        encoder = None
        for frame in _filter(graph, chain([first], frames)):
            # image2's auto sync can start at tick 1 for a half-frame output seek.
            # With multiple streams the CLI fills tick 0, otherwise it keeps the gap.
            copies = 1
            if not png and trim:
                tick = frame.pts - math.ceil(round(trim, 6) / float(frame.time_base) - 0.5)
                if len(source.streams) > 1:
                    copies = min(2, tick + 1 - len(images))
                elif tick * frame.time_base >= round(end - start, 6):
                    break
            if encoder is None:
                encoder = _image_encoder(frame, png)
            (packet,) = encoder.encode(frame)
            if packet.size > MAX_ITEM:
                raise ReadError("An image exceeds 50 MiB. Request smaller frames.")
            for _ in range(copies):
                # showinfo includes preroll, so OMP labels retained frames on the request grid.
                t = start + len(images) / fps
                if t >= end or len(images) >= count:
                    return images
                img = Image(
                    content=bytes(packet),
                    mime_type="image/png" if png else "image/jpeg",
                    metadata={"video_time": t if png else round(t, 6)},
                )
                budget.reserve([img])
                images.append(img)
            if len(images) == count:
                break
    return images


def _audio_input(source, stream, begin, duration):
    for frame in source.decode(stream):
        if frame.pts is None:
            continue
        if frame.time >= begin + duration:
            break
        frame.pts -= round(begin / frame.time_base)
        yield frame


def _aac(frames, rate, bitrate):
    buf = io.BytesIO()

    # MP4 faststart reopens the output to move moov before mdat. Keep both passes in memory.
    def reopen(_url, _flags, _options):
        return io.BytesIO(buf.getvalue())

    with av.open(buf, "w", format="ipod", options={"movflags": "+faststart"}, io_open=reopen) as mux:
        audio = mux.add_stream("aac", rate=rate)
        audio.cctx.layout = "mono"
        audio.cctx.profile = "LC"
        audio.cctx.bit_rate = bitrate
        for frame in frames:
            mux.mux(audio.encode(frame))
        mux.mux(audio.encode())
    return buf.getvalue()


def read_audio(video, start, duration):
    if video.audio_stream is None:
        return None
    if round(duration * AUDIO_RATE) < 300:
        raise ReadError("Request at least 12.5 milliseconds of audio.")
    with _open(video.path, video.stamp) as source:
        stream = source.streams[video.audio_stream]
        rate = min(stream.cctx.sample_rate or AUDIO_RATE, AUDIO_RATE)
        bitrate = min(stream.cctx.bit_rate or 128000, 128000)
        if duration > 1200 or round(duration * rate) * 2 > MAX_PCM:
            raise ReadError("Request a shorter audio interval (at most 20 minutes).")
        begin = video.origin + start
        if start > 0.5:
            source.seek(math.floor((begin - 0.5) / stream.time_base), stream=stream)
        frames = _audio_input(source, stream, begin, duration)
        first = next(frames, None)
        if first is None:
            return None
        graph = av.filter.Graph()
        graph.threads = 1
        graph.link_nodes(
            graph.add_abuffer(
                sample_rate=first.sample_rate,
                format=first.format.name,
                layout=first.layout.name,
                time_base=first.time_base,
            ),
            graph.add("aresample", f"{rate}:first_pts=0"),
            graph.add("aformat", "sample_fmts=fltp:channel_layouts=mono"),
            graph.add("atrim", f"end_sample={round(duration * rate)}"),
            graph.add("abuffersink"),
        )
        graph.configure()
        filtered = _filter(graph, chain([first], frames))
        head = next(filtered, None)
        if head is None:
            return None
        data = _aac(chain([head], filtered), rate, bitrate)
    if url_size("audio/mp4", len(data)) > MAX_ITEM:
        raise ReadError("Audio exceeds 50 MiB. Request a shorter interval.")
    return Audio(
        content=data,
        format="m4a",
        mime_type="audio/mp4",
        duration=duration,
        sample_rate=rate,
        channels=1,
        metadata={"video_time": start},
    )
