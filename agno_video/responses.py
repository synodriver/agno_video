"""Agno 3.1.10 adapters for ordinary function and native video tools."""

import base64
import json
from dataclasses import dataclass

from agno.models.message import Message
from agno.models.openai import OpenAIResponses

from agno_video.decoder import AUDIO_RATE, Budget, ReadError

CALL_NAMES = {"video_view", "video_read"}
CALLS = {"video_metadata_call": "metadata", "video_read_call": "read"}


def _url(item):
    return f"data:{item.mime_type};base64," + base64.b64encode(item.content).decode("ascii")


class _VideoMediaResponses(OpenAIResponses):
    def _format_tools(self, tools):
        return super()._format_tools([t for t in tools or () if not getattr(t, "video_inactive", False)])

    def _format_tool_params(self, messages, tools=None):
        # Token counting can bypass _format_tools and pass Function objects directly.
        active = [t for t in tools or () if not getattr(t, "video_inactive", False)]
        return super()._format_tool_params(messages, active)

    def _handle_function_call_media(self, messages, function_call_results, send_media_to_model=True):
        # Keep media on its own tool result for correct call_id pairing, including parallel reads.
        if not send_media_to_model:
            for msg in function_call_results:
                if msg.tool_name in CALL_NAMES:
                    msg.content = "Sending media to the model is disabled."
            return super()._handle_function_call_media(messages, function_call_results, False)
        ordinary = [msg for msg in function_call_results if msg.tool_name not in CALL_NAMES]
        super()._handle_function_call_media(messages, ordinary, send_media_to_model)


def _view_parts(msg, audio_parts, budget):
    try:
        budget.reserve([*(msg.images or []), *(msg.audio or [])])
    except ReadError as exc:
        return str(exc)
    parts = [{"type": "input_text", "text": msg.content}]
    for image in msg.images or []:
        parts.append({"type": "input_text", "text": f"Frame at {image.metadata['video_time']:.9f} seconds."})
        parts.append({"type": "input_image", "detail": "auto", "image_url": _url(image)})
    for clip in msg.audio or []:
        first, last = clip.metadata["sample_start"], clip.metadata["sample_end"]
        parts.append({"type": "input_text", "text": f"Audio samples [{first}, {last}) at {AUDIO_RATE} Hz."})
        parts.append({"type": "input_text", "text": "(audio attached in following user message)"})
        audio_parts.append({"type": "input_text", "text": "Attached audio from video_view:"})
        audio_parts.append({"type": "input_audio", "audio_url": _url(clip)})
    return parts if msg.images else "\n".join(part["text"] for part in parts)


class VideoResponses(_VideoMediaResponses):
    """Keep text and PNGs in the function output. Attach audio after the entire tool batch."""

    def _format_tool_params(self, messages, tools=None):
        tools = super()._format_tool_params(messages, tools)
        # Agno narrows union types to their first member in Responses schemas.
        for spec in tools:
            if spec.get("name") == "video_view":
                dimension = {"type": "integer", "minimum": 16, "maximum": 2048}
                spec["parameters"]["properties"]["resolution"] = {
                    "description": "Short side in pixels (default 360) or exact output size.",
                    "anyOf": [
                        dimension,
                        {
                            "type": "object",
                            "required": ["width", "height"],
                            "properties": {"width": dimension, "height": dimension},
                            "additionalProperties": False,
                        },
                    ],
                }
        return tools

    def _format_messages(self, messages, compress_tool_results=False, tools=None):
        budget = Budget()
        prepared = []
        audio_parts = []
        for msg in messages:
            if msg.role != "tool" and audio_parts:
                prepared.append(Message(role="user", content=audio_parts))
                audio_parts = []
            if msg.role == "tool" and msg.tool_name == "video_view" and (msg.images or msg.audio):
                output = _view_parts(msg, audio_parts, budget)
                msg = msg.model_copy(
                    update={"content": output, "compressed_content": None, "images": None, "audio": None}
                )
            prepared.append(msg)
        if audio_parts:
            prepared.append(Message(role="user", content=audio_parts))
        return super()._format_messages(prepared, compress_tool_results, tools=tools)


def _wire_item(item):
    # Older SDKs retain unknown output fields as extras on ResponseOutputMessage.
    raw = item.model_dump(mode="json", exclude_unset=True)
    if raw["type"] in CALLS:
        raw.setdefault("execution", "client")
        if raw["execution"] != "client":
            raise ValueError("Expected a client video call.")
    return raw


def _agno_call(raw):
    args = {
        key: raw[key]
        for key in ("video_id", "start_seconds", "end_seconds", "modalities", "frames")
        if key in raw
    }
    args["action"] = CALLS[raw["type"]]
    return {
        "id": raw.get("id") or raw["call_id"],
        "call_id": raw["call_id"],
        "type": "function",
        "function": {"name": "video_read", "arguments": json.dumps(args)},
    }


def _native_output(call, msg, budget):
    result = {"type": call["type"] + "_output", "call_id": call["call_id"], "execution": "client"}
    if call["type"] == "video_metadata_call":
        try:
            result["output"] = json.loads(msg.content)
        except (TypeError, ValueError):
            result["output"] = msg.content or "Metadata unavailable."
        return result

    result["status"] = "completed"
    if not msg.images and not msg.audio:
        result["output"] = msg.content or "No media available."
        return result
    try:
        budget.reserve([*(msg.images or []), *(msg.audio or [])])
    except ReadError as exc:
        result["output"] = str(exc)
        return result
    media = {}
    if msg.images:
        media["frames"] = [
            {"timestamp_seconds": img.metadata["video_time"], "image_url": _url(img)} for img in msg.images
        ]
    if msg.audio:
        clip = msg.audio[0]
        media["audio"] = {"start_seconds": clip.metadata["video_time"], "audio_url": _url(clip)}
    result["output"] = media
    return result


def _opened_id(msg):
    if msg.role == "tool" and msg.tool_name == "video_open":
        try:
            data = json.loads(msg.content)
        except (ValueError, TypeError):
            return None
        if isinstance(data, dict) and isinstance(data.get("video_id"), str):
            return data["video_id"]
    return None


def _reference(ref):
    return {"type": "input_video_reference", "execution": "client", "video_id": ref}


def _is_native_tool(tool):
    if isinstance(tool, dict):
        return tool.get("type") == "video_read" or tool.get("function", tool).get("name") == "video_read"
    return getattr(tool, "name", None) == "video_read"


def _with_opened_videos(messages):
    # Derive references from this conversation only. Preserve the replay prefix
    # and finish all parallel tool outputs before adding a new user message.
    seen = set()
    refs = []
    for msg in messages:
        if refs and msg.role != "tool":
            yield Message(role="user", content=refs)
            refs = []
        yield msg
        ref = _opened_id(msg)
        if ref and ref not in seen:
            refs.append(_reference(ref))
            seen.add(ref)
    if refs:
        yield Message(role="user", content=refs)


@dataclass
class NativeVideoResponses(_VideoMediaResponses):
    """Use Agno's function execution loop internally and native client video items on the wire."""

    video_ids: tuple[str, ...] = ()
    dynamic_paths: bool = False
    store: bool = False

    def _format_tool_params(self, messages, tools=None):
        specs = super()._format_tool_params(messages, tools)
        if self.dynamic_paths and not any(_opened_id(msg) for msg in messages or ()):
            return [spec for spec in specs if spec.get("name") != "video_read"]
        return [
            {"type": "video_read", "execution": "client"} if spec.get("name") == "video_read" else spec
            for spec in specs
        ]

    def _parse_provider_response(self, response, **kwargs):
        model = super()._parse_provider_response(response, **kwargs)
        if any(item.type in CALLS for item in response.output):
            replay = [_wire_item(item) for item in response.output]
            model.provider_data = {**(model.provider_data or {}), "video_replay": replay}
            ordinary = iter(model.tool_calls or [])
            model.tool_calls = [
                _agno_call(raw) if raw["type"] in CALLS else next(ordinary)
                for raw in replay
                if raw["type"] in CALLS or raw["type"] == "function_call"
            ]
        return model

    def _parse_provider_response_delta(self, stream_event, assistant_message, tool_use):
        delta, tool_use = super()._parse_provider_response_delta(stream_event, assistant_message, tool_use)
        if stream_event.type == "response.output_item.done":
            raw = _wire_item(stream_event.item)
            delta.provider_data = {**(delta.provider_data or {}), "video_replay": [raw]}
            if raw["type"] in CALLS:
                call = _agno_call(raw)
                delta.tool_calls = [call]
                assistant_message.tool_calls = [*(assistant_message.tool_calls or []), call]
        return delta, tool_use

    def _format_messages(self, messages, compress_tool_results=False, tools=None):
        if self._effective_store() is not False:
            raise ValueError("Native video reads require store=False in this adapter.")
        budget = Budget()
        items = []
        pending = {}
        normal = []
        if self.dynamic_paths:
            messages = _with_opened_videos(messages)
        for msg in messages:
            replay = (msg.provider_data or {}).get("video_replay", [])
            if msg.role == "assistant" and any(item["type"] in CALLS for item in replay):
                if normal:
                    items.extend(super()._format_messages(normal, compress_tool_results, tools))
                    normal.clear()
                # Replay the entire output in order, including encrypted reasoning and compression.
                items.extend(replay)
                for item in replay:
                    if item["type"] in CALLS or item["type"] == "function_call":
                        pending[item.get("id") or item["call_id"]] = item
                        pending[item["call_id"]] = item
            elif msg.role == "tool" and msg.tool_call_id in pending:
                call = pending[msg.tool_call_id]
                if call["type"] in CALLS:
                    items.append(_native_output(call, msg, budget))
                else:
                    items.append(
                        {"type": "function_call_output", "call_id": call["call_id"], "output": msg.content}
                    )
            else:
                normal.append(msg)
        if normal:
            items.extend(super()._format_messages(normal, compress_tool_results, tools))

        # A toolkit can be removed with Agent.set_tools() after the model was adapted.
        if not self.video_ids or (not pending and not any(_is_native_tool(t) for t in tools or ())):
            return items
        refs = [_reference(ref) for ref in self.video_ids]
        for item in items:
            if isinstance(item, dict) and item.get("role") == "user":
                content = item.get("content", [])
                if isinstance(content, str):
                    content = [{"type": "input_text", "text": content}]
                item["content"] = refs + content
                break
        return items
