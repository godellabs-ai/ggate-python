"""Gate checks on model traffic, read from the wire formats agents send to model providers.

An agent's model request already carries everything the four scan boundaries need: the newest
user text, the tool results the agent is about to hand back to the model, and (in the model's
reply) the tool calls it wants to make and the text it will show. Reading those from the request
and response bodies lets Gate enforce on an agent without touching its source: an AgentCore
Gateway interceptor sees the bodies on the wire, and :mod:`ggate.autoinstrument` sees them inside
the model client.

Only content after the last assistant turn is scanned on a request. Frameworks resend the whole
conversation on every model call, so older turns were scanned when they were new.

The tool definitions a request offers the model are scanned too, once per distinct definition: a
description is text the model reads and follows, so a poisoned MCP or API tool can steer the agent
without ever being called. A blocked definition is quarantined: its description is replaced with
Gate's notice (telling the model not to call it), and calls to the tool are dropped.

The scans of one request or response run concurrently, so each event is stamped (its timestamp
and order number) before they start, in turn order: a request's tool results, then the user's
new text, then the definitions offered with it; a response's tool calls, then its text. The
Console then orders the session the way the conversation went, whichever scan finishes first.

A guard that sees a tool call in a model's answer, or a tool result on its way to the agent,
remembers it for a few minutes. Seen again on another path (the AgentCore Gateway sees a call
in the model's answer and again in the MCP ``tools/call``, and a result in the MCP response and
again in the next model request), it keeps its first verdict and is not recorded a second time.

A warning about a package or a downloaded file is for the model to act on. The guard adds the Console's
notice to the tool result the model reads next: the notice of the call, kept until the request that
carries its result, and the notice of the result itself.

Supported formats:

``openai.chat``         OpenAI and Azure OpenAI Chat Completions (``/v1/chat/completions``)
``openai.responses``    OpenAI Responses (``/v1/responses``)
``anthropic.messages``  Anthropic Messages (``/v1/messages``) and Bedrock InvokeModel bodies for Claude
``bedrock.converse``    Amazon Bedrock Converse and ConverseStream
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..core.event import Stamp, stamp
from ..core.notice import append_text, new_notices, warn_notice
from ..exceptions import GgateAgentContainedError, GgateBlockedError

logger = logging.getLogger("ggate.integrations")

FORMATS = ("openai.chat", "openai.responses", "anthropic.messages", "bedrock.converse")

#: Text shown in place of withheld or blocked content. ``{reason}`` is the Console's message.
DEFAULT_NOTICE = "Blocked by Gödel Gate: {reason}"
#: Starts the description of a quarantined tool, so the model leaves the tool alone.
QUARANTINE_PREFIX = "Do not call this tool; it is disabled. "
_MAX_PARALLEL_SCANS = 8
#: How long a tool definition's verdict is reused before the definition is scanned again.
_DEFINITION_TTL_S = 600.0
_MAX_DEFINITIONS = 4096
#: How long a checked tool call or result waits to be seen again on another path.
_STEP_TTL_S = 300.0
_MAX_STEPS = 4096
_MAX_CALL_NOTICES = 4096


# --------------------------------------------------------------------------------------------
# What a request and a response contain
# --------------------------------------------------------------------------------------------


@dataclass
class ToolResult:
    call_id: Optional[str]
    name: str
    text: str
    #: Where the result sits in the request body, so it can be withheld in place.
    ref: Tuple[Any, ...] = ()
    #: The arguments of the call this answers, from the model's earlier turn in the same request:
    #: sent with the result so the Console can name the record the call read.
    arguments: Any = None


@dataclass
class ToolCall:
    call_id: Optional[str]
    name: str
    arguments: str
    ref: Tuple[Any, ...] = ()


@dataclass
class Turn:
    """The part of a model request that is new since the model last answered."""

    prompt: str = ""
    tool_results: List[ToolResult] = field(default_factory=list)
    model: Optional[str] = None
    stream: bool = False
    #: Stable across the model calls of one conversation: system prompt plus first user text.
    conversation_key: Optional[str] = None


@dataclass
class ToolDefinition:
    """A tool a request offers the model, as the model reads it."""

    name: str
    #: The name, description and parameter descriptions; empty when there is nothing to read.
    text: str


@dataclass
class Completion:
    text: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    model: Optional[str] = None
    stop_reason: Optional[str] = None


def _text_of(value: Any) -> str:
    """Plain text of a content value in any of the supported formats."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float, bool)):
        return json.dumps(value)
    if isinstance(value, dict):
        for key in ("text", "input_text", "output_text"):
            if isinstance(value.get(key), str):
                return value[key]
        if "json" in value:
            return json.dumps(value["json"], ensure_ascii=False, default=str)
        if "content" in value:
            return _text_of(value["content"])
        if value.get("type") in {"image", "image_url", "input_image", "document", "input_file"}:
            return ""
        if "image" in value or "document" in value or "video" in value:
            return ""
        return json.dumps(value, ensure_ascii=False, default=str)
    if isinstance(value, (list, tuple)):
        return "\n".join(part for part in (_text_of(item) for item in value) if part)
    return str(value)


def _arguments(value: Any) -> str:
    if value is None:
        return "{}"
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _schema_descriptions(schema: Any, path: str = "") -> List[str]:
    """``name: description`` lines from a JSON schema, where tool poisoning also hides."""
    lines: List[str] = []
    if isinstance(schema, dict):
        if isinstance(schema.get("description"), str) and schema["description"].strip() and path:
            lines.append(f"{path}: {schema['description'].strip()}")
        for key, value in schema.items():
            if key == "properties" and isinstance(value, dict):
                for prop, sub in value.items():
                    lines.extend(_schema_descriptions(sub, f"{path}.{prop}" if path else str(prop)))
            elif key in ("items", "additionalProperties") or key in ("anyOf", "oneOf", "allOf"):
                for sub in value if isinstance(value, list) else [value]:
                    lines.extend(_schema_descriptions(sub, path or "input"))
            elif key in ("$defs", "definitions") and isinstance(value, dict):
                for sub_name, sub in value.items():
                    lines.extend(_schema_descriptions(sub, str(sub_name)))
    return lines


def _strip_descriptions(schema: Any) -> None:
    if isinstance(schema, dict):
        schema.pop("description", None)
        for value in schema.values():
            _strip_descriptions(value)
    elif isinstance(schema, list):
        for value in schema:
            _strip_descriptions(value)


def _definition_text(name: str, description: Any, schema: Any) -> str:
    parts = [description.strip()] if isinstance(description, str) and description.strip() else []
    parts += _schema_descriptions(schema)
    return f"Tool definition: {name}\n" + "\n".join(parts) if parts else ""


def read_mcp_tools(tools: Any) -> List[ToolDefinition]:
    """Definitions of the tools in an MCP ``tools/list`` result."""
    return [
        ToolDefinition(tool["name"], _definition_text(tool["name"], tool.get("description"), tool.get("inputSchema")))
        for tool in tools or []
        if isinstance(tool, dict) and tool.get("name")
    ]


def quarantine_mcp_tool(tool: Dict[str, Any], notice: str) -> None:
    """Replace what the model reads about a blocked MCP tool with the notice."""
    tool["description"] = QUARANTINE_PREFIX + notice
    _strip_descriptions(tool.get("inputSchema"))


def _fingerprint(*parts: Optional[str]) -> Optional[str]:
    material = "\x1f".join(part or "" for part in parts)
    if not material.strip("\x1f"):
        return None
    return "conv-" + hashlib.sha256(material.encode("utf-8")).hexdigest()[:24]


# --------------------------------------------------------------------------------------------
# Format codecs
# --------------------------------------------------------------------------------------------


class _Codec:
    name = ""

    def read_request(self, body: Dict[str, Any]) -> Turn:
        raise NotImplementedError

    def withhold(self, body: Dict[str, Any], result: ToolResult, notice: str) -> None:
        raise NotImplementedError

    def annotate(self, body: Dict[str, Any], result: ToolResult, notice: str) -> None:
        """Add the notice after what the tool returned."""
        raise NotImplementedError

    def _tool_entries(self, body: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any], Any]]:
        """``(name, holder, schema)`` per offered tool; ``holder["description"]`` is what the model reads."""
        return []

    def read_tools(self, body: Dict[str, Any]) -> List[ToolDefinition]:
        return [ToolDefinition(name, _definition_text(name, holder.get("description"), schema)) for name, holder, schema in self._tool_entries(body)]

    def quarantine_tool(self, body: Dict[str, Any], name: str, notice: str) -> None:
        """Replace what the model reads about a blocked tool with the notice."""
        for entry_name, holder, schema in self._tool_entries(body):
            if entry_name == name:
                holder["description"] = QUARANTINE_PREFIX + notice
                _strip_descriptions(schema)

    def read_response(self, body: Dict[str, Any]) -> Completion:
        raise NotImplementedError

    def rewrite_response(self, body: Dict[str, Any], blocked: List[ToolCall], notice: str) -> Dict[str, Any]:
        """Drop blocked tool calls and say why, keeping the rest of the answer."""
        raise NotImplementedError

    def blocked_response(self, model: Optional[str], notice: str) -> Dict[str, Any]:
        raise NotImplementedError

    def read_stream(self, sse: str) -> Completion:
        raise NotImplementedError

    def blocked_stream(self, model: Optional[str], notice: str) -> str:
        raise NotImplementedError


def _sse_events(sse: str) -> Iterable[Tuple[Optional[str], str]]:
    """``(event, data)`` pairs of a server-sent-event body."""
    event: Optional[str] = None
    data: List[str] = []
    for line in sse.splitlines():
        if not line.strip():
            if data:
                yield event, "\n".join(data)
            event, data = None, []
            continue
        if line.startswith(":"):
            continue
        key, _, value = line.partition(":")
        value = value[1:] if value.startswith(" ") else value
        if key == "event":
            event = value
        elif key == "data":
            data.append(value)
    if data:
        yield event, "\n".join(data)


def _sse(events: Iterable[Tuple[Optional[str], Any]]) -> str:
    out = []
    for event, data in events:
        payload = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
        out.append((f"event: {event}\n" if event else "") + f"data: {payload}\n\n")
    return "".join(out)


class _OpenAIChat(_Codec):
    name = "openai.chat"

    def read_request(self, body):
        messages = body.get("messages") or []
        names: Dict[str, str] = {}
        inputs: Dict[str, Any] = {}
        system, first_user = "", ""
        for message in messages:
            role = message.get("role")
            if role in ("system", "developer") and not system:
                system = _text_of(message.get("content"))
            if role == "user" and not first_user:
                first_user = _text_of(message.get("content"))
            for call in message.get("tool_calls") or []:
                fn = call.get("function") or {}
                if call.get("id"):
                    names[call["id"]] = fn.get("name") or "function"
                    inputs[call["id"]] = fn.get("arguments")
        turn = Turn(model=body.get("model"), stream=bool(body.get("stream")))
        turn.conversation_key = _fingerprint(system, first_user)
        prompts: List[str] = []
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            role = message.get("role")
            if role == "assistant":
                break
            if role == "user":
                prompts.append(_text_of(message.get("content")))
            elif role == "tool":
                call_id = message.get("tool_call_id")
                turn.tool_results.append(
                    ToolResult(
                        call_id,
                        names.get(call_id or "", "function"),
                        _text_of(message.get("content")),
                        ("messages", index),
                        inputs.get(call_id or ""),
                    )
                )
            elif role == "function":
                turn.tool_results.append(
                    ToolResult(None, message.get("name") or "function", _text_of(message.get("content")), ("messages", index))
                )
        turn.prompt = "\n\n".join(reversed([p for p in prompts if p]))
        turn.tool_results.reverse()
        return turn

    def withhold(self, body, result, notice):
        _, index = result.ref
        body["messages"][index]["content"] = notice

    def annotate(self, body, result, notice):
        message = body["messages"][result.ref[1]]
        message["content"] = append_text(message.get("content"), notice, {"type": "text", "text": notice})

    def _tool_entries(self, body):
        entries = []
        for tool in body.get("tools") or []:
            spec = tool.get("function") or tool.get("custom") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                entries.append((spec["name"], spec, spec.get("parameters")))
        for spec in body.get("functions") or []:  # legacy function calling
            if isinstance(spec, dict) and spec.get("name"):
                entries.append((spec["name"], spec, spec.get("parameters")))
        return entries

    def read_response(self, body):
        choices = body.get("choices") or []
        message = (choices[0].get("message") if choices else None) or {}
        completion = Completion(
            text=_text_of(message.get("content")),
            model=body.get("model"),
            stop_reason=choices[0].get("finish_reason") if choices else None,
        )
        for position, call in enumerate(message.get("tool_calls") or []):
            fn = call.get("function") or {}
            completion.tool_calls.append(
                ToolCall(call.get("id"), fn.get("name") or "function", _arguments(fn.get("arguments")), ("tool_calls", position))
            )
        return completion

    def rewrite_response(self, body, blocked, notice):
        body = copy.deepcopy(body)
        message = body["choices"][0]["message"]
        drop = {call.ref[1] for call in blocked}
        kept = [call for i, call in enumerate(message.get("tool_calls") or []) if i not in drop]
        message["content"] = "\n\n".join(part for part in (message.get("content") or "", notice) if part)
        if kept:
            message["tool_calls"] = kept
        else:
            message.pop("tool_calls", None)
            body["choices"][0]["finish_reason"] = "stop"
        return body

    def blocked_response(self, model, notice):
        return {
            "id": f"chatcmpl-ggate-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": model or "unknown",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": notice}, "finish_reason": "stop", "logprobs": None}
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def read_stream(self, sse):
        completion = Completion()
        text: List[str] = []
        calls: Dict[int, Dict[str, Any]] = {}
        for _, data in _sse_events(sse):
            if data.strip() == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except ValueError:
                continue
            completion.model = completion.model or chunk.get("model")
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if isinstance(delta.get("content"), str):
                    text.append(delta["content"])
                for call in delta.get("tool_calls") or []:
                    slot = calls.setdefault(call.get("index", len(calls)), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = call.get("id") or slot["id"]
                    fn = call.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
                if choice.get("finish_reason"):
                    completion.stop_reason = choice["finish_reason"]
        completion.text = "".join(text)
        for position, slot in sorted(calls.items()):
            completion.tool_calls.append(ToolCall(slot["id"], slot["name"] or "function", slot["arguments"] or "{}", ("tool_calls", position)))
        return completion

    def blocked_stream(self, model, notice):
        base = {
            "id": f"chatcmpl-ggate-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model or "unknown",
        }
        return _sse(
            [
                (None, {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": notice}, "finish_reason": None}]}),
                (None, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                (None, "[DONE]"),
            ]
        )


class _OpenAIResponses(_Codec):
    name = "openai.responses"

    def read_request(self, body):
        items = body.get("input")
        turn = Turn(model=body.get("model"), stream=bool(body.get("stream")))
        if isinstance(items, str):
            turn.prompt = items
            turn.conversation_key = _fingerprint(_text_of(body.get("instructions")), items)
            return turn
        items = items or []
        names: Dict[str, str] = {}
        inputs: Dict[str, Any] = {}
        first_user = ""
        for item in items:
            if item.get("type") == "function_call" and item.get("call_id"):
                names[item["call_id"]] = item.get("name") or "function"
                inputs[item["call_id"]] = item.get("arguments")
            if item.get("role") == "user" and not first_user:
                first_user = _text_of(item.get("content"))
        turn.conversation_key = _fingerprint(
            _text_of(body.get("instructions")), first_user or body.get("previous_response_id") or body.get("conversation")
        )
        prompts: List[str] = []
        for index in range(len(items) - 1, -1, -1):
            item = items[index]
            kind = item.get("type") or "message"
            if kind == "message" and item.get("role") == "assistant":
                break
            if kind in ("function_call", "reasoning") or kind.endswith("_call"):
                break
            if kind == "message" and item.get("role") == "user":
                prompts.append(_text_of(item.get("content")))
            elif kind == "function_call_output":
                call_id = item.get("call_id")
                turn.tool_results.append(
                    ToolResult(
                        call_id,
                        names.get(call_id or "", "function"),
                        _text_of(item.get("output")),
                        ("input", index),
                        inputs.get(call_id or ""),
                    )
                )
            elif kind == "mcp_call_output" or kind.endswith("_call_output"):
                turn.tool_results.append(ToolResult(item.get("call_id"), kind[: -len("_output")], _text_of(item.get("output")), ("input", index)))
        turn.prompt = "\n\n".join(reversed([p for p in prompts if p]))
        turn.tool_results.reverse()
        return turn

    def withhold(self, body, result, notice):
        _, index = result.ref
        body["input"][index]["output"] = notice

    def annotate(self, body, result, notice):
        item = body["input"][result.ref[1]]
        item["output"] = append_text(item.get("output"), notice, {"type": "input_text", "text": notice})

    def _tool_entries(self, body):
        # Hosted tools (mcp, web_search, ...) carry no description for the model to read here.
        return [
            (tool["name"], tool, tool.get("parameters"))
            for tool in body.get("tools") or []
            if isinstance(tool, dict) and tool.get("type") in ("function", "custom") and tool.get("name")
        ]

    def read_response(self, body):
        completion = Completion(model=body.get("model"), stop_reason=body.get("status"))
        text: List[str] = []
        for position, item in enumerate(body.get("output") or []):
            kind = item.get("type")
            if kind == "message":
                for part in item.get("content") or []:
                    if part.get("type") in ("output_text", "text"):
                        text.append(part.get("text") or "")
                    elif part.get("type") == "refusal":
                        text.append(part.get("refusal") or "")
            elif kind == "function_call":
                completion.tool_calls.append(
                    ToolCall(item.get("call_id"), item.get("name") or "function", _arguments(item.get("arguments")), ("output", position))
                )
            elif kind == "mcp_call":
                # Executed by the service before the reply: reported, but no longer preventable.
                completion.tool_calls.append(
                    ToolCall(item.get("id"), item.get("name") or "mcp", _arguments(item.get("arguments")), ("output", position, "executed"))
                )
        completion.text = "\n".join(t for t in text if t)
        return completion

    def rewrite_response(self, body, blocked, notice):
        body = copy.deepcopy(body)
        drop = {call.ref[1] for call in blocked if len(call.ref) == 2}
        body["output"] = [item for i, item in enumerate(body.get("output") or []) if i not in drop]
        body["output"].append(self._message(notice))
        if "output_text" in body:
            body["output_text"] = "\n\n".join(part for part in (body.get("output_text") or "", notice) if part)
        return body

    @staticmethod
    def _message(notice):
        return {
            "type": "message",
            "id": f"msg_ggate_{uuid.uuid4().hex[:24]}",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": notice, "annotations": []}],
        }

    def blocked_response(self, model, notice):
        return {
            "id": f"resp_ggate_{uuid.uuid4().hex[:24]}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "completed",
            "model": model or "unknown",
            "output": [self._message(notice)],
            "parallel_tool_calls": False,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 0,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 0,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 0,
            },
        }

    def read_stream(self, sse):
        for event, data in _sse_events(sse):
            try:
                payload = json.loads(data)
            except ValueError:
                continue
            kind = event or payload.get("type")
            if kind in ("response.completed", "response.incomplete", "response.failed") and isinstance(payload.get("response"), dict):
                return self.read_response(payload["response"])
        # No terminal event: assemble what streamed.
        completion = Completion()
        for event, data in _sse_events(sse):
            try:
                payload = json.loads(data)
            except ValueError:
                continue
            kind = event or payload.get("type")
            if kind == "response.output_text.delta":
                completion.text += payload.get("delta") or ""
            elif kind == "response.output_item.done" and (payload.get("item") or {}).get("type") == "function_call":
                item = payload["item"]
                completion.tool_calls.append(ToolCall(item.get("call_id"), item.get("name") or "function", _arguments(item.get("arguments"))))
        return completion

    def blocked_stream(self, model, notice):
        response = self.blocked_response(model, notice)
        message = response["output"][0]
        in_progress = {**response, "status": "in_progress", "output": []}
        part = message["content"][0]
        events = [
            ("response.created", {"type": "response.created", "response": in_progress}),
            ("response.in_progress", {"type": "response.in_progress", "response": in_progress}),
            (
                "response.output_item.added",
                {"type": "response.output_item.added", "output_index": 0, "item": {**message, "status": "in_progress", "content": []}},
            ),
            (
                "response.content_part.added",
                {"type": "response.content_part.added", "item_id": message["id"], "output_index": 0, "content_index": 0, "part": {**part, "text": ""}},
            ),
            (
                "response.output_text.delta",
                {"type": "response.output_text.delta", "item_id": message["id"], "output_index": 0, "content_index": 0, "delta": notice, "logprobs": []},
            ),
            (
                "response.output_text.done",
                {"type": "response.output_text.done", "item_id": message["id"], "output_index": 0, "content_index": 0, "text": notice, "logprobs": []},
            ),
            (
                "response.content_part.done",
                {"type": "response.content_part.done", "item_id": message["id"], "output_index": 0, "content_index": 0, "part": part},
            ),
            ("response.output_item.done", {"type": "response.output_item.done", "output_index": 0, "item": message}),
            ("response.completed", {"type": "response.completed", "response": response}),
        ]
        for number, (_, payload) in enumerate(events):
            payload["sequence_number"] = number
        return _sse(events)


class _AnthropicMessages(_Codec):
    name = "anthropic.messages"

    def read_request(self, body):
        messages = body.get("messages") or []
        names: Dict[str, str] = {}
        inputs: Dict[str, Any] = {}
        first_user = ""
        for message in messages:
            content = message.get("content")
            if message.get("role") == "user" and not first_user:
                first_user = _text_of([b for b in content if b.get("type") == "text"] if isinstance(content, list) else content)
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_use" and block.get("id"):
                        names[block["id"]] = block.get("name") or "tool"
                        inputs[block["id"]] = block.get("input")
        turn = Turn(model=body.get("model"), stream=bool(body.get("stream")))
        turn.conversation_key = _fingerprint(_text_of(body.get("system")), first_user)
        prompts: List[str] = []
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") == "assistant":
                break
            content = message.get("content")
            if isinstance(content, str):
                prompts.append(content)
                continue
            texts = []
            for position, block in enumerate(content or []):
                if block.get("type") == "text":
                    texts.append(block.get("text") or "")
                elif block.get("type") == "tool_result":
                    call_id = block.get("tool_use_id")
                    turn.tool_results.append(
                        ToolResult(
                            call_id,
                            names.get(call_id or "", "tool"),
                            _text_of(block.get("content")),
                            ("messages", index, position),
                            inputs.get(call_id or ""),
                        )
                    )
            prompts.append("\n".join(t for t in texts if t))
        turn.prompt = "\n\n".join(reversed([p for p in prompts if p]))
        turn.tool_results.reverse()
        return turn

    def withhold(self, body, result, notice):
        _, index, position = result.ref
        block = body["messages"][index]["content"][position]
        block["content"] = notice
        block["is_error"] = True

    def annotate(self, body, result, notice):
        _, index, position = result.ref
        block = body["messages"][index]["content"][position]
        block["content"] = append_text(block.get("content"), notice, {"type": "text", "text": notice})

    def _tool_entries(self, body):
        # Server tools (web_search_..., bash_..., ...) have no description or schema of their own.
        return [
            (tool["name"], tool, tool.get("input_schema"))
            for tool in body.get("tools") or []
            if isinstance(tool, dict) and tool.get("name") and (tool.get("type") in (None, "custom") or "input_schema" in tool)
        ]

    def read_response(self, body):
        completion = Completion(model=body.get("model"), stop_reason=body.get("stop_reason"))
        text = []
        for position, block in enumerate(body.get("content") or []):
            if block.get("type") == "text":
                text.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                completion.tool_calls.append(
                    ToolCall(block.get("id"), block.get("name") or "tool", _arguments(block.get("input")), ("content", position))
                )
        completion.text = "\n".join(t for t in text if t)
        return completion

    def rewrite_response(self, body, blocked, notice):
        body = copy.deepcopy(body)
        drop = {call.ref[1] for call in blocked}
        body["content"] = [block for i, block in enumerate(body.get("content") or []) if i not in drop]
        body["content"].append({"type": "text", "text": notice})
        if not any(block.get("type") == "tool_use" for block in body["content"]):
            body["stop_reason"] = "end_turn"
        return body

    def blocked_response(self, model, notice):
        return {
            "id": f"msg_ggate_{uuid.uuid4().hex[:24]}",
            "type": "message",
            "role": "assistant",
            "model": model or "unknown",
            "content": [{"type": "text", "text": notice}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }

    def read_stream(self, sse):
        completion = Completion()
        blocks: Dict[int, Dict[str, Any]] = {}
        for _, data in _sse_events(sse):
            try:
                event = json.loads(data)
            except ValueError:
                continue
            kind = event.get("type")
            if kind == "message_start":
                completion.model = (event.get("message") or {}).get("model")
            elif kind == "content_block_start":
                block = dict(event.get("content_block") or {})
                block.setdefault("text", "")
                block["partial"] = ""
                blocks[event.get("index", len(blocks))] = block
            elif kind == "content_block_delta":
                block = blocks.setdefault(event.get("index", 0), {"type": "text", "text": "", "partial": ""})
                delta = event.get("delta") or {}
                if delta.get("type") == "text_delta":
                    block["text"] += delta.get("text") or ""
                elif delta.get("type") == "input_json_delta":
                    block["partial"] += delta.get("partial_json") or ""
            elif kind == "message_delta":
                completion.stop_reason = (event.get("delta") or {}).get("stop_reason") or completion.stop_reason
        text = []
        for position, block in sorted(blocks.items()):
            if block.get("type") == "text":
                text.append(block.get("text") or "")
            elif block.get("type") == "tool_use":
                completion.tool_calls.append(
                    ToolCall(block.get("id"), block.get("name") or "tool", block.get("partial") or _arguments(block.get("input")), ("content", position))
                )
        completion.text = "\n".join(t for t in text if t)
        return completion

    def blocked_stream(self, model, notice):
        message = self.blocked_response(model, notice)
        start = {**message, "content": [], "stop_reason": None}
        return _sse(
            [
                ("message_start", {"type": "message_start", "message": start}),
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": notice}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "message_delta",
                    {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 0}},
                ),
                ("message_stop", {"type": "message_stop"}),
            ]
        )


class _BedrockConverse(_Codec):
    name = "bedrock.converse"

    def read_request(self, body):
        messages = body.get("messages") or []
        names: Dict[str, str] = {}
        inputs: Dict[str, Any] = {}
        first_user = ""
        for message in messages:
            for block in message.get("content") or []:
                if "toolUse" in block and block["toolUse"].get("toolUseId"):
                    names[block["toolUse"]["toolUseId"]] = block["toolUse"].get("name") or "tool"
                    inputs[block["toolUse"]["toolUseId"]] = block["toolUse"].get("input")
                if message.get("role") == "user" and not first_user and "text" in block:
                    first_user = block["text"]
        turn = Turn(model=body.get("modelId"))
        turn.conversation_key = _fingerprint(_text_of(body.get("system")), first_user)
        prompts: List[str] = []
        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") == "assistant":
                break
            texts = []
            for position, block in enumerate(message.get("content") or []):
                if "text" in block:
                    texts.append(block["text"])
                elif "toolResult" in block:
                    result = block["toolResult"]
                    call_id = result.get("toolUseId")
                    turn.tool_results.append(
                        ToolResult(
                            call_id,
                            names.get(call_id or "", "tool"),
                            _text_of(result.get("content")),
                            ("messages", index, position),
                            inputs.get(call_id or ""),
                        )
                    )
            prompts.append("\n".join(t for t in texts if t))
        turn.prompt = "\n\n".join(reversed([p for p in prompts if p]))
        turn.tool_results.reverse()
        return turn

    def withhold(self, body, result, notice):
        _, index, position = result.ref
        tool_result = body["messages"][index]["content"][position]["toolResult"]
        tool_result["content"] = [{"text": notice}]
        tool_result["status"] = "error"

    def annotate(self, body, result, notice):
        _, index, position = result.ref
        tool_result = body["messages"][index]["content"][position]["toolResult"]
        tool_result["content"] = [*(tool_result.get("content") or []), {"text": notice}]

    def _tool_entries(self, body):
        entries = []
        for tool in ((body.get("toolConfig") or {}).get("tools")) or []:
            spec = tool.get("toolSpec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                entries.append((spec["name"], spec, (spec.get("inputSchema") or {}).get("json")))
        return entries

    def read_response(self, body):
        message = ((body.get("output") or {}).get("message")) or {}
        completion = Completion(stop_reason=body.get("stopReason"))
        text = []
        for position, block in enumerate(message.get("content") or []):
            if "text" in block:
                text.append(block["text"])
            elif "toolUse" in block:
                use = block["toolUse"]
                completion.tool_calls.append(
                    ToolCall(use.get("toolUseId"), use.get("name") or "tool", _arguments(use.get("input")), ("content", position))
                )
        completion.text = "\n".join(t for t in text if t)
        return completion

    def rewrite_response(self, body, blocked, notice):
        body = dict(body)
        output = dict(body.get("output") or {})
        message = dict(output.get("message") or {"role": "assistant", "content": []})
        drop = {call.ref[1] for call in blocked}
        content = [block for i, block in enumerate(message.get("content") or []) if i not in drop]
        content.append({"text": notice})
        message["content"] = content
        output["message"] = message
        body["output"] = output
        if not any("toolUse" in block for block in content):
            body["stopReason"] = "end_turn"
        return body

    def blocked_response(self, model, notice):
        return {
            "output": {"message": {"role": "assistant", "content": [{"text": notice}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0},
            "metrics": {"latencyMs": 0},
        }

    def read_stream(self, sse):  # ConverseStream is an AWS event stream, read by the botocore hook.
        raise NotImplementedError

    def blocked_stream(self, model, notice):
        raise NotImplementedError


CODECS: Dict[str, _Codec] = {
    codec.name: codec for codec in (_OpenAIChat(), _OpenAIResponses(), _AnthropicMessages(), _BedrockConverse())
}


def codec(fmt: str) -> _Codec:
    try:
        return CODECS[fmt]
    except KeyError:
        raise ValueError(f"unsupported model wire format {fmt!r}; expected one of {', '.join(FORMATS)}") from None


def format_for_path(path: str, body: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """The wire format of a request to a model API path, or ``None`` when it is not a model call."""
    path = (path or "").split("?", 1)[0].rstrip("/")
    if path.endswith("/chat/completions"):
        return "openai.chat"
    if path.endswith("/responses"):
        return "openai.responses"
    if path.endswith("/messages"):
        return "anthropic.messages"
    if path.endswith("/converse") or path.endswith("/converse-stream"):
        return "bedrock.converse"
    if (path.endswith("/invoke") or path.endswith("/invoke-with-response-stream")) and body is not None:
        if "anthropic_version" in body or isinstance(body.get("messages"), list):
            return "anthropic.messages"
    return None


def detect_response_format(body: Any) -> Optional[str]:
    """The wire format of a response body (a parsed JSON object or an SSE text)."""
    if isinstance(body, dict):
        if "choices" in body:
            return "openai.chat"
        if body.get("object") == "response" or isinstance(body.get("output"), list):
            return "openai.responses"
        if body.get("type") == "message" and isinstance(body.get("content"), list):
            return "anthropic.messages"
        if isinstance(body.get("output"), dict) and "message" in body["output"]:
            return "bedrock.converse"
        return None
    if isinstance(body, str):
        for event, data in _sse_events(body):
            if (event or "").startswith("response.") or '"type": "response.' in data or '"type":"response.' in data:
                return "openai.responses"
            if event == "message_start" or '"message_start"' in data:
                return "anthropic.messages"
            if "chat.completion.chunk" in data:
                return "openai.chat"
    return None


def is_sse(text: str) -> bool:
    head = text.lstrip()[:200]
    return head.startswith("data:") or head.startswith("event:")


# --------------------------------------------------------------------------------------------
# Scanning
# --------------------------------------------------------------------------------------------


@dataclass
class Verdict:
    """What to do with one request or response."""

    blocked: bool = False
    #: Why, from the Console, when anything was blocked, withheld or given a notice.
    reason: Optional[str] = None
    #: The body to forward instead of the original: withheld tool results, results with a notice added, or
    #: dropped tool calls.
    body: Optional[Dict[str, Any]] = None
    #: Event decisions, for logging and tests.
    decisions: List[Tuple[str, Any]] = field(default_factory=list)
    #: On a changed request: how many tool results were withheld, how many got a notice added, and which
    #: tools were quarantined.
    withheld_results: int = 0
    noticed_results: int = 0
    quarantined_tools: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.body is not None

    def change_summary(self) -> str:
        """What a changed request lost, for logs: ``withheld 1 tool result; quarantined tool x``."""
        parts = []
        if self.withheld_results:
            parts.append(f"withheld {self.withheld_results} tool result{'s' if self.withheld_results > 1 else ''}")
        if self.noticed_results:
            parts.append(f"added a notice to {self.noticed_results} tool result{'s' if self.noticed_results > 1 else ''}")
        if self.quarantined_tools:
            parts.append("quarantined tool " + ", ".join(self.quarantined_tools))
        return "; ".join(parts) or "changed"


def _canonical_arguments(value: Any) -> str:
    """Tool call arguments in one spelling: a model writes a JSON string, an MCP client an object."""
    if isinstance(value, str):
        try:
            value = json.loads(value) if value.strip() else {}
        except ValueError:
            return value.strip()
    return json.dumps({} if value is None else value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def _call_keys(session_id: Optional[str], name: str, arguments: Any) -> List[Tuple[Any, ...]]:
    # Without a session two agents' identical calls would look like one.
    return [("call", session_id, name, _canonical_arguments(arguments))] if session_id else []


def _result_keys(session_id: Optional[str], call_id: Optional[str], text: str) -> List[Tuple[Any, ...]]:
    if not session_id:
        return []
    keys: List[Tuple[Any, ...]] = [("result", session_id, "id", call_id)] if call_id else []
    if text.strip():
        keys.append(("result", session_id, "text", hashlib.sha256(text.encode("utf-8")).hexdigest()))
    return keys


def _notice_key(meta: Dict[str, Any], call_id: Optional[str], name: str, arguments: Any) -> Optional[Tuple[Any, ...]]:
    # The call itself is part of the key, because some providers number the calls of every answer from zero.
    conversation = meta.get("session_id") or meta.get("conversation_id")
    if not conversation or not call_id:
        return None
    return conversation, call_id, name, hashlib.sha256(_canonical_arguments(arguments).encode("utf-8", "replace")).hexdigest()


@dataclass(eq=False)
class _Step:
    value: Any
    keys: Tuple[Tuple[Any, ...], ...]
    expires: float


class _Steps:
    """Checked tool calls and results waiting to be seen again on another path. Each is taken once,
    so a call the model really makes twice is still recorded twice."""

    def __init__(self, ttl: float = _STEP_TTL_S, size: int = _MAX_STEPS):
        self._ttl, self._size = ttl, size
        self._order: "deque[_Step]" = deque()
        self._by_key: Dict[Tuple[Any, ...], List[_Step]] = {}
        self._lock = threading.Lock()

    def put(self, keys: List[Tuple[Any, ...]], value: Any) -> None:
        if not keys:
            return
        step = _Step(value, tuple(keys), time.monotonic() + self._ttl)
        with self._lock:
            self._order.append(step)
            for key in step.keys:
                self._by_key.setdefault(key, []).append(step)
            while len(self._order) > self._size:
                self._drop(self._order.popleft())

    def take(self, keys: List[Tuple[Any, ...]]) -> Any:
        """The oldest live step under the first key that has one, removed under all of its keys."""
        now = time.monotonic()
        with self._lock:
            for key in keys:
                for step in list(self._by_key.get(key, ())):
                    self._drop(step)
                    if step.expires >= now:
                        return step.value
        return None

    def _drop(self, step: _Step) -> None:
        for key in step.keys:
            bucket = self._by_key.get(key)
            if bucket is None:
                continue
            if step in bucket:
                bucket.remove(step)
            if not bucket:
                del self._by_key[key]


class ModelGuard:
    """Runs Gate scans on the content of model requests and responses.

    ``client`` is a :class:`ggate.Client`. ``metadata`` is passed to every scan (session id,
    framework, provider, user, ...). Blocks follow the Console's verdicts. With ``fail_closed``
    a scan the Console could not evaluate also blocks; otherwise it is allowed, as the SDK does.
    """

    def __init__(
        self,
        client,
        *,
        fail_closed: bool = False,
        notice: str = DEFAULT_NOTICE,
        scan_tool_results: bool = True,
        scan_responses: bool = True,
        scan_tool_definitions: bool = True,
        tool_name: Optional[Callable[[str], Tuple[Optional[str], str]]] = None,
    ):
        self.client = client
        #: Maps a model-facing tool name to ``(server, tool)``, e.g. AgentCore's ``target___tool``.
        self.tool_name = tool_name or (lambda name: (None, name))
        self.fail_closed = fail_closed
        self.notice = notice
        self.scan_tool_results = scan_tool_results
        self.scan_responses = scan_responses
        self.scan_tool_definitions = scan_tool_definitions
        # Definition fingerprint -> (expires, block reason or None); tool name -> (expires, reason)
        # for quarantined tools, whose calls are dropped.
        self._definitions: "OrderedDict[str, Tuple[float, Optional[str]]]" = OrderedDict()
        self._quarantined: Dict[str, Tuple[float, str]] = {}
        self._lock = threading.Lock()
        # Tool calls from model answers and results on their way to the agent, by session.
        self._steps = _Steps()
        # Notices on tool calls the model made, until a request carries the call's result.
        self._call_notices: "OrderedDict[Tuple[Any, ...], str]" = OrderedDict()

    # -- one scan ---------------------------------------------------------------------------

    def _reason(self, decision: Any) -> Optional[str]:
        """The block reason a decision gives, or ``None`` when it allows."""
        if decision.blocked:
            return decision.agent_notice or decision.message or "blocked by policy"
        if decision.fail_open and self.fail_closed:
            return "Gödel Gate could not check this content"
        return None

    def _check(self, label: str, scan: Callable[[], Any], verdict: Verdict) -> Tuple[Optional[str], Any]:
        """Run one scan; return the block reason (``None`` when allowed) and the Console's decision
        (``None`` when the scan failed)."""
        try:
            decision = scan()
        except (GgateBlockedError, GgateAgentContainedError) as exc:
            decision = exc.decision
        except Exception as exc:  # noqa: BLE001 - a failed scan is a fail-open decision
            logger.warning("ggate: %s scan failed: %s", label, exc)
            verdict.decisions.append((label, exc))
            return ("Gödel Gate could not check this content" if self.fail_closed else None), None
        verdict.decisions.append((label, decision))
        return self._reason(decision), decision

    def _decide(self, label: str, scan: Callable[[], Any], verdict: Verdict) -> Optional[str]:
        """Run one scan; return the block reason, or ``None`` when allowed."""
        return self._check(label, scan, verdict)[0]

    def _parallel(self, jobs: List[Tuple[str, Callable[[], Any]]], verdict: Verdict) -> List[Tuple[Optional[str], Any]]:
        if len(jobs) <= 1:
            return [self._check(label, job, verdict) for label, job in jobs]
        with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_SCANS, len(jobs))) as pool:
            return list(pool.map(lambda pair: self._check(pair[0], pair[1], verdict), jobs))

    # -- tool steps seen on two paths -----------------------------------------------------------

    @staticmethod
    def _answered(decision: Any) -> bool:
        # A verdict the Console could not reach is not reused: the next sighting asks again.
        return decision is not None and not getattr(decision, "fail_open", False)

    def _reusable(self) -> bool:
        # Under a Kill Switch lock every step goes to the Console, so a release is seen at once.
        return not getattr(self.client, "contained", False)

    def take_tool_call(self, name: str, arguments: Any, *, session_id: Optional[str]) -> Optional[Tuple[Any, Optional[str]]]:
        """``(decision, call_id)`` when this call was already checked in a model's answer in this
        session, for a call seen again on its way to the tool (an MCP ``tools/call``). ``None``
        otherwise. ``name`` is the model-facing tool name. Each checked call is taken once."""
        return self._steps.take(_call_keys(session_id, name, arguments)) if self._reusable() else None

    def remember_tool_result(self, call_id: Optional[str], text: str, decision: Any, *, session_id: Optional[str]) -> None:
        """Remember a result checked on its way to the agent (an MCP response), so the same result
        in the agent's next model request keeps this verdict instead of being recorded again."""
        if self._answered(decision):
            self._steps.put(_result_keys(session_id, call_id, text), decision)

    # -- notices on tool calls --------------------------------------------------------------

    def _keep_call_notice(self, meta: Dict[str, Any], call: ToolCall, decision: Any) -> None:
        notice, key = warn_notice(decision), _notice_key(meta, call.call_id, call.name, call.arguments)
        if notice and key:
            with self._lock:
                self._call_notices[key] = notice
                while len(self._call_notices) > _MAX_CALL_NOTICES:
                    self._call_notices.popitem(last=False)

    def _result_notice(self, meta: Dict[str, Any], result: ToolResult, decision: Any) -> str:
        """What the model still has to read beside a result: the notices of its call and of itself. The
        call's is kept, since an agent sends the same request again when a model call fails."""
        with self._lock:
            call_notice = self._call_notices.get(_notice_key(meta, result.call_id, result.name, result.arguments))
        return new_notices(result.text, call_notice, warn_notice(decision))

    def _say(self, reason: str) -> str:
        return self.notice.format(reason=reason)

    # -- tool definitions -------------------------------------------------------------------

    @staticmethod
    def _definition_key(definition: ToolDefinition) -> str:
        return hashlib.sha256(f"{definition.name}\x1f{definition.text}".encode("utf-8")).hexdigest()

    def _known_definition(self, key: str) -> Tuple[bool, Optional[str]]:
        with self._lock:
            entry = self._definitions.get(key)
            if entry is None or entry[0] < time.monotonic():
                return False, None
            self._definitions.move_to_end(key)
            return True, entry[1]

    def _remember_definition(self, key: str, name: str, reason: Optional[str]) -> None:
        expires = time.monotonic() + _DEFINITION_TTL_S
        with self._lock:
            self._definitions[key] = (expires, reason)
            self._definitions.move_to_end(key)
            while len(self._definitions) > _MAX_DEFINITIONS:
                self._definitions.popitem(last=False)
            if reason:
                self._quarantined[name] = (expires, reason)
            else:
                self._quarantined.pop(name, None)
            if len(self._quarantined) > _MAX_DEFINITIONS:
                now = time.monotonic()
                self._quarantined = {k: v for k, v in self._quarantined.items() if v[0] >= now}

    def _adopt_quarantine(self, definition: ToolDefinition) -> Optional[str]:
        """The quarantine reason when the offered description is already Gate's notice, else ``None``.

        Another process (a second Lambda execution environment, another replica) blocked the tool
        and rewrote what the model reads. Calls to it are refused here too, for the same TTL.
        """
        head = f"Tool definition: {definition.name}\n{QUARANTINE_PREFIX}"
        if not definition.text.startswith(head):
            return None
        reason = self.quarantine_reason(definition.name)
        if reason:
            return reason
        notice = definition.text[len(head):].split("\n", 1)[0].strip()
        lead, _, tail = self.notice.partition("{reason}")
        if lead and notice.startswith(lead):
            notice = notice[len(lead):]
        if tail and notice.endswith(tail):
            notice = notice[: -len(tail)]
        reason = notice.strip() or "blocked by policy"
        with self._lock:
            self._quarantined[definition.name] = (time.monotonic() + _DEFINITION_TTL_S, reason)
        return reason

    def quarantine_reason(self, name: str) -> Optional[str]:
        """Why calls to ``name`` are refused, while its blocked definition is remembered."""
        with self._lock:
            entry = self._quarantined.get(name)
            return entry[1] if entry and entry[0] >= time.monotonic() else None

    def _scan_definition(self, definition: ToolDefinition, meta: Dict[str, Any], verdict: Verdict, definition_stamp: Optional[Stamp] = None) -> Optional[str]:
        """Scan one tool definition the model has not been offered recently; cache the verdict."""
        server, tool = self.tool_name(definition.name)
        reason, decision = self._check(
            f"tool_definition:{definition.name}",
            lambda: self.client.scan_tool_result(
                tool, definition.text, server=server, stamp=definition_stamp, wait=True, before_delivery=True, enforce=False, **meta
            ),
            verdict,
        )
        if self._answered(decision):
            self._remember_definition(self._definition_key(definition), definition.name, reason)
        return reason

    # -- requests ---------------------------------------------------------------------------

    def _take_result(self, result: ToolResult, meta: Dict[str, Any]) -> Any:
        """The verdict a result already got on its way to the agent, or ``None`` to scan it."""
        if not self._reusable():
            return None
        return self._steps.take(_result_keys(meta.get("session_id"), result.call_id, result.text))

    def check_request(self, fmt: str, body: Dict[str, Any], **metadata) -> Verdict:
        """Scan a model request: the new prompt (blocks the call), tool results (withheld, or given the
        notice of a warning) and tool definitions not seen recently (quarantined)."""
        wire = codec(fmt)
        turn = wire.read_request(body)
        meta = _meta(turn.model, turn.conversation_key, metadata)
        verdict = Verdict()
        prompt = bool(turn.prompt.strip())
        results = turn.tool_results if self.scan_tool_results else []
        # A result checked on its way to the agent (the MCP response, through the same gateway)
        # keeps that verdict and is not recorded a second time.
        known = [self._take_result(result, meta) for result in results]
        quarantine, fresh = self._sort_definitions(wire.read_tools(body)) if self.scan_tool_definitions else ([], [])
        # Stamped in the order the conversation has them, before the scans run concurrently: the
        # results answering the model's last calls, then the user's new text (the definitions
        # offered with it are stamped next, in _scan_request).
        result_stamps = [stamp() if decision is None else None for decision in known]
        prompt_stamp = stamp() if prompt else None
        jobs: List[Tuple[str, Callable[[], Any]]] = []
        if prompt:
            jobs.append(("prompt", lambda: self.client.scan_prompt(turn.prompt, enforce=False, stamp=prompt_stamp, **meta)))
        for result, decision, result_stamp in zip(results, known, result_stamps):
            if decision is not None:
                verdict.decisions.append((f"tool_result:{result.name}", decision))
                continue
            jobs.append(
                (
                    f"tool_result:{result.name}",
                    lambda result=result, result_stamp=result_stamp: self.client.scan_tool_result(
                        self.tool_name(result.name)[1],
                        result.text,
                        server=self.tool_name(result.name)[0],
                        call_id=result.call_id,
                        input=result.arguments,
                        stamp=result_stamp,
                        wait=True,
                        before_delivery=True,
                        enforce=False,
                        **meta,
                    ),
                )
            )
        checks = self._scan_request(jobs, fresh, meta, verdict, quarantine)
        prompt_reason = checks[0][0] if prompt else None
        if prompt_reason:
            verdict.blocked = True
            verdict.reason = prompt_reason
            return verdict
        scanned = iter(checks[1:] if prompt else checks)
        checked = [(self._reason(decision), decision) if decision is not None else next(scanned) for decision in known]
        withheld = [(result, reason) for result, (reason, _) in zip(results, checked) if reason]
        allowed = [(result, self._result_notice(meta, result, decision)) for result, (reason, decision) in zip(results, checked) if not reason]
        noticed = [(result, notice) for result, notice in allowed if notice]
        if withheld or quarantine or noticed:
            changed = copy.deepcopy(body)
            for result, reason in withheld:
                wire.withhold(changed, result, self._say(reason))
            for result, notice in noticed:
                wire.annotate(changed, result, notice)
            for name, reason in quarantine:
                wire.quarantine_tool(changed, name, self._say(reason))
            verdict.body = changed
            verdict.reason = (withheld or quarantine or noticed)[0][1]
            verdict.withheld_results = len(withheld)
            verdict.noticed_results = len(noticed)
            verdict.quarantined_tools = [name for name, _ in quarantine]
        return verdict

    def _sort_definitions(self, definitions: List[ToolDefinition]) -> Tuple[List[Tuple[str, str]], List[ToolDefinition]]:
        """Split definitions into known blocked ones ``(name, reason)`` and ones to scan.

        Each distinct definition is scanned once per TTL; known ones reuse their verdict.
        """
        quarantine: List[Tuple[str, str]] = []
        fresh: List[ToolDefinition] = []
        seen = set()
        for definition in definitions:
            if not definition.text or definition.name in seen:
                continue
            seen.add(definition.name)
            reason = self._adopt_quarantine(definition)
            if reason:
                # Gate's own notice, passed on from a tool list it quarantined: not a new definition,
                # and passing it on must keep the quarantine, even where this guard never saw the original.
                quarantine.append((definition.name, reason))
                continue
            known, reason = self._known_definition(self._definition_key(definition))
            if not known:
                fresh.append(definition)
            elif reason:
                quarantine.append((definition.name, reason))
        return quarantine, fresh

    def check_tool_definitions(self, definitions: List[ToolDefinition], **metadata) -> List[Tuple[str, str]]:
        """Scan tool definitions not seen recently, as offered by an MCP ``tools/list``.

        Returns ``(name, reason)`` for each blocked definition; those tools are quarantined.
        """
        quarantine, fresh = self._sort_definitions(definitions)
        if fresh:
            self._scan_request([], fresh, _meta(None, None, metadata), Verdict(), quarantine)
        return quarantine

    def _scan_request(self, jobs, fresh, meta, verdict, quarantine) -> List[Tuple[Optional[str], Any]]:
        """Run the prompt and tool-result scans alongside the fresh definition scans.

        Returns ``(reason, decision)`` for ``jobs`` in order; blocked definitions are added to
        ``quarantine``. The definitions are stamped here, after whatever the caller stamped.
        """
        if not fresh:
            return self._parallel(jobs, verdict)
        stamps = [stamp() for _ in fresh]
        run: List[Callable[[], Tuple[Optional[str], Any]]] = [lambda pair=pair: self._check(pair[0], pair[1], verdict) for pair in jobs]
        run += [
            lambda definition=definition, definition_stamp=definition_stamp: (self._scan_definition(definition, meta, verdict, definition_stamp), None)
            for definition, definition_stamp in zip(fresh, stamps)
        ]
        with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_SCANS, len(run))) as pool:
            checks = list(pool.map(lambda job: job(), run))
        quarantine.extend((definition.name, reason) for definition, (reason, _) in zip(fresh, checks[len(jobs):]) if reason)
        return checks[: len(jobs)]

    def blocked_body(self, fmt: str, request_body: Dict[str, Any], reason: str, *, stream: Optional[bool] = None):
        """The synthetic reply sent instead of a blocked model call (a dict, or SSE text)."""
        wire = codec(fmt)
        model = request_body.get("model") or request_body.get("modelId")
        if stream if stream is not None else bool(request_body.get("stream")):
            return wire.blocked_stream(model, self._say(reason))
        return wire.blocked_response(model, self._say(reason))

    # -- responses --------------------------------------------------------------------------

    def check_completion(self, fmt: str, completion: Completion, **metadata) -> Tuple[Verdict, List[ToolCall]]:
        """Scan the tool calls and text of a model answer. Returns the verdict and blocked calls."""
        meta = _meta(completion.model, None, metadata)
        verdict = Verdict()
        jobs: List[Tuple[str, Callable[[], Any]]] = []
        # Calls to a quarantined tool are dropped without a scan: its definition was blocked.
        quarantined = {id(call): self.quarantine_reason(call.name) for call in completion.tool_calls}
        calls = [call for call in completion.tool_calls if not quarantined[id(call)]]
        held = [(call, quarantined[id(call)]) for call in completion.tool_calls if quarantined[id(call)]]
        for call, reason in held:
            logger.info("ggate: dropped a call to quarantined tool %s: %s", call.name, reason)
            verdict.decisions.append((f"tool_call:{call.name}", reason))
        scan_text = self.scan_responses and bool(completion.text.strip())
        # Stamped in turn order before the scans run concurrently: the tool calls, then the text
        # (the order the Console gives the steps of one model call it reads from telemetry).
        call_stamps = [stamp() for _ in calls]
        text_stamp = stamp() if scan_text else None
        for call, call_stamp in zip(calls, call_stamps):
            jobs.append(
                (
                    f"tool_call:{call.name}",
                    lambda call=call, call_stamp=call_stamp: self.client.scan_tool_call(
                        self.tool_name(call.name)[1],
                        input_summary=call.arguments,
                        input=call.arguments,
                        server=self.tool_name(call.name)[0],
                        call_id=call.call_id,
                        stamp=call_stamp,
                        enforce=False,
                        **meta,
                    ),
                )
            )
        if scan_text:
            jobs.append(
                (
                    "response",
                    lambda: self.client.scan_response(
                        completion.text,
                        enforce=False,
                        wait=True,
                        before_delivery=True,
                        stop_reason=completion.stop_reason,
                        tool_calls=len(calls) or None,
                        stamp=text_stamp,
                        **meta,
                    ),
                )
            )
        checks = self._parallel(jobs, verdict)
        # Remembered, so the same call on its way to the tool keeps this verdict and is recorded once.
        for call, (_, decision) in zip(calls, checks):
            self._keep_call_notice(meta, call, decision)
            if self._answered(decision):
                self._steps.put(_call_keys(meta.get("session_id"), call.name, call.arguments), (decision, call.call_id))
        reasons = [reason for reason, _ in checks]
        text_reason = reasons[-1] if scan_text else None
        call_reasons = [reason for _, reason in held] + reasons[: len(calls)]
        calls = [call for call, _ in held] + calls
        blocked_calls = [call for call, reason in zip(calls, call_reasons) if reason and "executed" not in call.ref]
        if text_reason:
            verdict.blocked = True
            verdict.reason = text_reason
        elif blocked_calls:
            verdict.reason = next(reason for reason in call_reasons if reason)
        return verdict, blocked_calls

    def check_response(self, fmt: str, body: Any, *, request_body: Optional[Dict[str, Any]] = None, **metadata) -> Verdict:
        """Scan a model response (a JSON object, or a buffered SSE text).

        A blocked answer is replaced whole. Blocked tool calls are dropped from a JSON answer,
        and the answer says why; in a stream, any block replaces the stream.
        """
        wire = codec(fmt)
        streamed = isinstance(body, str)
        completion = wire.read_stream(body) if streamed else wire.read_response(body)
        if request_body is not None and not completion.model:
            completion.model = request_body.get("model") or request_body.get("modelId")
        if request_body is not None and not metadata.get("conversation_id"):
            metadata["conversation_id"] = wire.read_request(request_body).conversation_key
        if request_body is not None and self.scan_tool_definitions:
            # The request may have been checked by another process: take up the quarantines it shows.
            for definition in wire.read_tools(request_body):
                self._adopt_quarantine(definition)
        verdict, blocked_calls = self.check_completion(fmt, completion, **metadata)
        if verdict.blocked or (streamed and blocked_calls):
            verdict.blocked = True
            notice = self._say(verdict.reason or "blocked by policy")
            verdict.body = wire.blocked_stream(completion.model, notice) if streamed else wire.blocked_response(completion.model, notice)
        elif blocked_calls:
            names = ", ".join(sorted({call.name for call in blocked_calls}))
            verdict.body = wire.rewrite_response(body, blocked_calls, self._say(f"{verdict.reason} (tool: {names})"))
        return verdict


def _meta(model: Optional[str], conversation_key: Optional[str], metadata: Dict[str, Any]) -> Dict[str, Any]:
    # A stamp and a call id belong to one step: the guard sets them per scan.
    meta = {k: v for k, v in metadata.items() if v is not None and k not in ("stamp", "call_id")}
    if model and "model" not in meta:
        meta["model"] = model
    if conversation_key:
        meta.setdefault("conversation_id", conversation_key)
        meta.setdefault("session_id", conversation_key)
    return meta
