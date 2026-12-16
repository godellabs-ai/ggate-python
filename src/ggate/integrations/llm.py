"""Gate checks on model traffic, read from the wire formats agents send to model providers.

An agent's model request already carries everything the four scan boundaries need: the newest
user text, the tool results the agent is about to hand back to the model, and (in the model's
reply) the tool calls it wants to make and the text it will show. Reading those from the request
and response bodies lets Gate enforce on an agent without touching its source: an AgentCore
Gateway interceptor sees the bodies on the wire, and :mod:`ggate.autoinstrument` sees them inside
the model client.

Only content after the last assistant turn is scanned on a request. Frameworks resend the whole
conversation on every model call, so older turns were scanned when they were new.

Supported formats:

``openai.chat``         OpenAI and Azure OpenAI Chat Completions (``/v1/chat/completions``)
``openai.responses``    OpenAI Responses (``/v1/responses``), including Foundry
``anthropic.messages``  Anthropic Messages (``/v1/messages``) and Bedrock InvokeModel bodies for Claude
``bedrock.converse``    Amazon Bedrock Converse and ConverseStream
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ..exceptions import GgateAgentContainedError, GgateBlockedError

logger = logging.getLogger("ggate.integrations")

FORMATS = ("openai.chat", "openai.responses", "anthropic.messages", "bedrock.converse")

#: Text shown in place of withheld or blocked content. ``{reason}`` is the Console's message.
DEFAULT_NOTICE = "Blocked by Gödel Gate: {reason}"
_MAX_PARALLEL_SCANS = 8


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
                    ToolResult(call_id, names.get(call_id or "", "function"), _text_of(message.get("content")), ("messages", index))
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
        first_user = ""
        for item in items:
            if item.get("type") == "function_call" and item.get("call_id"):
                names[item["call_id"]] = item.get("name") or "function"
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
                turn.tool_results.append(ToolResult(call_id, names.get(call_id or "", "function"), _text_of(item.get("output")), ("input", index)))
            elif kind == "mcp_call_output" or kind.endswith("_call_output"):
                turn.tool_results.append(ToolResult(item.get("call_id"), kind[: -len("_output")], _text_of(item.get("output")), ("input", index)))
        turn.prompt = "\n\n".join(reversed([p for p in prompts if p]))
        turn.tool_results.reverse()
        return turn

    def withhold(self, body, result, notice):
        _, index = result.ref
        body["input"][index]["output"] = notice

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
        first_user = ""
        for message in messages:
            content = message.get("content")
            if message.get("role") == "user" and not first_user:
                first_user = _text_of([b for b in content if b.get("type") == "text"] if isinstance(content, list) else content)
            if isinstance(content, list):
                for block in content:
                    if block.get("type") == "tool_use" and block.get("id"):
                        names[block["id"]] = block.get("name") or "tool"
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
                        ToolResult(call_id, names.get(call_id or "", "tool"), _text_of(block.get("content")), ("messages", index, position))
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
        first_user = ""
        for message in messages:
            for block in message.get("content") or []:
                if "toolUse" in block and block["toolUse"].get("toolUseId"):
                    names[block["toolUse"]["toolUseId"]] = block["toolUse"].get("name") or "tool"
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
                        ToolResult(call_id, names.get(call_id or "", "tool"), _text_of(result.get("content")), ("messages", index, position))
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
    #: Why, from the Console, when anything was blocked or withheld.
    reason: Optional[str] = None
    #: The body to forward instead of the original: withheld tool results or dropped tool calls.
    body: Optional[Dict[str, Any]] = None
    #: Event decisions, for logging and tests.
    decisions: List[Tuple[str, Any]] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return self.body is not None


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
        tool_name: Optional[Callable[[str], Tuple[Optional[str], str]]] = None,
    ):
        self.client = client
        #: Maps a model-facing tool name to ``(server, tool)``, e.g. AgentCore's ``target___tool``.
        self.tool_name = tool_name or (lambda name: (None, name))
        self.fail_closed = fail_closed
        self.notice = notice
        self.scan_tool_results = scan_tool_results
        self.scan_responses = scan_responses

    # -- one scan ---------------------------------------------------------------------------

    def _decide(self, label: str, scan: Callable[[], Any], verdict: Verdict) -> Optional[str]:
        """Run one scan; return the block reason, or ``None`` when allowed."""
        try:
            decision = scan()
        except (GgateBlockedError, GgateAgentContainedError) as exc:
            decision = exc.decision
        except Exception as exc:  # noqa: BLE001 - a failed scan is a fail-open decision
            logger.warning("ggate: %s scan failed: %s", label, exc)
            verdict.decisions.append((label, exc))
            return "Gödel Gate could not check this content" if self.fail_closed else None
        verdict.decisions.append((label, decision))
        if decision.blocked:
            return decision.message or "blocked by policy"
        if decision.fail_open and self.fail_closed:
            return "Gödel Gate could not check this content"
        return None

    def _parallel(self, jobs: List[Tuple[str, Callable[[], Any]]], verdict: Verdict) -> List[Optional[str]]:
        if len(jobs) <= 1:
            return [self._decide(label, job, verdict) for label, job in jobs]
        with ThreadPoolExecutor(max_workers=min(_MAX_PARALLEL_SCANS, len(jobs))) as pool:
            return list(pool.map(lambda pair: self._decide(pair[0], pair[1], verdict), jobs))

    def _say(self, reason: str) -> str:
        return self.notice.format(reason=reason)

    # -- requests ---------------------------------------------------------------------------

    def check_request(self, fmt: str, body: Dict[str, Any], **metadata) -> Verdict:
        """Scan a model request: the new prompt (blocks the call) and tool results (withheld)."""
        wire = codec(fmt)
        turn = wire.read_request(body)
        meta = _meta(turn.model, turn.conversation_key, metadata)
        verdict = Verdict()
        jobs: List[Tuple[str, Callable[[], Any]]] = []
        if turn.prompt.strip():
            jobs.append(("prompt", lambda: self.client.scan_prompt(turn.prompt, enforce=False, **meta)))
        results = turn.tool_results if self.scan_tool_results else []
        for result in results:
            jobs.append(
                (
                    f"tool_result:{result.name}",
                    lambda result=result: self.client.scan_tool_result(
                        self.tool_name(result.name)[1],
                        result.text,
                        server=self.tool_name(result.name)[0],
                        wait=True,
                        before_delivery=True,
                        enforce=False,
                        **meta,
                    ),
                )
            )
        reasons = self._parallel(jobs, verdict)
        prompt_reason = reasons[0] if turn.prompt.strip() else None
        if prompt_reason:
            verdict.blocked = True
            verdict.reason = prompt_reason
            return verdict
        withheld = [(result, reason) for result, reason in zip(results, reasons[-len(results):] if results else []) if reason]
        if withheld:
            changed = copy.deepcopy(body)
            for result, reason in withheld:
                wire.withhold(changed, result, self._say(reason))
            verdict.body = changed
            verdict.reason = withheld[0][1]
        return verdict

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
        calls = list(completion.tool_calls)
        for call in calls:
            jobs.append(
                (
                    f"tool_call:{call.name}",
                    lambda call=call: self.client.scan_tool_call(
                        self.tool_name(call.name)[1],
                        input_summary=call.arguments,
                        server=self.tool_name(call.name)[0],
                        enforce=False,
                        **meta,
                    ),
                )
            )
        scan_text = self.scan_responses and bool(completion.text.strip())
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
                        **meta,
                    ),
                )
            )
        reasons = self._parallel(jobs, verdict)
        text_reason = reasons[-1] if scan_text else None
        call_reasons = reasons[: len(calls)]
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
    meta = {k: v for k, v in metadata.items() if v is not None}
    if model and "model" not in meta:
        meta["model"] = model
    if conversation_key:
        meta.setdefault("conversation_id", conversation_key)
        meta.setdefault("session_id", conversation_key)
    return meta
