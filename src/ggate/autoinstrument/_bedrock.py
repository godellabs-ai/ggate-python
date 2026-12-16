"""Hook for Amazon Bedrock Runtime calls made through botocore (boto3, Strands, LangChain AWS)."""

from __future__ import annotations

import io
import json
import logging
from typing import Any, Dict, List, Optional

from ..integrations import llm
from . import _runtime

logger = logging.getLogger("ggate.autoinstrument")

_OPERATIONS = {"Converse", "ConverseStream", "InvokeModel", "InvokeModelWithResponseStream"}
_PROVIDER = "aws-bedrock"


def patch(module) -> None:
    base = module.BaseClient
    if getattr(base._make_api_call, "_ggate", False):
        return
    original = base._make_api_call

    def _make_api_call(self, operation_name, api_params):
        try:
            service = self.meta.service_model.service_name
        except AttributeError:
            service = None
        if service != "bedrock-runtime" or operation_name not in _OPERATIONS or _runtime.reentrant():
            return original(self, operation_name, api_params)
        return _call(original, self, operation_name, api_params)

    _make_api_call._ggate = True
    base._make_api_call = _make_api_call


def _call(original, client, operation, params):
    guard = _runtime.guard()
    meta = _runtime.metadata(_PROVIDER)
    if operation in ("Converse", "ConverseStream"):
        return _converse(original, client, operation, params, guard, meta)
    return _invoke(original, client, operation, params, guard, meta)


# -- Converse ----------------------------------------------------------------------------------


def _converse(original, client, operation, params, guard, meta):
    with _runtime.scanning():
        verdict = guard.check_request("bedrock.converse", params, **meta)
    if verdict.blocked:
        notice = guard._say(verdict.reason)
        if operation == "ConverseStream":
            return {"stream": _Replay(_notice_events(notice)), "ResponseMetadata": {"HTTPStatusCode": 200}}
        return {**guard.blocked_body("bedrock.converse", params, verdict.reason, stream=False), "ResponseMetadata": {"HTTPStatusCode": 200}}
    if verdict.changed:
        params = verdict.body
    conversation = llm.codec("bedrock.converse").read_request(params).conversation_key
    meta = {**meta, "model": params.get("modelId")}
    if conversation:
        meta.setdefault("conversation_id", conversation)
        meta.setdefault("session_id", conversation)
    response = original(client, operation, params)
    if operation == "Converse":
        with _runtime.scanning():
            checked = guard.check_response("bedrock.converse", response, **meta)
        if checked.changed:
            body = dict(checked.body)
            body["ResponseMetadata"] = response.get("ResponseMetadata")
            return body
        return response
    events = list(response["stream"])
    completion = _assemble(events)
    with _runtime.scanning():
        checked, blocked_calls = guard.check_completion("bedrock.converse", completion, **meta)
    if checked.blocked or blocked_calls:
        reason = checked.reason or "blocked by policy"
        if blocked_calls and not checked.blocked:
            names = ", ".join(sorted({call.name for call in blocked_calls}))
            reason = f"{reason} (tool: {names})"
            events = _without_tool_uses(events, {call.ref[1] for call in blocked_calls}, guard._say(reason))
        else:
            events = _notice_events(guard._say(reason))
    return {**response, "stream": _Replay(events)}


def _assemble(events: List[Dict[str, Any]]) -> llm.Completion:
    completion = llm.Completion()
    blocks: Dict[int, Dict[str, Any]] = {}
    for event in events:
        if "contentBlockStart" in event:
            start = event["contentBlockStart"]
            use = (start.get("start") or {}).get("toolUse")
            if use:
                blocks[start.get("contentBlockIndex", len(blocks))] = {"tool": use, "input": ""}
        elif "contentBlockDelta" in event:
            delta = event["contentBlockDelta"]
            index = delta.get("contentBlockIndex", 0)
            body = delta.get("delta") or {}
            if "text" in body:
                blocks.setdefault(index, {"text": ""})
                blocks[index]["text"] = blocks[index].get("text", "") + body["text"]
            elif "toolUse" in body:
                blocks.setdefault(index, {"tool": {}, "input": ""})
                blocks[index]["input"] += body["toolUse"].get("input") or ""
        elif "messageStop" in event:
            completion.stop_reason = event["messageStop"].get("stopReason")
    texts = []
    for index, block in sorted(blocks.items()):
        if "tool" in block:
            tool = block["tool"]
            completion.tool_calls.append(llm.ToolCall(tool.get("toolUseId"), tool.get("name") or "tool", block["input"] or "{}", ("content", index)))
        elif block.get("text"):
            texts.append(block["text"])
    completion.text = "\n".join(texts)
    return completion


def _notice_events(notice: str) -> List[Dict[str, Any]]:
    return [
        {"messageStart": {"role": "assistant"}},
        {"contentBlockDelta": {"delta": {"text": notice}, "contentBlockIndex": 0}},
        {"contentBlockStop": {"contentBlockIndex": 0}},
        {"messageStop": {"stopReason": "end_turn"}},
        {"metadata": {"usage": {"inputTokens": 0, "outputTokens": 0, "totalTokens": 0}, "metrics": {"latencyMs": 0}}},
    ]


def _without_tool_uses(events, drop, notice):
    """The stream minus the blocked tool-use blocks, with a text block saying why."""
    kept: List[Dict[str, Any]] = []
    remaining_tools = False
    top = -1
    for event in events:
        key = next(iter(event), None)
        body = event.get(key) or {}
        index = body.get("contentBlockIndex") if isinstance(body, dict) else None
        if index is not None:
            top = max(top, index)
            if index in drop:
                continue
            if key == "contentBlockStart" and (body.get("start") or {}).get("toolUse"):
                remaining_tools = True
        if key == "messageStop":
            notice_index = top + 1
            kept.append({"contentBlockDelta": {"delta": {"text": notice}, "contentBlockIndex": notice_index}})
            kept.append({"contentBlockStop": {"contentBlockIndex": notice_index}})
            if not remaining_tools:
                event = {"messageStop": {**body, "stopReason": "end_turn"}}
        kept.append(event)
    return kept


class _Replay:
    """Iterates buffered stream events; stands in for botocore's EventStream."""

    def __init__(self, events):
        self._events = list(events)

    def __iter__(self):
        return iter(self._events)

    def close(self):
        pass


# -- InvokeModel -------------------------------------------------------------------------------


def _body_format(body: Any) -> Optional[str]:
    if not isinstance(body, dict):
        return None
    if "anthropic_version" in body:
        return "anthropic.messages"
    messages = body.get("messages")
    if isinstance(messages, list) and messages and isinstance(messages[0].get("content"), list):
        first = messages[0]["content"][0] if messages[0]["content"] else {}
        if isinstance(first, dict) and "type" not in first:
            return "bedrock.converse"  # Amazon Nova uses Converse-shaped bodies
        return "anthropic.messages"
    return None


def _invoke(original, client, operation, params, guard, meta):
    raw = params.get("body")
    try:
        body = json.loads(raw.read() if hasattr(raw, "read") else raw) if raw is not None else None
    except (TypeError, ValueError):
        body = None
    fmt = _body_format(body)
    if fmt is None:
        return original(client, operation, params)
    params = {**params, "body": json.dumps(body)}
    meta = {**meta, "model": params.get("modelId")}
    with _runtime.scanning():
        verdict = guard.check_request(fmt, body, **meta)
    if verdict.blocked:
        if operation == "InvokeModelWithResponseStream":
            raise _runtime.blocked_error(guard._say(verdict.reason))
        reply = guard.blocked_body(fmt, body, verdict.reason, stream=False)
        return _invoke_response(reply, {"ResponseMetadata": {"HTTPStatusCode": 200}, "contentType": "application/json"})
    if verdict.changed:
        body = verdict.body
        params["body"] = json.dumps(body)
    response = original(client, operation, params)
    if operation == "InvokeModelWithResponseStream":
        return response  # The request was checked; streamed InvokeModel answers are not.
    data = response["body"].read()
    try:
        answer = json.loads(data)
    except ValueError:
        return _invoke_response(data, response)
    with _runtime.scanning():
        checked = guard.check_response(fmt, answer, request_body=body, **meta)
    return _invoke_response(checked.body if checked.changed else data, response)


def _invoke_response(value, response):
    from botocore.response import StreamingBody

    data = value if isinstance(value, (bytes, bytearray)) else json.dumps(value).encode()
    out = dict(response)
    out["body"] = StreamingBody(io.BytesIO(data), len(data))
    return out
