"""Hooks for HTTP model SDKs whose ``create`` methods take the request body as keyword arguments
(OpenAI, Azure OpenAI and Anthropic). One implementation, parameterized per wire format."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
from typing import Any, Callable, Dict, List, Optional

from ..integrations import llm
from . import _runtime

logger = logging.getLogger("ggate.autoinstrument")

#: The keyword argument that holds the conversation, per wire format.
_HISTORY = {"openai.chat": "messages", "openai.responses": "input", "anthropic.messages": "messages"}
_RAW_HEADERS = ("X-Stainless-Raw-Response", "x-stainless-raw-response")


def _plain(value: Any) -> Any:
    """A JSON copy of request arguments that may hold SDK model objects."""

    def default(obj):
        for attr in ("model_dump", "dict", "to_dict"):
            if hasattr(obj, attr):
                try:
                    return getattr(obj, attr)()
                except TypeError:
                    continue
        if isinstance(obj, (set, tuple)):
            return list(obj)
        return str(obj)

    return json.loads(json.dumps(value, default=default))


def _is_raw(kwargs: Dict[str, Any]) -> bool:
    headers = kwargs.get("extra_headers") or {}
    return any(name in headers for name in _RAW_HEADERS)


def _provider(resource) -> str:
    client = getattr(resource, "_client", None)
    url = str(getattr(client, "base_url", "") or "").lower()
    if "openai.azure.com" in url or "cognitiveservices.azure.com" in url:
        return "azure-openai"
    if "services.ai.azure.com" in url or ".azure." in url:
        return "azure-foundry"
    if "bedrock-agentcore" in url:
        return "aws-bedrock-agentcore"
    if "bedrock" in url:
        return "aws-bedrock"
    if "anthropic" in url:
        return "anthropic"
    return "openai"


class _Replay:
    """Buffered stream events, iterable the way the SDK's own stream objects are."""

    def __init__(self, items: List[Any], original: Any = None):
        self._items = list(items)
        self._position = 0
        self._original = original

    def __iter__(self):
        return self

    def __next__(self):
        if self._position >= len(self._items):
            raise StopIteration
        item = self._items[self._position]
        self._position += 1
        return item

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return self.__next__()
        except StopIteration:
            raise StopAsyncIteration from None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.close()

    def close(self):
        self._position = len(self._items)

    async def aclose(self):
        self.close()

    def __getattr__(self, name):
        if self._original is None:
            raise AttributeError(name)
        return getattr(self._original, name)


class _Raw:
    """Stands in for the SDK's raw-response wrapper (``with_raw_response.create``) after a check.

    ``parse()`` returns the checked answer; everything else (``headers``, ``http_response``,
    ``status_code``, ...) is the original's. A blocked call has no original: it answers with
    the block notice and empty headers.
    """

    def __init__(self, original: Any, parsed: Any):
        self._original = original
        self._parsed = parsed

    def parse(self, *args, **kwargs):
        if (args or kwargs) and self._original is not None:
            return self._original.parse(*args, **kwargs)
        return self._parsed

    @property
    def headers(self):
        return getattr(self._original, "headers", None) or {}

    def __getattr__(self, name):
        if self._original is None:
            raise AttributeError(name)
        return getattr(self._original, name)


class Hook:
    """Wraps ``create`` for one wire format.

    ``construct(kind, value)`` turns a dict into the SDK's object: ``kind`` is ``"response"`` for a
    whole answer or ``"event"`` for one stream event.
    """

    def __init__(self, fmt: str, construct: Callable[[str, Dict[str, Any]], Any]):
        self.fmt = fmt
        self.construct = construct
        self.codec = llm.codec(fmt)

    # -- request -----------------------------------------------------------------------------

    def _check_request(self, resource, kwargs):
        guard = _runtime.guard()
        meta = _runtime.metadata(_provider(resource))
        body = _plain({k: v for k, v in kwargs.items() if not k.startswith("extra_") and k != "timeout"})
        with _runtime.scanning():
            verdict = guard.check_request(self.fmt, body, **meta)
        conversation = self.codec.read_request(body).conversation_key
        if conversation:
            meta.setdefault("conversation_id", conversation)
            meta.setdefault("session_id", conversation)
        return guard, meta, body, verdict

    def _blocked(self, guard, body, verdict, raw):
        reply = guard.blocked_body(self.fmt, body, verdict.reason)
        if isinstance(reply, str):
            answer = _Replay([self.construct("event", json.loads(data)) for _, data in llm._sse_events(reply) if data.strip() != "[DONE]"])
        else:
            answer = self.construct("response", reply)
        return _Raw(None, answer) if raw else answer

    def _forward_kwargs(self, kwargs, body, verdict):
        if not verdict.changed:
            return kwargs
        key = _HISTORY[self.fmt]
        if not isinstance(kwargs.get(key), (list, tuple)):
            return kwargs
        # Only what changed is replaced: the JSON copy of an SDK's message object spells out its unset
        # fields as null, which providers reject.
        history = [original if new == old else new for original, old, new in zip(kwargs[key], body[key], verdict.body[key])]
        return {**kwargs, key: history}

    # -- response ----------------------------------------------------------------------------

    def _check_object(self, guard, meta, body, result):
        if not hasattr(result, "model_dump"):
            return result
        answer = result.model_dump(mode="json")
        with _runtime.scanning():
            checked = guard.check_response(self.fmt, answer, request_body=body, **meta)
        return self.construct("response", checked.body) if checked.changed else result

    def _check_events(self, guard, meta, body, events, original):
        sse = "".join(
            "data: " + json.dumps(event.model_dump(mode="json") if hasattr(event, "model_dump") else event) + "\n\n" for event in events
        )
        with _runtime.scanning():
            checked = guard.check_response(self.fmt, sse, request_body=body, **meta)
        if checked.changed:
            events = [self.construct("event", json.loads(data)) for _, data in llm._sse_events(checked.body) if data.strip() != "[DONE]"]
        return _Replay(events, original)

    # -- wrappers ----------------------------------------------------------------------------

    def wrap(self, original):
        if getattr(original, "_ggate", False):
            return original

        @functools.wraps(original)
        def create(resource, *args, **kwargs):
            if args or _runtime.reentrant():
                return original(resource, *args, **kwargs)
            raw = _is_raw(kwargs)
            guard, meta, body, verdict = self._check_request(resource, kwargs)
            if verdict.blocked:
                return self._blocked(guard, body, verdict, raw)
            result = original(resource, **self._forward_kwargs(kwargs, body, verdict))
            if raw:
                answer = result.parse()
                if kwargs.get("stream"):
                    return _Raw(result, self._check_events(guard, meta, body, list(answer), answer))
                return _Raw(result, self._check_object(guard, meta, body, answer))
            if kwargs.get("stream"):
                return self._check_events(guard, meta, body, list(result), result)
            return self._check_object(guard, meta, body, result)

        create._ggate = True
        return create

    def wrap_async(self, original):
        if getattr(original, "_ggate", False):
            return original

        @functools.wraps(original)
        async def create(resource, *args, **kwargs):
            if args or _runtime.reentrant():
                return await original(resource, *args, **kwargs)
            raw = _is_raw(kwargs)
            guard, meta, body, verdict = await asyncio.to_thread(self._check_request, resource, kwargs)
            if verdict.blocked:
                return self._blocked(guard, body, verdict, raw)
            result = await original(resource, **self._forward_kwargs(kwargs, body, verdict))
            if raw:
                answer = result.parse()
                if kwargs.get("stream"):
                    events = [event async for event in answer]
                    return _Raw(result, await asyncio.to_thread(self._check_events, guard, meta, body, events, answer))
                return _Raw(result, await asyncio.to_thread(self._check_object, guard, meta, body, answer))
            if kwargs.get("stream"):
                events = [event async for event in result]
                return await asyncio.to_thread(self._check_events, guard, meta, body, events, result)
            return await asyncio.to_thread(self._check_object, guard, meta, body, result)

        create._ggate = True
        return create
