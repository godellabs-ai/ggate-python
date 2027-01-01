"""LangChain and LangGraph callback adapter."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Iterable, List

from ._common import (
    extract_attachments_from_value,
    latest_user_message,
    strip_prompt_echo,
    template_user_text,
    textify,
)
import json

from ..core.client import get_client
from ..core.event import current_session_id

try:
    from langchain_core.callbacks import BaseCallbackHandler
except Exception:
    class BaseCallbackHandler:  # type: ignore
        pass

_MAX_TRACKED_RUNS = 10000


def langchain_callback(*, framework: str = "langchain", sdk_client=None, **metadata):
    return GgateCallbackHandler(framework=framework, sdk_client=sdk_client or get_client(), metadata=metadata)


class GgateCallbackHandler(BaseCallbackHandler):
    # LangChain logs and ignores exceptions from callback handlers unless `raise_error` is set, which
    # turned every block into a logged warning while the model call went ahead.
    raise_error = True

    def __init__(self, *, framework: str = "langchain", sdk_client=None, metadata=None):
        super().__init__()
        self.framework = framework
        self.sdk = sdk_client or get_client()
        self.metadata = metadata or {}
        # LangChain passes run metadata to start callbacks only, so what a run started with is kept
        # here for its end callback and for the runs nested inside it.
        self._runs: "OrderedDict[str, dict]" = OrderedDict()

    @property
    def _enforce(self) -> bool:
        return self.sdk.config.mode == "sync"

    def on_chain_start(self, serialized, inputs, **kwargs):
        self._track(kwargs)

    def on_chain_end(self, outputs, **kwargs):
        self._forget(kwargs)

    def on_chain_error(self, error, **kwargs):
        self._forget(kwargs)

    def on_llm_start(self, serialized, prompts, **kwargs):
        raw = "\n".join(str(p) for p in prompts or [])
        meta = self._meta(kwargs)
        run = self._runs[str(kwargs.get("run_id") or "")]
        run["prompt"] = raw
        meta.update(_remember_model(run, kwargs))
        attachments = extract_attachments_from_value(kwargs.get("invocation_params"))
        self.sdk.scan_prompt(
            template_user_text(raw), attachments=attachments, enforce=self._enforce, framework=self.framework, **meta
        )

    def on_chat_model_start(self, serialized, messages, **kwargs):
        meta = self._meta(kwargs)
        meta.update(_remember_model(self._runs[str(kwargs.get("run_id") or "")], kwargs))
        for batch in messages or []:
            latest = latest_user_message(batch)
            if latest is None:
                continue  # a later step of this turn: tool results were scanned by on_tool_end
            self.sdk.scan_prompt(
                textify(latest),
                attachments=extract_attachments_from_value(latest),
                enforce=self._enforce,
                framework=self.framework,
                **meta,
            )

    def on_llm_end(self, response, **kwargs):
        meta = self._meta(kwargs)
        run = self._forget(kwargs)
        model = run.get("model") or _model_name(getattr(response, "llm_output", None))
        if model:
            meta["model"] = model
        text = strip_prompt_echo(_llm_result_to_text(response), run.get("prompt"))
        if text:
            self.sdk.scan_response(text, enforce=self._enforce, framework=self.framework, **meta)

    def on_llm_error(self, error, **kwargs):
        self._forget(kwargs)

    def on_tool_start(self, serialized, input_str, **kwargs):
        tool = _name(serialized) or kwargs.get("name") or "tool"
        meta = self._meta(kwargs)
        run = self._runs[str(kwargs.get("run_id") or "")]
        run["tool"] = tool
        # The parsed arguments when LangChain passes them, else the raw input: sent with the result too.
        run["input"] = kwargs.get("inputs") or input_str
        self.sdk.scan_tool_call(tool, input_summary=input_str, input=run["input"], enforce=self._enforce, framework=self.framework, **meta)

    def on_tool_end(self, output, **kwargs):
        meta = self._meta(kwargs)
        run = self._forget(kwargs)
        tool = kwargs.get("name") or run.get("tool") or "tool"
        self.sdk.scan_tool_result(
            tool, textify(output) or str(output), input=run.get("input"), enforce=self._enforce, framework=self.framework, **meta
        )

    def on_retriever_start(self, serialized, query, **kwargs):
        self._track(kwargs)

    def on_retriever_end(self, documents, **kwargs):
        meta = self._meta(kwargs)
        self._forget(kwargs)
        for document in documents or []:
            text = getattr(document, "page_content", None)
            if text is None and isinstance(document, dict):
                text = document.get("page_content", document.get("pageContent"))
            output = str(text) if text is not None else textify(document)
            document_metadata = document.get("metadata") if isinstance(document, dict) else getattr(document, "metadata", None)
            if document_metadata is not None:
                output += "\nMetadata:\n" + json.dumps(document_metadata, default=str)
            self.sdk.scan_tool_result("retriever", output,
                enforce=self._enforce, before_delivery=self._enforce, framework=self.framework, **meta)

    def on_retriever_error(self, error, **kwargs):
        self._forget(kwargs)

    def on_tool_error(self, error, **kwargs):
        self._forget(kwargs)

    def _track(self, kwargs) -> str:
        """Record a run and return its session.

        The app's conversation id wins: LangChain run metadata (`session_id`, or LangGraph's
        `thread_id`), the session an enclosing run is in, ggate.session(), then the handler's own
        metadata. Only without any of those does the outermost run become the session, which keeps
        every event of one invocation together.
        """
        run_id, parent_id = str(kwargs.get("run_id") or ""), str(kwargs.get("parent_run_id") or "")
        run_metadata = kwargs.get("metadata") or {}
        known = self._runs.get(run_id) or self._runs.get(parent_id) or {}
        session_id = (
            run_metadata.get("session_id")
            or run_metadata.get("thread_id")
            or known.get("session_id")
            or current_session_id()
            or self.metadata.get("session_id")
            or parent_id
            or run_id
        )
        record = self._runs.setdefault(run_id, {})
        record["session_id"] = str(session_id) if session_id else None
        for field in ("agent_id", "agent_type"):
            record[field] = run_metadata.get(field) or known.get(field) or self.metadata.get(field)
        self._runs.move_to_end(run_id)
        while len(self._runs) > _MAX_TRACKED_RUNS:
            self._runs.popitem(last=False)
        return record["session_id"]

    def _forget(self, kwargs) -> dict:
        return self._runs.pop(str(kwargs.get("run_id") or ""), {})

    def _meta(self, kwargs):
        metadata = dict(self.metadata)
        metadata.update(
            {
                "session_id": self._track(kwargs),
                "request_id": str(kwargs.get("run_id") or "") or metadata.get("request_id"),
                "source_detail": {"langchain": _json_safe(kwargs.get("metadata"))}
                if kwargs.get("metadata")
                else metadata.get("source_detail"),
            }
        )
        run = self._runs.get(str(kwargs.get("run_id") or ""), {})
        metadata.update({key: run[key] for key in ("agent_id", "agent_type") if run.get(key)})
        return {k: v for k, v in metadata.items() if v}


def _messages_to_text(messages: Iterable[Any]) -> str:
    parts: List[str] = []
    for batch in messages or []:
        latest = latest_user_message(batch if isinstance(batch, (list, tuple)) else [batch])
        text = textify(latest)
        if text:
            parts.append(text)
    return "\n".join(parts)


def _llm_result_to_text(response: Any) -> str:
    generations = getattr(response, "generations", None)
    if generations:
        parts = []
        for generation_list in generations:
            for generation in generation_list:
                text = getattr(generation, "text", None)
                if not text and getattr(generation, "message", None) is not None:
                    text = textify(getattr(generation.message, "content", None))
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(response) if response is not None else ""


def _model_name(params: Any) -> str | None:
    """The model in a call's parameters, under whichever name its provider's integration uses."""
    if not isinstance(params, dict):
        return None
    for key in ("model", "model_name", "model_id", "modelId"):
        if isinstance(params.get(key), str) and params[key]:
            return params[key]
    return None


def _remember_model(run: dict, kwargs) -> dict:
    """The model a call goes to, as event metadata. The end callback is not told, so the run keeps it.

    `ls_model_name` is the name every LangChain chat model reports about itself. A tool call or its
    result is not the model's, so those events go without one, as in the OpenAI adapter.
    """
    named = (kwargs.get("metadata") or {}).get("ls_model_name")
    model = named if isinstance(named, str) and named else _model_name(kwargs.get("invocation_params"))
    if not model:
        return {}
    run["model"] = model
    return {"model": model}


def _name(serialized):
    if isinstance(serialized, dict):
        return serialized.get("name") or serialized.get("id")
    return getattr(serialized, "name", None)


def _json_safe(value):
    try:
        import json

        json.dumps(value)
        return value
    except Exception:
        return str(value)
