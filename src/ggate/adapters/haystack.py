"""Haystack adapter that wraps Pipeline/Agent run boundaries."""

from __future__ import annotations

from ._common import called_model, extract_attachments_from_value, latest_assistant_text, latest_user_message, scoped_metadata, sync_around, textify, wrap_method
from ..core.client import get_client


def instrument(*, pipeline=None, agent=None, sdk_client=None, framework: str = "haystack", **metadata):
    target = pipeline or agent
    if target is None:
        return HaystackMonitor(sdk_client=sdk_client, framework=framework, **metadata)
    return wrap_target(target, sdk_client=sdk_client, framework=framework, **metadata)


class HaystackMonitor:
    def __init__(self, *, sdk_client=None, framework: str = "haystack", **metadata):
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = metadata

    def wrap(self, target):
        return wrap_target(target, sdk_client=self.sdk, framework=self.framework, **self.metadata)


def wrap_target(target, *, sdk_client=None, framework: str = "haystack", **metadata):
    sdk = sdk_client or get_client()

    def before(args, kwargs, fw):
        payload = kwargs.get("data") or kwargs.get("messages") or kwargs.get("user_prompt") or (args[0] if args else None)
        attachments = extract_attachments_from_value(kwargs) + extract_attachments_from_value(args)
        called = called_model(_models, target)
        sdk.scan_prompt(_request_text(payload), attachments=attachments, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **called})
        return called

    def after(result, fw, called):
        text = _answer_text(result)
        if text:
            model = called or called_model(_answering_models, result)
            sdk.scan_response(text, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **model})

    for method in ("run", "run_async", "run_async_generator"):
        wrap_method(target, method, sync_around(before, after, framework))
    return target


def _models(target) -> list:
    """The model of every generator the target runs: an Agent has one, a pipeline any number."""
    if hasattr(target, "walk"):  # a pipeline; its embedders and rankers have a `model` too, but do not answer
        outputs = target.outputs(include_components_with_connected_outputs=True)
        answering = [component for name, component in target.walk() if {"replies", "last_message"} & set(outputs.get(name, ()))]
        return [model for component in answering for model in _models(component)]
    if hasattr(target, "chat_generators"):  # FallbackChatGenerator
        return [model for generator in target.chat_generators for model in _models(generator)]
    for inner in ("chat_generator", "pipeline"):  # an Agent, a SuperComponent
        if hasattr(target, inner):
            return _models(getattr(target, inner))
    return [getattr(target, "model", None)]


def _answering_models(result) -> list:
    """The model each answer says it came from."""
    if isinstance(result, (list, tuple)):
        return [model for item in result for model in _answering_models(item)]
    if not isinstance(result, dict):  # a ChatMessage
        return [result.meta.get("model")]
    if result.get("last_message") is not None:
        return _answering_models(result["last_message"])
    if "replies" in result:
        return _answering_models(result["replies"])
    return [model for value in result.values() if isinstance(value, dict) for model in _answering_models(value)]


def _request_text(payload) -> str:
    if isinstance(payload, (list, tuple)):
        return textify(latest_user_message(payload))
    if isinstance(payload, dict):  # pipeline data: {component: {input: value}}
        parts = []
        for value in payload.values():
            found = value.get("messages") if isinstance(value, dict) else None
            parts.append(_request_text(found) if found else textify(value))
        return "\n".join(part for part in parts if part)
    return textify(payload)


def _answer_text(result) -> str:
    """The answer of an Agent ({"messages": [...], "last_message": ...}) or pipeline ({"llm": {"replies": [...]}})."""
    if isinstance(result, (list, tuple)):
        return "".join(textify(getattr(chunk, "content", chunk)) for chunk in result)
    if isinstance(result, dict):
        last = result.get("last_message")
        if last is not None:
            return textify(last)
        if isinstance(result.get("messages"), (list, tuple)):
            return latest_assistant_text(result["messages"])
        if "replies" in result:
            return textify(result["replies"])
        return "\n".join(part for part in (_answer_text(value) for value in result.values() if isinstance(value, dict)) if part)
    return textify(result)
