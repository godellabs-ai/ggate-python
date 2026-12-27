"""AutoGen/AG2 adapter that wraps public agent run methods."""

from __future__ import annotations

import asyncio
import inspect
from functools import wraps
from importlib import import_module
from types import SimpleNamespace
from typing import Any

from ._common import called_model, extract_attachments_from_value, first_text, latest_user_message, scoped_metadata, sync_around, textify, wrap_method
from ..core.client import get_client


def instrument(*, agent=None, team=None, sdk_client=None, framework: str = "autogen", **metadata):
    target = agent or team
    if target is None:
        return AutoGenMonitor(sdk_client=sdk_client, framework=framework, **metadata)
    return wrap_agent(target, sdk_client=sdk_client, framework=framework, **metadata)


class AutoGenMonitor:
    def __init__(self, *, sdk_client=None, framework: str = "autogen", **metadata):
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = metadata

    def wrap_agent(self, agent):
        return wrap_agent(agent, sdk_client=self.sdk, framework=self.framework, **self.metadata)


def wrap_agent(agent, *, sdk_client=None, framework: str = "autogen", **metadata):
    sdk = sdk_client or get_client()

    def scan_prompt(text, attachments, fw, called):
        sdk.scan_prompt(text, attachments=attachments, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **called})

    def before(args, kwargs, fw):
        prompt = kwargs.get("task") or kwargs.get("message") or (args[0] if args else None)
        if isinstance(prompt, (list, tuple)):
            prompt = [part for part in prompt if isinstance(part, str)] or latest_user_message(prompt)
        attachments = extract_attachments_from_value(kwargs)
        attachments.extend(extract_attachments_from_value(args))
        called = called_model(_called_models, agent, args, kwargs)
        scan_prompt(textify(prompt), attachments, fw, called)
        return called

    def after(result, fw, called):
        if hasattr(type(result), "events") and hasattr(result, "process"):  # AG2 0.x `run` and `a_run`
            _at_last_event(result, lambda event: after(event.content, fw, called))
            return
        text = _task_result_to_text(result)
        if text:
            model = called or called_model(_answering_models, agent, result)
            sdk.scan_response(text, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **model})

    if hasattr(agent, "insert_middleware"):  # AG2 1.x
        if not getattr(agent, "_ggate_wrapped", False):
            agent.insert_middleware(_turn_middleware(agent, scan_prompt, after, framework))
            agent._ggate_wrapped = True
        return agent
    around = sync_around(before, after, framework)
    if hasattr(agent, "run_executor"):  # AG2 0.x
        _record_runs_once(agent, around)
    # AutoGen AgentChat: run/run_stream. AG2 0.x: initiate_chat/run. AG2 1.x previews: ask.
    for method in ("run", "run_stream", "a_run", "a_run_stream", "initiate_chat", "a_initiate_chat", "ask", "a_ask"):
        wrap_method(agent, method, around)
    return agent


# ---- AG2 1.x -------------------------------------------------------------------------------------


def _turn_middleware(agent, scan_prompt, after, framework: str):
    """Scans around every turn of an AG2 1.x agent.

    `run` returns before its turn starts, and `reply.ask` continues a conversation without calling
    the agent, so its methods do not show every turn. A block fails the turn: `ask` or `result()` raises it.
    """
    # The same agent is `ag2.Agent` in 1.x and `autogen.beta.Agent` in the last 0.x releases.
    package = next(cls.__module__ for cls in type(agent).__mro__ if "insert_middleware" in vars(cls)).rpartition(".")[0]

    def model(context):
        # Before AG2 1.3, this stays the first turn's config when `reply.ask` names another; `autogen.beta` has none.
        return context.dependencies[import_module(f"{package}.utils").MODEL_CONFIG_CONTEXT_DEPENDENCY_KEY].model

    def before(event, context):
        called = called_model(model, context)
        parts = getattr(event, "parts", None)  # a resumed turn can start from tool results instead
        text, attachments = _parts_text(parts), extract_attachments_from_value(parts)
        if text or attachments:
            scan_prompt(text, attachments, framework, called)
        return called

    class ScanTurn(import_module(f"{package}.middleware").BaseMiddleware):
        async def on_turn(self, call_next, event, context):
            called = await asyncio.to_thread(before, event, context)
            response = await call_next(event, context)
            await asyncio.to_thread(after, SimpleNamespace(response=response), framework, called)
            return response

    return ScanTurn


def _parts_text(parts) -> str:
    """The text and data among the parts of a request. Its files have bytes, a URL or an id instead."""
    values = (getattr(part, "content", getattr(part, "data", None)) for part in parts or ())
    return first_text(value for value in values if not isinstance(value, bytes))


# ---- AG2 0.x -------------------------------------------------------------------------------------


def _at_last_event(response, callback) -> None:
    """Calls back with the last event of a run, which holds the answer, once the app has read them all.

    `run` and `a_run` return a response before the chat has started. `process()` reads `events` too.
    """

    def read(events):
        event = None
        for event in events:
            yield event
        if event is not None:
            callback(event)

    async def read_async(events):
        event = None
        async for event in events:
            yield event
        if event is not None:
            await asyncio.to_thread(callback, event)

    run_type = type(response)

    def recorded(self):
        events = run_type.events.fget(self)
        return read_async(events) if inspect.isasyncgen(events) else read(events)

    response.__class__ = type(run_type.__name__, (run_type,), {"events": property(recorded)})


_OF_A_RUN = "_ggate_of_a_run"


def _record_runs_once(agent, around) -> None:
    """Wraps `run` and `initiate_chat` so that the chat inside a run is not recorded as well.

    `run` chats from a thread of its own, where `sync_around` cannot see that the run is recorded. It
    hands its extra keywords on to the chat, but not when it chats with an executor that it makes itself.
    """
    chats_with_executor = []

    def mark(run):
        takes_keywords = any(parameter.kind is parameter.VAR_KEYWORD for parameter in inspect.signature(run).parameters.values())

        @wraps(run)
        def marked(*args, **kwargs):
            if _recipient(args, kwargs) is None:
                chats_with_executor.extend([True] if kwargs.get("msg_to") == "user" else [])
            elif takes_keywords:
                kwargs[_OF_A_RUN] = True
            return run(*args, **kwargs)

        return around(marked)

    def record_unmarked(chat):
        recorded = around(chat)

        @wraps(chat)
        def wrapped(*args, **kwargs):
            of_a_run = kwargs.pop(_OF_A_RUN, False)
            recipient = _recipient(args, kwargs)
            if chats_with_executor and recipient is not None and recipient is agent.run_executor:
                of_a_run = chats_with_executor.pop()
            return (chat if of_a_run else recorded)(*args, **kwargs)

        return wrapped

    wrap_method(agent, "run", mark)
    wrap_method(agent, "initiate_chat", record_unmarked)


def _recipient(args, kwargs):
    """The agent that a chat is with."""
    recipient = kwargs.get("recipient") or (args[0] if args else None)
    return recipient if hasattr(recipient, "llm_config") else None


# ---- models and answers --------------------------------------------------------------------------


def _called_models(agent, args, kwargs):
    """The models a run can reach. AG2 names one for a single turn (`config`), or a second agent to chat with."""
    if kwargs.get("config") is not None:
        return kwargs["config"].model
    recipient = _recipient(args, kwargs)
    return _models(agent) + (_models(recipient) if recipient is not None else [])


def _models(agent) -> list:
    """The model of an agent, or of every agent in a team. One that calls no model, as a user proxy, adds none."""
    models = [model for member in _members(agent) for model in _models(member)]
    if getattr(agent, "_model_client", None) is not None:  # AutoGen AgentChat
        models.append(_client_model(agent._model_client))
    if getattr(agent, "llm_config", None):  # AutoGen 0.2, AG2 0.x
        config = agent.llm_config
        models += [_get(entry, "model") for entry in _get(config, "config_list") or [config]]
    if getattr(agent, "config", None) is not None:  # AG2 1.x
        models.append(agent.config.model)
    if isinstance(getattr(agent, "model", None), str):  # AutoGen's OpenAIAgent
        models.append(agent.model)
    return models


def _members(agent) -> list:
    """The agents of an AutoGen team or an AG2 group chat."""
    return list(getattr(agent, "_participants", None) or getattr(getattr(agent, "groupchat", None), "agents", None) or ())


def _client_model(client) -> Any:
    """The model an AutoGen model client was created for; the clients have no public name for it."""
    if hasattr(client, "_create_args"):  # OpenAI, Azure, Anthropic, Ollama
        return client._create_args.get("model")
    if hasattr(client, "_sk_client"):  # a Semantic Kernel service
        return client._sk_client.ai_model_id
    return _client_model(client.client) if hasattr(client, "client") else None  # ChatCompletionCache


def _answering_models(agent, result) -> Any:
    """The model behind the answer, when the run could reach several: a team's answer names its author."""
    response = getattr(result, "response", None)  # AG2 1.x
    if response is not None:
        return getattr(response, "model", None)
    return _author_models(agent, getattr(_final_message(_messages(result)), "source", None))


def _author_models(agent, author) -> list:
    for member in _members(agent):
        models = _models(member) if getattr(member, "name", None) == author else _author_models(member, author)
        if models:
            return models
    if author and author == getattr(agent, "_group_chat_manager_name", None):  # MagenticOne answers itself
        return [_client_model(agent._model_client)]
    return []


def _get(value, key) -> Any:
    return value.get(key) if isinstance(value, dict) else getattr(value, key, None)


def _messages(result: Any) -> Any:
    """The messages of a run. A TaskResult's messages begin with the user's task."""
    if isinstance(result, (list, tuple)):  # run_stream: messages, then the TaskResult
        result = next((item for item in reversed(result) if hasattr(item, "messages")), result)
    messages = getattr(result, "messages", None)
    return result if messages is None and isinstance(result, (list, tuple)) else messages


def _final_message(messages: Any) -> Any:
    """The last message with any text that is not the user's."""
    for message in reversed(list(messages or ())):
        if str(getattr(message, "source", "")) != "user" and textify(getattr(message, "content", None)):
            return message
    return None


def _task_result_to_text(result: Any) -> str:
    """The agents' final answer."""
    response = getattr(result, "response", None)  # AG2 1.x, where the reply's own `content` is a method
    if hasattr(response, "content"):
        return textify(response.content)
    messages = _messages(result)
    if messages:
        return textify(getattr(_final_message(messages), "content", None))
    summary = getattr(result, "summary", None)  # AG2 ChatResult
    return textify(summary if summary is not None else result)
