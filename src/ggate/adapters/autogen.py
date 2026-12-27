"""AutoGen/AG2 adapter that wraps public agent run methods."""

from __future__ import annotations

from typing import Any

from ._common import called_model, extract_attachments_from_value, latest_user_message, scoped_metadata, sync_around, textify, wrap_method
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

    def before(args, kwargs, fw):
        prompt = kwargs.get("task") or kwargs.get("message") or (args[0] if args else None)
        if isinstance(prompt, (list, tuple)):
            prompt = [part for part in prompt if isinstance(part, str)] or latest_user_message(prompt)
        attachments = extract_attachments_from_value(kwargs)
        attachments.extend(extract_attachments_from_value(args))
        called = called_model(_called_models, agent, args, kwargs)
        sdk.scan_prompt(textify(prompt), attachments=attachments, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **called})
        return called

    def after(result, fw, called):
        text = _task_result_to_text(result)
        if text:
            model = called or called_model(_answering_models, agent, result)
            sdk.scan_response(text, enforce=sdk.config.mode == "sync", framework=fw, **{**scoped_metadata(metadata), **model})

    # AutoGen AgentChat: run/run_stream. AG2 0.x: initiate_chat. AG2 1.x: ask/run.
    for method in ("run", "run_stream", "a_run", "a_run_stream", "initiate_chat", "ask", "a_ask"):
        wrap_method(agent, method, sync_around(before, after, framework))
    return agent


def _called_models(agent, args, kwargs):
    """The models a run can reach. AG2 names one for a single turn (`config`), or a second agent to chat with."""
    if kwargs.get("config") is not None:
        return kwargs["config"].model
    recipient = kwargs.get("recipient") or (args[0] if args else None)
    return _models(agent) + (_models(recipient) if hasattr(recipient, "llm_config") else [])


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
    messages = _messages(result)
    if messages:
        return textify(getattr(_final_message(messages), "content", None))
    summary = getattr(result, "summary", None)  # AG2 ChatResult
    return textify(summary if summary is not None else result)
