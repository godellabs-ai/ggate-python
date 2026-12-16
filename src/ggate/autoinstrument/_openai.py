"""Hooks for the OpenAI Python SDK (``OpenAI``, ``AzureOpenAI`` and their async clients)."""

from __future__ import annotations

from ._clients import Hook


def _constructor(response_type_path: str, event_type_path: str):
    def construct(kind, value):
        from openai._models import construct_type  # lenient, as the SDK builds its own responses

        if kind == "response":
            module, name = response_type_path.rsplit(".", 1)
        else:
            module, name = event_type_path.rsplit(".", 1)
        target = getattr(__import__(module, fromlist=[name]), name)
        return construct_type(type_=target, value=value)

    return construct


def patch_chat(module) -> None:
    hook = Hook("openai.chat", _constructor("openai.types.chat.ChatCompletion", "openai.types.chat.ChatCompletionChunk"))
    module.Completions.create = hook.wrap(module.Completions.create)
    module.AsyncCompletions.create = hook.wrap_async(module.AsyncCompletions.create)


def patch_responses(module) -> None:
    hook = Hook("openai.responses", _constructor("openai.types.responses.Response", "openai.types.responses.ResponseStreamEvent"))
    module.Responses.create = hook.wrap(module.Responses.create)
    module.AsyncResponses.create = hook.wrap_async(module.AsyncResponses.create)
