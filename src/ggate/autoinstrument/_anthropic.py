"""Hooks for the Anthropic Python SDK (``Anthropic``, ``AnthropicBedrock``, ``AnthropicVertex``)."""

from __future__ import annotations

from ._clients import Hook


def _construct(kind, value):
    from anthropic._models import construct_type

    if kind == "response":
        from anthropic.types import Message as target
    else:
        from anthropic.types import RawMessageStreamEvent as target
    return construct_type(type_=target, value=value)


def patch(module) -> None:
    hook = Hook("anthropic.messages", _construct)
    module.Messages.create = hook.wrap(module.Messages.create)
    module.AsyncMessages.create = hook.wrap_async(module.AsyncMessages.create)
