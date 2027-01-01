"""Semantic Kernel filter adapter."""

from __future__ import annotations

import inspect
from contextlib import aclosing, closing
from typing import Any, Awaitable, Callable

from ._common import called_model, textify
from ..core.client import get_client
from ..core.notice import append_text, new_notices, warn_notice


def instrument(*, kernel=None, sdk_client=None, framework: str = "semantic-kernel", **metadata):
    monitor = SemanticKernelMonitor(sdk_client=sdk_client, framework=framework, **metadata)
    if kernel is not None:
        monitor.register(kernel)
    return monitor


class SemanticKernelMonitor:
    def __init__(self, *, sdk_client=None, framework: str = "semantic-kernel", **metadata):
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = metadata

    def register(self, kernel):
        try:
            from semantic_kernel.filters import FilterTypes

            kernel.add_filter(FilterTypes.PROMPT_RENDERING, self.prompt_render_filter)
            kernel.add_filter(FilterTypes.FUNCTION_INVOCATION, self.function_invocation_filter)
        except Exception:
            # Older or JS-style objects can still attach these callables manually.
            pass
        return kernel

    # Semantic Kernel results must be its own FunctionResult objects, so a block is raised as
    # GgateBlockedError (the kernel wraps it in KernelInvokeException) instead of writing a string
    # into the context, which failed validation and broke every invocation.
    async def prompt_render_filter(self, context, next: Callable[[object], Awaitable[None]]) -> None:
        # The prompt exists only after rendering: render first, then scan what will be sent.
        await next(context)
        prompt = getattr(context, "rendered_prompt", None) or getattr(context, "prompt", None)
        # Images and files travel in the arguments (a ChatHistory with ImageContent/BinaryContent).
        from ._common import extract_attachments_from_value
        arguments = getattr(context, "arguments", None)
        attachments = extract_attachments_from_value(dict(arguments) if arguments is not None else None)
        if prompt or attachments:
            from ._common import strip_inline_media
            await self.sdk.scan_prompt_async(strip_inline_media(textify(prompt)), attachments=attachments, enforce=self.sdk.config.mode == "sync",
                                             framework=self.framework, **{**self.metadata, **called_model(_selected_model, context)})

    async def function_invocation_filter(self, context, next: Callable[[object], Awaitable[None]]) -> None:
        function = getattr(context, "function", None)
        name = getattr(function, "name", None) or "function"
        # A prompt function is the model call itself (scanned by the render filter); only plugin
        # functions the model chose to call are tool calls.
        is_prompt = "Prompt" in type(function).__name__
        args = dict(getattr(context, "arguments", None) or {})
        call = None
        if not is_prompt:
            call = await self.sdk.scan_tool_call_async(name, input_summary=textify(args), input=args, enforce=self.sdk.config.mode == "sync",
                                                       framework=self.framework, **self.metadata)
        await next(context)
        result = getattr(context, "result", None)
        value = getattr(result, "value", result)

        async def scan(text, completion):
            if is_prompt:
                called = called_model(_selected_model, context) or called_model(_answering_model, completion)
                return await self.sdk.scan_response_async(text, enforce=self.sdk.config.mode == "sync", framework=self.framework, **{**self.metadata, **called})
            return await self.sdk.scan_tool_result_async(name, text, input=args, enforce=self.sdk.config.mode == "sync", framework=self.framework, **self.metadata)

        if inspect.isasyncgen(value) or inspect.isgenerator(value):  # invoke_stream, invoke_prompt_stream
            result.value = _scan_at_end(value, scan)
            return
        scanned = await scan(textify(value), value) if value is not None else None
        # Only text can take the notice: the application may read any other value by its type.
        if not is_prompt and hasattr(result, "value") and (value is None or isinstance(value, str)):
            notice = new_notices(value or "", warn_notice(call), warn_notice(scanned))
            if notice:
                result.value = append_text(value, notice)


async def _scan_at_end(stream, scan):
    """Passes a streamed result through unchanged and scans its whole text when it ends.

    The chunks have already reached the app by then, so a block stops what follows but cannot recall
    them. A stream the app leaves early is closed with it, and not scanned.
    """
    chunks = []
    async with aclosing(stream if inspect.isasyncgen(stream) else _as_async(stream)) as items:
        async for chunk in items:
            chunks.append(chunk)
            yield chunk
    text = _streamed_text(chunks)
    if text:
        await scan(text, chunks[0])


async def _as_async(generator):
    with closing(generator):
        for item in generator:
            yield item


def _streamed_text(chunks) -> str:
    """The text of a stream. A model's chunk is a list with a piece of each answer it was asked for."""
    answers: dict[Any, str] = {}
    for chunk in chunks:
        for piece in chunk if isinstance(chunk, list) else [chunk]:
            index = getattr(piece, "choice_index", 0)
            answers[index] = answers.get(index, "") + textify(piece)
    return "\n".join(text for text in answers.values() if text)


def _selected_model(context):
    """The model of the service the kernel picks for this prompt function, which the filters are not told."""
    from semantic_kernel.services.ai_service_selector import AIServiceSelector

    kernel = context.kernel
    if type(kernel.ai_service_selector) is not AIServiceSelector:
        return None  # an app's own selector may count or rotate, so it is not asked a second time
    service, settings = kernel.select_ai_service(function=context.function, arguments=context.arguments)
    return getattr(settings, "ai_model_id", None) or service.ai_model_id


def _answering_model(value):
    """The model a completion says it came from."""
    return getattr(value[0] if isinstance(value, (list, tuple)) else value, "ai_model_id", None)
