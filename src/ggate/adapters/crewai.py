"""CrewAI adapter.

CrewAI 1.x enforces through its execution hooks (`crewai.hooks`): a global `before_llm_call` hook
sees every model call's messages (plus the crew/task files from `kickoff(input_files=...)`) before it
runs, and raising `HookAborted` stops the call and reaches the caller. Tool calls get the same through
`before_tool_call`; answers and tool results are recorded from the `after_*` hooks. `after_tool_call`
also adds the Console's notice about a package or a download to the result the model reads.

Older CrewAI releases have no hooks; there the adapter falls back to event listeners, which observe
but cannot reliably stop a call (CrewAI dispatches sync handlers on a thread pool).
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any

from ._common import called_model, extract_attachments_from_value, latest_user_message, scoped_metadata, textify
from ..core.client import get_client
from ..core.notice import append_text, new_notices, warn_notice
from ..exceptions import GgateBlockedError

try:  # CrewAI moved its event API from crewai.utilities.events to crewai.events in 1.x.
    from crewai.events import BaseEventListener
except Exception:
    try:
        from crewai.utilities.events.base_event_listener import BaseEventListener
    except Exception:
        class BaseEventListener:  # type: ignore
            def __init__(self, *args, **kwargs):
                pass

_REGISTERED: dict = {}
_MAX_CALL_NOTICES = 4096


def _messages_text(messages: Any) -> str:
    return textify(latest_user_message(list(messages or [])))


def _task_files(context: Any) -> list:
    crew, task = getattr(context, "crew", None), getattr(context, "task", None)
    if crew is None or task is None:
        return []
    try:
        from crewai.utilities.file_store import get_all_files

        files = get_all_files(crew.id, task.id) or {}
    except Exception:
        return []
    return extract_attachments_from_value(list(files.values()))


def _llm_model(llm: Any) -> Any:
    """An agent's `llm`: CrewAI's LLM object, or the bare model name it also accepts."""
    return llm if isinstance(llm, str) else getattr(llm, "model", None)


def _event_model(event: Any) -> Any:
    agent = getattr(event, "agent", None) or getattr(getattr(event, "task", None), "agent", None)
    return _llm_model(getattr(agent, "llm", None))


class GgateCrewAIHooks:
    """Execution hooks that scan every model and tool call."""

    def __init__(self, *, sdk_client=None, framework: str = "crewai", **metadata):
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = {"framework": framework, **metadata}
        # Notices on calls that are running, by the identity of the call's input: CrewAI gives the hooks
        # before and after a call the same dict. Holding the dict keeps its id from being used again.
        self._call_notices: "OrderedDict[int, tuple]" = OrderedDict()

    def _abort(self, error: GgateBlockedError):
        from crewai.hooks import HookAborted

        raise HookAborted(str(error), source="ggate") from error

    def before_llm_call(self, context: Any):
        messages = getattr(context, "messages", None)
        latest = latest_user_message(list(messages or []))
        attachments = extract_attachments_from_value(latest) + _task_files(context)
        meta = {**scoped_metadata(self.metadata), **called_model(_llm_model, getattr(context, "llm", None))}
        try:
            if latest is not None or attachments:  # otherwise a later step of the same turn
                self.sdk.scan_prompt(_messages_text(messages), attachments=attachments, enforce=self.sdk.config.mode == "sync", **meta)
        except GgateBlockedError as error:
            self._abort(error)
        return None

    def after_llm_call(self, context: Any):
        response = getattr(context, "response", None)
        if response:
            meta = {**scoped_metadata(self.metadata), **called_model(_llm_model, getattr(context, "llm", None))}
            try:
                self.sdk.scan_response(textify(response), enforce=self.sdk.config.mode == "sync", **meta)
            except GgateBlockedError as error:
                self._abort(error)
        return None

    def _keep_notice(self, tool_input: Any, notice: Any) -> None:
        if notice and isinstance(tool_input, dict):
            self._call_notices[id(tool_input)] = (tool_input, notice)
            if len(self._call_notices) > _MAX_CALL_NOTICES:
                self._call_notices.popitem(last=False)

    def before_tool_call(self, context: Any):
        tool_input = getattr(context, "tool_input", None)
        self._call_notices.pop(id(tool_input), None)
        try:
            decision = self.sdk.scan_tool_call(getattr(context, "tool_name", "tool"), input_summary=textify(tool_input), input=tool_input,
                                               enforce=self.sdk.config.mode == "sync", **self.metadata)
        except GgateBlockedError as error:
            # CrewAI tells the model that a hook blocked the call, without the reason, and then runs the
            # hooks after the call on that text.
            self._keep_notice(tool_input, error.decision.agent_notice)
            self._abort(error)
        self._keep_notice(tool_input, warn_notice(decision))
        return None

    def after_tool_call(self, context: Any):
        """Scan the result, and return it with the notices the model has to read, when there are any."""
        result = getattr(context, "tool_result", None)
        tool_input = getattr(context, "tool_input", None)
        _, call_notice = self._call_notices.pop(id(tool_input), (None, None))
        decision = None
        if result:
            # Waited for in sync mode, for the notice on what an install brought in.
            decision = self.sdk.scan_tool_result(
                getattr(context, "tool_name", "tool"), textify(result), input=tool_input, wait=self.sdk.config.mode == "sync", **self.metadata
            )
        if getattr(getattr(context, "tool", None), "result_as_answer", False):
            return None  # the task's answer, which goes to the application and not to a model
        text = str(result or "")
        notice = new_notices(text, call_notice, warn_notice(decision))
        return append_text(text, notice) if notice else None


def _register_hooks(hooks: GgateCrewAIHooks) -> bool:
    try:
        from crewai import hooks as crewai_hooks
    except Exception:
        return False
    # Register once per process; a second instrument() call replaces the client used.
    if _REGISTERED.get("hooks"):
        _REGISTERED["hooks"].sdk, _REGISTERED["hooks"].metadata = hooks.sdk, hooks.metadata
        return True
    crewai_hooks.register_before_llm_call_hook(hooks.before_llm_call)
    crewai_hooks.register_after_llm_call_hook(hooks.after_llm_call)
    crewai_hooks.register_before_tool_call_hook(hooks.before_tool_call)
    crewai_hooks.register_after_tool_call_hook(hooks.after_tool_call)
    _REGISTERED["hooks"] = hooks
    return True


class GgateCrewAIListener(BaseEventListener):
    """Fallback for CrewAI releases without execution hooks: scans task/agent/tool events."""

    def __init__(self, *, sdk_client=None, framework: str = "crewai", **metadata):
        super().__init__()
        self.sdk = sdk_client or get_client()
        self.framework = framework
        self.metadata = metadata

    def setup_listeners(self, crewai_event_bus):
        try:
            try:
                from crewai.events import (
                    AgentExecutionCompletedEvent,
                    AgentExecutionStartedEvent,
                    TaskCompletedEvent,
                    TaskStartedEvent,
                    ToolUsageFinishedEvent,
                    ToolUsageStartedEvent,
                )
            except Exception:
                from crewai.utilities.events import (  # type: ignore
                    AgentExecutionCompletedEvent,
                    AgentExecutionStartedEvent,
                    TaskCompletedEvent,
                    TaskStartedEvent,
                    ToolUsageFinishedEvent,
                    ToolUsageStartedEvent,
                )
        except Exception:
            return

        @crewai_event_bus.on(AgentExecutionStartedEvent)
        @crewai_event_bus.on(TaskStartedEvent)
        def on_start(source, event):
            self.handle_event(event, phase="start")

        @crewai_event_bus.on(AgentExecutionCompletedEvent)
        @crewai_event_bus.on(TaskCompletedEvent)
        def on_end(source, event):
            self.handle_event(event, phase="end")

        @crewai_event_bus.on(ToolUsageStartedEvent)
        def on_tool_start(source, event):
            self.handle_tool_event(event, started=True)

        @crewai_event_bus.on(ToolUsageFinishedEvent)
        def on_tool_end(source, event):
            self.handle_tool_event(event, started=False)

    def handle_event(self, event: Any, *, phase: str) -> None:
        text = textify(event)
        if not text:
            return
        metadata = {"framework": self.framework, **self.metadata, **called_model(_event_model, event)}
        if phase == "start":
            attachments = extract_attachments_from_value(event)
            self.sdk.scan_prompt(text, attachments=attachments, enforce=self.sdk.config.mode == "sync", **metadata)
        else:
            self.sdk.scan_response(text, **metadata)

    def handle_tool_event(self, event: Any, *, started: bool) -> None:
        tool = getattr(event, "tool_name", None) or getattr(event, "name", None) or "tool"
        metadata = {"framework": self.framework, **self.metadata}
        if started:
            self.sdk.scan_tool_call(tool, input_summary=textify(event), input=getattr(event, "tool_args", None), enforce=self.sdk.config.mode == "sync", **metadata)
        else:
            self.sdk.scan_tool_result(
                tool, textify(event), input=getattr(event, "tool_args", None), enforce=self.sdk.config.mode == "sync", **metadata
            )


def instrument(*, sdk_client=None, **metadata):
    hooks = GgateCrewAIHooks(sdk_client=sdk_client or get_client(), **metadata)
    if _register_hooks(hooks):
        return hooks
    return GgateCrewAIListener(sdk_client=sdk_client or get_client(), **metadata)
