"""Shared state of the auto-instrumentation hooks: one client, one guard, request metadata."""

from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from ..exceptions import GgateBlockedError
from ..integrations import llm

logger = logging.getLogger("ggate.autoinstrument")

_lock = threading.Lock()
_guard: Optional[llm.ModelGuard] = None
_local = threading.local()


def guard() -> llm.ModelGuard:
    """The process guard, built on first use so interpreter start stays fast."""
    global _guard
    if _guard is None:
        with _lock:
            if _guard is None:
                from ..core.client import Client
                from ..core.config import Config

                values: Dict[str, Any] = {
                    "agent_name": os.environ.get("GGATE_AGENT_NAME") or _platform_agent_name(),
                    "team": os.environ.get("GGATE_TEAM") or "Unassigned",
                    "mode": "sync",
                    "labels": {"integration": "auto-instrument", "detected_framework": detect_framework()},
                }
                _guard = llm.ModelGuard(
                    Client(Config.from_values(**values)),
                    fail_closed=os.environ.get("GGATE_FAIL_CLOSED", "").lower() in {"1", "true", "yes", "on"},
                    scan_responses=os.environ.get("GGATE_SCAN_RESPONSES", "true").lower() not in {"0", "false", "no", "off"},
                )
    return _guard


def _platform_agent_name() -> str:
    for variable in ("AGENT_NAME", "FOUNDRY_AGENT_NAME", "AWS_BEDROCK_AGENTCORE_RUNTIME_NAME", "AWS_LAMBDA_FUNCTION_NAME", "OTEL_SERVICE_NAME"):
        if os.environ.get(variable):
            return os.environ[variable]
    main = sys.argv[0] if sys.argv and sys.argv[0] not in ("", "-c", "-m") else "python-agent"
    return Path(main).resolve().parent.name if Path(main).name in ("main.py", "app.py", "__main__.py") else Path(main).stem


def detect_framework() -> str:
    for module, name in (
        ("strands", "strands"),
        ("langgraph", "langgraph"),
        ("langchain_core", "langchain"),
        ("agent_framework", "microsoft-agent-framework"),
        ("agents", "openai-agents"),
        ("crewai", "crewai"),
        ("autogen_agentchat", "autogen"),
        ("semantic_kernel", "semantic-kernel"),
        ("llama_index", "llamaindex"),
    ):
        if module in sys.modules:
            return name
    return "none"


def metadata(provider: str) -> Dict[str, Any]:
    meta: Dict[str, Any] = {"framework": os.environ.get("GGATE_FRAMEWORK") or "auto-instrument", "provider": provider}
    session, user = _platform_request_context()
    if session:
        meta["session_id"] = session
    if user:
        meta["user"] = user
    return meta


def _platform_request_context():
    """Session and caller of the platform request being served, where the platform says."""
    context = sys.modules.get("bedrock_agentcore.runtime.context")
    if context is not None:
        try:
            ctx = context.BedrockAgentCoreContext
            session = ctx.get_session_id() if hasattr(ctx, "get_session_id") else None
            headers = ctx.get_request_headers() if hasattr(ctx, "get_request_headers") else None
            user = None
            if headers:
                for key, value in headers.items():
                    if key.lower() in ("x-amzn-bedrock-agentcore-runtime-user-id", "x-ggate-user"):
                        user = value
            return session, user
        except Exception:  # noqa: BLE001
            pass
    return None, None


def blocked_error(reason: str) -> GgateBlockedError:
    from ..core.decision import Decision

    return GgateBlockedError(Decision(verdict="block", message=reason))


def reentrant() -> bool:
    """True while a Gate scan is running on this thread (the Console client is not a model call,
    but this guards against a future transport that is)."""
    return getattr(_local, "active", False)


class scanning:
    def __enter__(self):
        _local.active = True

    def __exit__(self, *exc):
        _local.active = False
