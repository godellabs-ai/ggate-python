"""Gate runtime controls for an unmodified Python agent, switched on from its deployment.

Run the agent under the launcher::

    ggate-instrument python main.py

or, where the platform fixes the command line, install ``ggate`` beside the agent and set
``GGATE_AUTO_INSTRUMENT=true``: a ``.pth`` file installs the hooks in any interpreter whose
site-packages holds ggate, and under ``opentelemetry-instrument`` (AgentCore Runtime's
observability entry point) ggate's OpenTelemetry instrumentor does. Either way the
agent's source is unchanged: at interpreter start Gate hooks the model clients the agent already
uses and checks every model call with :class:`ggate.integrations.llm.ModelGuard`:

* Amazon Bedrock Runtime through boto3: ``converse``, ``converse_stream``, ``invoke_model``
  (Anthropic and Nova bodies) and the request side of ``invoke_model_with_response_stream``
* OpenAI and Azure OpenAI: ``chat.completions.create`` and ``responses.create``, sync and async,
  streamed or not
* Anthropic: ``messages.create``, sync and async, streamed or not

Agent frameworks built on those clients (Strands, LangGraph/LangChain, Microsoft Agent Framework,
the OpenAI Agents SDK, CrewAI, ...) are covered without framework-specific code. A blocked prompt
gets a normal model reply that says why; a blocked tool result is withheld from the model; blocked
tool calls are removed from the model's answer before the framework can run them; a blocked answer
is replaced. Streams are buffered so the answer can be checked before the agent sees it.

Environment: the usual SDK settings (``GGATE_CONSOLE_URL``, ``GGATE_API_KEY`` or
``GGATE_API_KEY_FILE``, ``GGATE_AGENT_NAME``, ``GGATE_TEAM``), plus

``GGATE_AUTO_INSTRUMENT``   ``true`` turns the hooks on at interpreter start
``GGATE_FRAMEWORK``         framework label shown in the Console (default ``auto-instrument``)
``GGATE_FAIL_CLOSED``       ``true`` blocks content the Console could not evaluate
``GGATE_INSTRUMENT``        comma list limiting the hooks: ``bedrock``, ``openai``, ``anthropic``
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import logging
import os
import sys
import threading
from typing import Callable, Dict, List, Optional

logger = logging.getLogger("ggate.autoinstrument")

_TRUE = {"1", "true", "yes", "on"}
_installed = False
_install_lock = threading.Lock()
_patched: set = set()

#: Module name -> patch function. Applied when the module is (or already was) imported.
_TARGETS: Dict[str, Callable[[object], None]] = {}


def enabled_from_env() -> bool:
    return os.environ.get("GGATE_AUTO_INSTRUMENT", "").strip().lower() in _TRUE


def install_from_env() -> None:
    """Entry point of the ``.pth`` hook and the launcher: install when switched on."""
    if enabled_from_env():
        try:
            install()
        except Exception:  # noqa: BLE001 - never stop the host interpreter from starting
            logger.exception("ggate: auto-instrumentation failed to start")


def install(hooks: Optional[List[str]] = None) -> None:
    """Hook the model clients now and as they are imported. Safe to call more than once."""
    global _installed
    with _install_lock:
        if _installed:
            return
        _installed = True
        wanted = {h.strip() for h in (hooks or os.environ.get("GGATE_INSTRUMENT", "bedrock,openai,anthropic").split(",")) if h.strip()}
        from . import _anthropic, _bedrock, _openai

        if "bedrock" in wanted:
            _TARGETS["botocore.client"] = _bedrock.patch
        if "openai" in wanted:
            _TARGETS["openai.resources.chat.completions"] = _openai.patch_chat
            _TARGETS["openai.resources.responses"] = _openai.patch_responses
        if "anthropic" in wanted:
            _TARGETS["anthropic.resources.messages"] = _anthropic.patch
        for name in list(_TARGETS):
            module = sys.modules.get(name)
            if module is not None:
                _apply(name, module)
        sys.meta_path.insert(0, _PostImportFinder())


def _apply(name: str, module) -> None:
    if name in _patched:
        return
    _patched.add(name)
    try:
        _TARGETS[name](module)
        logger.debug("ggate: instrumented %s", name)
    except Exception:  # noqa: BLE001 - an unexpected client version must not break the agent
        logger.exception("ggate: could not instrument %s", name)


class _PostImportFinder(importlib.abc.MetaPathFinder):
    """Runs a patch right after one of the target modules finishes importing."""

    def find_spec(self, fullname, path, target=None):
        if fullname not in _TARGETS or fullname in _patched:
            return None
        # Find the real spec with this finder out of the way, then wrap its loader.
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return None
        loader = spec.loader
        original_exec = loader.exec_module

        def exec_module(module, _original=original_exec, _name=fullname):
            _original(module)
            _apply(_name, module)

        try:
            loader.exec_module = exec_module
        except AttributeError:
            return None
        return spec
