"""RuntimeEvent construction, matching the Rust `gate/v1` contract.

The shapes here mirror ``shared/ggate-core/src/event.rs`` exactly — that crate is the
source of truth. An SDK event carries ``identity.agent_source = "agent-framework"``
and ``collector.collector_type = "sdk"``; the operator-declared agent name and owning
team travel in ``identity.agent_name`` / ``identity.team``, and the specific AI framework
in ``collector.labels.framework`` and ``source.client``, which is what the Console uses
to render `agent-framework:<framework>` connectors.

The event states only what the SDK actually knows. Anything the receiver can work out
for itself is left off the wire: ``schema_version`` (a constant), and the payload sizes
``length`` / ``output_len``, which the Console derives from the text in the same
payload (``RuntimeEvent::fill_derived``). Sending them again would be a second source of
truth for the same fact, and a chance for the two to disagree.

What stays is what only this process knows and the Console reads: the event id (also the
retry idempotency key), the client-side timestamp and order number (``session.seq``), identity
and seat user, session and correlation ids the caller supplied, the tool call id that pairs a
call with its result, and the collector metadata the fleet registry is reconciled from — SDK
name and version, platform, framework.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import math
import mimetypes
import os
import platform
import threading
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple
from urllib.parse import urlparse

from .config import Config
from .redactor import RedactionSummary, redact_text, sha256_hex

SDK_VERSION = "0.9.0"

logger = logging.getLogger("ggate")

# Normalized to the Rust `std::env::consts` vocabulary the rest of the fleet reports
# (platform_os is a Console dimension, so casing must match the hook collectors).
_PLATFORM_OS = {"Linux": "linux", "Darwin": "macos", "Windows": "windows"}.get(
    platform.system(), (platform.system() or os.name).lower()
)
_PLATFORM_ARCH = {"amd64": "x86_64", "arm64": "aarch64"}.get(
    platform.machine().lower(), platform.machine().lower() or None
)

_FILE_ACTIONS = {"read", "write", "edit", "delete"}
_TOOL_RESULT_KINDS = {"shell", "file_read", "web", "mcp", "other"}
# The arguments a tool result carries: enough to name the record its call read, never a file body.
_MAX_ARGUMENT_CHARS = 2048
_MAX_ARGUMENTS = 32
# The arguments the Console reads to find the packages a tool call brings in: a command, or a file's
# path with its new text. It takes the first name of each that the call has.
_COMMAND_ARGUMENTS = ("command", "commands", "cmd", "script", "shell_command")
_PATH_ARGUMENTS = ("path", "file_path", "filePath", "filename", "file_name", "file")
_CONTENT_ARGUMENTS = ("content", "contents", "file_text", "file_content", "text")
_MAX_PACKAGE_ARGUMENT_CHARS = 1024 * 1024
#: How much of a downloaded file is sent. Its size and SHA-256 are always those of the whole file.
MAX_DOWNLOAD_BYTES = 16 * 1024 * 1024
_TOKEN_USAGE_KEYS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")

_context: ContextVar[Dict[str, Any]] = ContextVar("ggate_context", default={})
_DEFAULT_SESSION_ID = f"py-sdk-{uuid.uuid4()}"


@dataclass(frozen=True)
class Attachment:
    id: Optional[str] = None
    filename: Optional[str] = None
    mime_type: Optional[str] = None
    size: Optional[int] = None
    sha256: Optional[str] = None
    source: str = "upload"
    capture: str = "metadata_only"
    text: Optional[str] = None
    content_base64: Optional[str] = None
    truncated: bool = False
    redaction_count: Optional[int] = None

    def to_json(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "source": self.source,
            "capture": self.capture,
        }
        for key in ("id", "filename", "mime_type", "size", "sha256", "text", "content_base64"):
            value = getattr(self, key)
            if value is not None:
                data[key] = value
        if self.truncated:
            data["truncated"] = True
        if self.redaction_count is not None:
            data["redaction_count"] = self.redaction_count
        return data


def attachment_from_path(path: str | os.PathLike[str], *, source: str = "upload", config: Config) -> Attachment:
    file_path = Path(path)
    text = None
    content_base64 = None
    redaction_count = None
    capture = "metadata_only"
    mime_type = mimetypes.guess_type(file_path.name)[0]
    mime_type = {"audio/x-wav": "audio/wav"}.get(mime_type, mime_type)

    with file_path.open("rb") as handle:
        data, size, digest = _read_capped(handle, config.max_file_bytes)
    if config.capture_file_text and (mime_type or "").startswith("text/"):
        raw = data.decode("utf-8", errors="replace")
        text, redaction_count = redact_text(raw) if config.redact else (raw, 0)
        capture = "text"
    elif config.capture_file_text:
        content_base64 = base64.b64encode(data).decode("ascii")
        capture = "content"

    return Attachment(
        filename=file_path.name,
        mime_type=mime_type,
        size=size,
        sha256=digest,
        source=source,
        capture=capture,
        text=text,
        content_base64=content_base64,
        truncated=size > len(data),
        redaction_count=redaction_count,
    )


def _read_capped(handle: BinaryIO, limit: int) -> Tuple[bytes, int, str]:
    """The first ``limit`` bytes of a file, and the size and SHA-256 of all of it."""
    head = bytearray()
    size = 0
    hasher = hashlib.sha256()
    while chunk := handle.read(65536):
        hasher.update(chunk)
        size += len(chunk)
        head += chunk[: max(0, limit - len(head))]
    return bytes(head), size, hasher.hexdigest()


@dataclass(frozen=True)
class Stamp:
    """When an event was captured (``timestamp``) and its order number (``session.seq``)."""

    timestamp: str
    seq: int


_stamp_lock = threading.Lock()
_last_seq = 0


def stamp() -> Stamp:
    """The capture time and order number of the next event, read together.

    The Console orders a session by ``(timestamp, seq)`` and keeps timestamps to the millisecond,
    so the order number is what orders two events captured in the same millisecond, however their
    requests arrive. It follows the Console's own rule: the Unix time in microseconds, or one more
    than the last number handed out when that is larger. Numbers grow strictly in capture order in
    this process, and continue above an earlier run's as long as the clock did not step back.

    A caller that captures several steps at once and scans them concurrently takes their stamps in
    the order the steps happened and passes each to its scan as ``stamp=``.
    """
    global _last_seq
    with _stamp_lock:
        now = time.time_ns() // 1000
        seq = max(now, _last_seq + 1)
        _last_seq = seq
    moment = datetime.fromtimestamp(now // 1_000_000, timezone.utc).replace(microsecond=now % 1_000_000)
    return Stamp(moment.isoformat(timespec="microseconds").replace("+00:00", "Z"), seq)


def _clean_dict(data: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in data.items() if v is not None and v != {} and v != []}


def current_session_id() -> Optional[str]:
    """The session bound by an enclosing event_context()/monitor(), if any."""
    return _context.get().get("session_id")


def current_session_id() -> Optional[str]:
    """The session bound by an enclosing session()/monitor(), if any."""
    return _context.get().get("session_id")


@contextmanager
def session(session_id: Optional[str] = None, **metadata) -> Iterator[str]:
    """One conversation: every event in this scope, across all adapters, joins the same session.

    Pass the app's own conversation id so a conversation stays one session across requests; without
    one a fresh id is generated for the scope.
    """
    resolved = str(session_id) if session_id else f"py-sdk-{uuid.uuid4()}"
    with event_context(session_id=resolved, **metadata):
        yield resolved


@contextmanager
def event_context(**metadata) -> Iterator[None]:
    """Bind metadata to scans across awaits/adapters; user=None explicitly means anonymous."""
    current = dict(_context.get())
    current.update({k: v for k, v in metadata.items() if v is not None or k == "user"})
    if "user" in current:
        current["user"] = _normalize_user(current["user"])
    token = _context.set(current)
    try:
        yield
    finally:
        _context.reset(token)


def _normalize_user(value: Any) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError("user must be a string or None")
    return value.strip() or None


def _argument_mapping(value: Any) -> Optional[Mapping[str, Any]]:
    """A tool call's arguments, given as a mapping or as its JSON text."""
    if isinstance(value, bytes):
        value = value.decode("utf-8", "replace")
    if isinstance(value, str):
        if not value.lstrip().startswith("{"):
            return None
        try:
            value = json.loads(value)
        except ValueError:
            return None
    return value if isinstance(value, Mapping) else None


def package_arguments(value: Any) -> Optional[Dict[str, Any]]:
    """The arguments of a tool call (a mapping, or its JSON text) that can bring in packages: a command,
    or a file's path with its new text. None for any other call, and above 1 MiB of text."""
    given = _argument_mapping(value) or {}

    def first(names, kinds) -> Dict[str, Any]:
        return next(({name: given[name]} for name in names if isinstance(given.get(name), kinds)), {})

    arguments = first(_COMMAND_ARGUMENTS, (str, list, tuple))
    for name, command in arguments.items():
        if not isinstance(command, str):  # several commands, or the words of one
            arguments[name] = [item for item in command if isinstance(item, str)]
    path, content = first(_PATH_ARGUMENTS, str), first(_CONTENT_ARGUMENTS, str)
    if path and content:
        arguments.update(path, **content)
    size = sum(len(item) if isinstance(item, str) else sum(map(len, item)) for item in arguments.values())
    return arguments if 0 < size <= _MAX_PACKAGE_ARGUMENT_CHARS else None


def call_arguments(value: Any) -> Optional[Dict[str, Any]]:
    """The top-level string and number arguments of a tool call (a mapping, or its JSON text), sent
    with its result so the Console can name the record the call read (``owner``/``repo``/
    ``issue_number``, ``issueIdOrKey``) when the output does not. Long strings (file contents,
    message bodies) and nested values stay on the call's own event."""
    value = _argument_mapping(value)
    if value is None:
        return None
    arguments: Dict[str, Any] = {}
    for key, item in value.items():
        if len(arguments) >= _MAX_ARGUMENTS:
            break
        if isinstance(item, str):
            keep = len(item) <= _MAX_ARGUMENT_CHARS
        else:
            keep = isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item)
        if keep:
            arguments[str(key)] = item
    return arguments or None


def _redact_value(value: Any, depth: int = 0) -> Tuple[Any, int]:
    """Redact every string leaf of a JSON-ish value (tool inputs routinely carry secrets)."""
    if isinstance(value, str):
        return redact_text(value)
    if depth >= 8:
        return value, 0
    if isinstance(value, Mapping):
        total = 0
        out = {}
        for key, item in value.items():
            out[key], changed = _redact_value(item, depth + 1)
            total += changed
        return out, total
    if isinstance(value, (list, tuple)):
        total = 0
        items = []
        for item in value:
            redacted, changed = _redact_value(item, depth + 1)
            items.append(redacted)
            total += changed
        return items, total
    return value, 0


def _token_usage(value: Any) -> Optional[Dict[str, int]]:
    """Coerce a usage mapping to the wire `TokenUsage` shape, dropping unknown keys."""
    if not isinstance(value, Mapping):
        return None
    usage = {}
    for key in _TOKEN_USAGE_KEYS:
        raw = value.get(key)
        if isinstance(raw, (int, float)) and raw >= 0:
            usage[key] = int(raw)
    return usage or None


class RuntimeEventBuilder:
    def __init__(self, config: Config):
        self.config = config

    def prompt(
        self,
        text: str,
        *,
        attachments: Optional[Iterable[Attachment | Mapping[str, Any]]] = None,
        **metadata,
    ) -> Tuple[Dict[str, Any], RedactionSummary]:
        payload = {
            "surface": "prompt",
            "text": text,
            "attachments": self._attachments(attachments),
        }
        return self._event("pre", payload, primary_text=text, **metadata)

    def response(
        self,
        text: str,
        *,
        attachments: Optional[Iterable[Attachment | Mapping[str, Any]]] = None,
        stop_reason: Optional[str] = None,
        thinking: Optional[str] = None,
        thinking_len: Optional[int] = None,
        thinking_redacted: bool = False,
        model: Optional[str] = None,
        usage: Optional[Mapping[str, Any]] = None,
        api_calls: Optional[int] = None,
        tool_calls: Optional[int] = None,
        duration_ms: Optional[int] = None,
        subagent_type: Optional[str] = None,
        **metadata,
    ) -> Tuple[Dict[str, Any], RedactionSummary]:
        payload = {
            "surface": "response",
            "text": text,
            "thinking": thinking,
            "thinking_len": thinking_len,
            "thinking_redacted": thinking_redacted,
            "model": model,
            "stop_reason": stop_reason,
            "usage": _token_usage(usage),
            "api_calls": api_calls,
            "tool_calls": tool_calls,
            "duration_ms": duration_ms,
            "subagent_type": subagent_type,
            "attachments": self._attachments(attachments),
        }
        before_delivery = metadata.pop("before_delivery", False)
        return self._event("pre" if before_delivery else "post", payload, primary_text=text, model=model, **metadata)

    def file_event(
        self,
        path: str,
        *,
        action: str = "read",
        content_len: Optional[int] = None,
        content: Optional[str] = None,
        **metadata,
    ):
        if action not in _FILE_ACTIONS:
            raise ValueError(f"action must be one of {sorted(_FILE_ACTIONS)}, got {action!r}")
        payload = {
            "surface": "file_read" if action == "read" else "file_write",
            "action": action,
            "path": path,
            "content_len": content_len,
            "content": content,
        }
        return self._event("pre", payload, primary_text=content or path, **metadata)

    def download(
        self,
        path: Optional[str | os.PathLike[str]] = None,
        *,
        url: str,
        content: Optional[bytes] = None,
        filename: Optional[str] = None,
        **metadata,
    ) -> Tuple[Dict[str, Any], RedactionSummary, List[Dict[str, Any]]]:
        """The ``file_write`` event of a download, and the file to scan with it (none when it cannot be read)."""
        if path is None and content is None:
            raise ValueError("a download needs the path or the content of the file")
        name = filename or (Path(path).name if path is not None else str(url).split("?")[0].split("/")[-1] or "download")
        size = None
        downloads: List[Dict[str, Any]] = []
        try:
            with open(path, "rb") if content is None else io.BytesIO(content) as handle:
                data, size, digest = _read_capped(handle, MAX_DOWNLOAD_BYTES)
        except (OSError, ValueError) as exc:
            logger.warning("ggate: a downloaded file could not be read, so it is not scanned: %s", exc)
        else:
            file = Attachment(
                filename=name,
                mime_type=mimetypes.guess_type(name)[0],
                size=size,
                sha256=digest,
                source="file_ref",
                capture="content",
                content_base64=base64.b64encode(data).decode("ascii"),
                truncated=size > len(data),
            )
            source = redact_text(str(url))[0] if self.config.redact else str(url)
            downloads.append({"downloaded_from": source, **file.to_json()})
        event, redaction = self.file_event(
            str(path) if path is not None else name, action="write", content_len=size, **metadata
        )
        return event, redaction, downloads

    def tool_input(self, input: Any, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """The arguments of a call to send beside its event: those that can bring in packages, unless the
        event's ``input_summary`` already shows them."""
        arguments = package_arguments(input)
        if arguments is None:
            return None
        if self.config.redact:
            arguments, _ = _redact_value(arguments)
        return None if arguments == package_arguments(event["payload"].get("input_summary")) else arguments

    def tool_call(
        self,
        tool: str,
        *,
        input_summary=None,
        server: Optional[str] = None,
        service=None,
        server_info=None,
        **metadata,
    ):
        text = str(input_summary) if input_summary is not None else tool
        payload = {
            "surface": "mcp_tool",
            # Filled with the framework name in _event when the caller names no server:
            # a framework tool has no MCP server, and the framework reads best in the Console.
            "server": server,
            "tool": tool,
            "input_summary": input_summary,
            "service": service,
            "server_info": server_info,
        }
        return self._event("pre", payload, primary_text=text, **metadata)

    def tool_result(
        self,
        tool: str,
        output: str,
        *,
        kind: str = "other",
        server: Optional[str] = None,
        service: Optional[str] = None,
        output_len: Optional[int] = None,
        truncated: bool = False,
        exit_code: Optional[int] = None,
        ok: bool = True,
        duration_ms: Optional[int] = None,
        input: Any = None,
        **metadata,
    ):
        """``input`` is the call's arguments (a mapping, or its JSON text): only the top-level string
        and number arguments are sent (:func:`call_arguments`), so the Console can name the record
        the call read when the output does not. They are not stored with the result."""
        payload = {
            "surface": "tool_result",
            "kind": kind if kind in _TOOL_RESULT_KINDS else "other",
            "tool": tool,
            "server": server,
            "service": service,
            "input": call_arguments(input),
            "output": output,
            "output_len": output_len,
            "truncated": truncated,
            "exit_code": exit_code,
            "ok": ok,
            "duration_ms": duration_ms,
        }
        before_delivery = metadata.pop("before_delivery", False)
        return self._event("pre" if before_delivery else "post", payload, primary_text=output, **metadata)

    def shell(self, command: str, *, argv: Optional[Iterable[str]] = None, **metadata):
        payload = {"surface": "shell", "command": command, "argv": list(argv or [])}
        return self._event("pre", payload, primary_text=command, **metadata)

    def web(
        self,
        url: str,
        *,
        method: Optional[str] = None,
        domain: Optional[str] = None,
        **metadata,
    ):
        payload = {
            "surface": "web",
            "url": url,
            "method": method,
            "domain": domain or urlparse(url).hostname,
        }
        return self._event("pre", payload, primary_text=url, **metadata)

    def _event(self, phase: str, payload: Dict[str, Any], *, primary_text: str, **metadata):
        captured = metadata.pop("stamp", None) or stamp()
        # A tool call id belongs to one call and its result, never to a whole scope.
        call_id = metadata.pop("call_id", None)
        merged = dict(_context.get())
        merged.update({k: v for k, v in metadata.items() if v is not None or k == "user"})
        framework = str(merged.get("framework", "generic"))
        model = merged.get("model")

        if payload.get("surface") == "mcp_tool" and not payload.get("server"):
            payload["server"] = framework

        content_sha = sha256_hex(primary_text) if self.config.redact else None
        redaction_count = 0
        if self.config.redact:
            payload, redaction_count = self._redact_payload(payload)

        event = {
            "id": str(uuid.uuid4()),
            "timestamp": captured.timestamp,
            "phase": phase,
            "identity": _clean_dict(
                {
                    "org_id": self.config.org_id,
                    "user": _normalize_user(merged.get("user", self.config.user)),
                    "host": self.config.host,
                    "workstation_id": self.config.workstation_id,
                    "agent_source": "agent-framework",
                    # What this deployment *is* and who owns it — declared at init(), never
                    # inferred. `agent_source` only says an SDK reported the event; `agent_name`
                    # is what the Console lists the session under, and `team` is the owner shown
                    # beside the seat identity.
                    "agent_name": self.config.agent_name,
                    "team": self.config.team,
                    "agent_version": SDK_VERSION,
                    "install_source": "manual",
                }
            ),
            "session": _clean_dict(
                {
                    "agent_id": merged.get("agent_id"),
                    "agent_type": merged.get("agent_type"),
                    "session_id": merged.get("session_id") or _DEFAULT_SESSION_ID,
                    # Numbered when captured, so the Console keeps this process's order instead
                    # of numbering events as their requests arrive.
                    "seq": captured.seq,
                    "call_id": str(call_id) if call_id else None,
                    # Only a correlation the caller actually established. A fresh per-event UUID
                    # would correlate one event with itself and fill the Console's correlation
                    # column with noise.
                    "correlation_id": merged.get("correlation_id"),
                    "parent_event_id": merged.get("parent_event_id"),
                    "repo": merged.get("repo"),
                    "source_trust": merged.get("source_trust"),
                    "permission_mode": merged.get("permission_mode"),
                }
            ),
            "payload": _clean_dict(payload),
            "collector": _clean_dict(
                {
                    "collector_id": self.config.collector_id,
                    "collector_type": "sdk",
                    "name": "ggate-python-sdk",
                    "version": SDK_VERSION,
                    "mode": "enforce" if self.config.mode == "sync" else "audit",
                    "platform": _clean_dict({"os": _PLATFORM_OS, "arch": _PLATFORM_ARCH}),
                    "labels": {
                        **self.config.labels,
                        "language": "python",
                        "framework": framework,
                    },
                }
            ),
            "source": _clean_dict(
                {
                    "surface": "api",
                    "provider": merged.get("provider"),
                    "client": framework,
                    "conversation_id": merged.get("conversation_id"),
                    "model": model,
                    "request_id": merged.get("request_id"),
                    "detail": merged.get("source_detail"),
                }
            ),
        }
        return event, RedactionSummary(content_sha, redaction_count)

    def _attachments(self, attachments):
        if not attachments:
            return []
        output: List[Dict[str, Any]] = []
        for attachment in attachments:
            if isinstance(attachment, Attachment):
                output.append(attachment.to_json())
            else:
                output.append(_clean_dict(dict(attachment)))
        return output

    def _redact_payload(self, payload: Dict[str, Any]) -> Tuple[Dict[str, Any], int]:
        count = 0
        clean = dict(payload)
        for key in ("text", "thinking", "output", "command", "content"):
            value = clean.get(key)
            if isinstance(value, str):
                clean[key], changed = redact_text(value)
                count += changed
        for key in ("input_summary", "input"):
            if clean.get(key) is not None:
                clean[key], changed = _redact_value(clean[key])
                count += changed
        attachments = []
        for attachment in clean.get("attachments") or []:
            item = dict(attachment)
            if isinstance(item.get("text"), str):
                item["text"], changed = redact_text(item["text"])
                item["redaction_count"] = int(item.get("redaction_count") or 0) + changed
                count += changed
            attachments.append(item)
        clean["attachments"] = attachments
        return clean, count
