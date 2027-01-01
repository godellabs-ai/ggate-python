"""The SDK's transport: scan via the Console's HTTP API.

Scans go to the Console's ``POST /api/v1/scan`` endpoint, which runs the full
pipeline — normalize, OCR/extraction of attachments, deterministic rules, the
security classifier, DLP, threat intel, document intelligence, and policy —
records the event, and returns the decision.

Auth is the same scale path the Detection Engine uses: the IAM API key is exchanged at
``/api/v1/detection-engine/token`` for a short-lived JWT plus a long-lived refresh token.
Scans carry ``Authorization: Bearer``; the refresh endpoint rotates the pair shortly before
expiry, avoiding a fresh Argon2 API-key verification each hour.

Collector registration is implicit — the Console reconciles its fleet registry
from the events — so ``collector_ready`` is a no-op.
"""

from __future__ import annotations

import asyncio
import json
import ssl
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Dict

from ..exceptions import GgateConsoleUnreachableError, GgateTransportError
from .config import Config

# Re-exchange this long before the access token expires.
_TOKEN_SLACK_SECS = 60.0
# A scan that carries a file waits at least this long: an upload of 16 MiB can take longer than the
# default budget, and a timeout also starts the cooldown in which every other scan fails open.
_DOWNLOAD_TIMEOUT_SECS = 30.0


def _auth_failure(step: str, status: int) -> str:
    """Name an HTTP failure honestly: only a 401 means the Console rejected the key. A 403 usually comes
    from a proxy or WAF in front of the Console (e.g. Cloudflare bot rules) and never reached it."""
    if status == 401:
        return f"console rejected the API key ({step} HTTP 401)"
    if status == 403:
        return (f"console request forbidden ({step} HTTP 403): usually a proxy or WAF in front of the "
                "Console blocking this client, not a bad API key")
    return f"console {step} failed: HTTP {status}"


def _partial_scan(body: str, event_id: str | None) -> Dict[str, Any] | None:
    """Use only the Console's policy-resolved decision for this exact event."""
    try:
        result = json.loads(body)
    except ValueError:
        return None
    if (
        not event_id or not isinstance(result, dict)
        or result.get("event_id") != event_id or result.get("policy_resolved") is not True
    ):
        return None
    decision = result.get("decision")
    if (
        not isinstance(decision, dict)
        or decision.get("kind") not in (None, "verdict")
        or decision.get("verdict") not in ("pass", "warn", "block", "system")
        or not isinstance(decision.get("message"), str)
        or not isinstance(decision.get("fail_open"), bool)
    ):
        return None
    return {
        **decision,
        "fail_open": decision["fail_open"] or decision["verdict"] != "block",
        "model_status": result.get("model_status") or {"state": "unknown"},
        "pipeline_status": result.get("pipeline_status"),
        "document_intelligence": result.get("document_intelligence"),
        "agent_notice": result.get("agent_notice"),
    }


def _gateway_error(status: int, detail: str) -> bool:
    """A 502/503/504 whose body is not the Console's own JSON: a gateway answering for a Console that
    is down. The Console's own 503 (for example an incomplete scan) carries a JSON body."""
    return status in (502, 503, 504) and not detail.lstrip().startswith("{")


def _http_failure(message: str, status: int, detail: str) -> GgateTransportError:
    if _gateway_error(status, detail):
        return GgateConsoleUnreachableError(message)
    return GgateTransportError(message)


def _connection_failure(base_url: str, exc: Exception) -> GgateTransportError:
    """Classify a non-HTTP failure. A read timeout means the Console accepted the request and may still
    be working on it; a malformed body means it answered. Everything else is no connection at all."""
    if isinstance(exc, TimeoutError):
        return GgateTransportError(f"console scan timed out ({base_url}): {exc}")
    if isinstance(exc, ValueError):
        return GgateTransportError(f"console returned an invalid response ({base_url}): {exc}")
    return GgateConsoleUnreachableError(f"console unreachable ({base_url}): {exc}")


class ConsoleTransport:
    def __init__(self, config: Config):
        self.config = config
        self._credential = None
        self._base_url = (config.console_url or "").rstrip("/")
        self._lock = threading.Lock()
        self._access_token: str | None = None
        self._refresh_token: str | None = None
        self._token_expires_at = 0.0
        self._ssl_context = (
            ssl.create_default_context(cafile=config.console_ca_cert)
            if config.console_ca_cert
            else None
        )

    def request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        op = request.get("op")
        if op == "collector_ready":
            return {"kind": "ok"}
        if op != "scan_text":
            raise GgateTransportError(f"op {op!r} is not supported by the console transport")

        fields = {"event": request.get("event"), "redaction": request.get("redaction")}
        # Read by the Console for this scan and not stored. Older Consoles ignore them.
        fields.update({key: request[key] for key in ("tool_input", "downloads") if request.get(key)})
        body = json.dumps(fields, separators=(",", ":"), default=str).encode("utf-8")
        event_id = (request.get("event") or {}).get("id")
        timeout = self.config.timeout
        if "downloads" in fields:
            timeout = max(timeout, _DOWNLOAD_TIMEOUT_SECS)
        token = self._token()
        try:
            return self._scan(body, token, event_id, timeout)
        except GgateTransportError as exc:
            message = str(exc)
            if any(f"HTTP {status}" in message for status in (502, 503, 504)):
                # Re-scanning the same event id is safe; tolerate one transient proxy restart.
                return self._scan(body, token, event_id, timeout)
            if "HTTP 401" not in message:
                raise
            # Token expired server-side (or was revoked): refresh the pair and retry once.
            with self._lock:
                self._access_token = None
            return self._scan(body, self._token(), event_id, timeout)

    async def request_async(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return await asyncio.to_thread(self.request, request)

    def _scan(self, body: bytes, token: str, event_id: str | None, timeout: float) -> Dict[str, Any]:
        http_request = urllib.request.Request(
            f"{self._base_url}/api/v1/scan",
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "authorization": f"Bearer {token}",
            },
        )
        try:
            with self._urlopen(http_request, timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            with exc:
                detail = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
            if exc.code in (503, 504):
                resolved = _partial_scan(detail, event_id)
                if resolved is not None:
                    return resolved
            raise _http_failure(f"console scan failed: HTTP {exc.code}", exc.code, detail) from exc
        except (OSError, ValueError) as exc:
            raise _connection_failure(self._base_url, exc) from exc

    def _token(self) -> str:
        """Current access token, refreshing the token pair when missing or near expiry."""
        with self._lock:
            key = self.config.resolve_api_key()
            if key != self._credential:
                self._credential = key
                self._access_token = None
                self._refresh_token = None
            if not key:
                raise GgateTransportError("Console API key source is empty or unavailable")
            if self._access_token and time.monotonic() < self._token_expires_at - _TOKEN_SLACK_SECS:
                return self._access_token
            if self._refresh_token:
                refreshed = self._refresh_access_token()
                if refreshed:
                    return refreshed
            http_request = urllib.request.Request(
                f"{self._base_url}/api/v1/detection-engine/token",
                method="POST",
                headers={"x-api-key": key or ""},
            )
            try:
                with self._urlopen(http_request) as response:
                    data = json.loads(response.read())
            except urllib.error.HTTPError as exc:
                detail = exc.read(300).decode("utf-8", errors="replace") if exc.fp else ""
                raise _http_failure(_auth_failure("token exchange", exc.code), exc.code, detail) from exc
            except (OSError, ValueError) as exc:
                raise _connection_failure(self._base_url, exc) from exc
            return self._accept_token_pair(data, "exchange")

    def _refresh_access_token(self) -> str | None:
        body = json.dumps({"refresh_token": self._refresh_token}, separators=(",", ":")).encode(
            "utf-8"
        )
        http_request = urllib.request.Request(
            f"{self._base_url}/api/v1/detection-engine/token/refresh",
            data=body,
            method="POST",
            headers={"content-type": "application/json"},
        )
        try:
            with self._urlopen(http_request) as response:
                data = json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in {401, 403}:
                self._refresh_token = None
                return None
            detail = exc.read(300).decode("utf-8", errors="replace") if exc.fp else ""
            raise _http_failure(
                f"console token refresh failed: HTTP {exc.code} {detail}", exc.code, detail
            ) from exc
        except (OSError, ValueError) as exc:
            raise _connection_failure(self._base_url, exc) from exc
        return self._accept_token_pair(data, "refresh")

    def _accept_token_pair(self, data: Dict[str, Any], operation: str) -> str:
        token = data.get("access_token")
        if not token:
            raise GgateTransportError(f"console token {operation} returned no access_token")
        self._access_token = str(token)
        if data.get("refresh_token"):
            self._refresh_token = str(data["refresh_token"])
        self._token_expires_at = time.monotonic() + float(data.get("expires_in") or 3600)
        return self._access_token

    def _urlopen(self, request, timeout: float | None = None):
        # urllib's default "Python-urllib/x.y" is rejected by common edge bot filters (Cloudflare
        # error 1010), which made every scan fail open; identify as the SDK instead.
        if not request.has_header("User-agent"):
            from .event import SDK_VERSION
            request.add_header("User-Agent", f"ggate-python-sdk/{SDK_VERSION}")
        kwargs = {"timeout": timeout or self.config.timeout}
        if self._ssl_context is not None:
            kwargs["context"] = self._ssl_context
        return urllib.request.urlopen(request, **kwargs)
