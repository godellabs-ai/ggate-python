"""Scanning model gateway: an OpenAI and Anthropic compatible reverse proxy that applies Gate.

Agents point their model base URL at the gateway instead of the provider. Nothing else changes:
the same request reaches the provider, and the same response shape comes back. On the way, the
new prompt, tool results and tool definitions are checked before the provider is called, and tool
calls and text are checked before the agent receives them (see :class:`ggate.integrations.llm.ModelGuard`).

This is how Gate attaches to agents whose code you cannot change but whose model endpoint you can:
a Microsoft Foundry prompt agent using a ``ModelGateway`` connection, an AgentCore Runtime or
container agent configured with ``OPENAI_BASE_URL``, a SaaS agent builder with a custom endpoint.

Paths are forwarded unchanged below the gateway's prefix: with ``GGATE_MODEL_UPSTREAM_URL`` set to
``https://contoso.openai.azure.com``, a call to ``/model/openai/v1/chat/completions`` goes to
``https://contoso.openai.azure.com/openai/v1/chat/completions``.

Settings (environment):

``GGATE_MODEL_UPSTREAM_URL``          provider origin (required)
``GGATE_MODEL_UPSTREAM_API_KEY``      provider key the gateway adds; when unset, the caller's own
                                      ``api-key`` / ``Authorization`` / ``x-api-key`` is forwarded
``GGATE_MODEL_UPSTREAM_AUTH_HEADER``  header for that key: ``api-key`` (default), ``authorization``
                                      (sent as ``Bearer <key>``) or ``x-api-key``
``GGATE_MODEL_GATEWAY_KEYS``          comma-separated keys callers must present (as ``api-key``,
                                      ``x-api-key`` or a bearer token); required with an upstream key
"""

from __future__ import annotations

import base64
import binascii
import hmac
import json
import logging
import os
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import llm

logger = logging.getLogger("ggate.model_gateway")

FRAMEWORK = "model-gateway"
_HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "accept-encoding",
}
_CREDENTIAL_HEADERS = {"api-key", "authorization", "x-api-key"}


@dataclass
class GatewayConfig:
    upstream_url: str
    upstream_api_key: Optional[str] = None
    upstream_auth_header: str = "api-key"
    gateway_keys: List[str] = field(default_factory=list)
    timeout: float = 300.0

    @classmethod
    def from_env(cls) -> Optional["GatewayConfig"]:
        url = os.environ.get("GGATE_MODEL_UPSTREAM_URL", "").strip().rstrip("/")
        if not url:
            return None
        keys = [k.strip() for k in os.environ.get("GGATE_MODEL_GATEWAY_KEYS", "").split(",") if k.strip()]
        upstream_key = os.environ.get("GGATE_MODEL_UPSTREAM_API_KEY") or None
        if upstream_key and not keys:
            raise ValueError("GGATE_MODEL_GATEWAY_KEYS is required when the gateway adds GGATE_MODEL_UPSTREAM_API_KEY")
        return cls(
            upstream_url=url,
            upstream_api_key=upstream_key,
            upstream_auth_header=(os.environ.get("GGATE_MODEL_UPSTREAM_AUTH_HEADER") or "api-key").lower(),
            gateway_keys=keys,
            timeout=float(os.environ.get("GGATE_MODEL_UPSTREAM_TIMEOUT_SECS", "300")),
        )


@dataclass
class Reply:
    status: int
    headers: Dict[str, str]
    body: bytes


def _caller_key(headers: Dict[str, str]) -> Optional[str]:
    for name in ("api-key", "x-api-key"):
        if headers.get(name):
            return headers[name]
    authorization = headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def _claims(token: Optional[str]) -> Dict[str, object]:
    if not token or token.count(".") != 2:
        return {}
    try:
        part = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
    except (ValueError, binascii.Error):
        return {}


class ModelGateway:
    def __init__(self, config: GatewayConfig, guard_for, *, prefix: str = "/model"):
        self.config = config
        self.guard_for = guard_for  # agent name -> ModelGuard
        self.prefix = prefix.rstrip("/")

    def authorized(self, headers: Dict[str, str]) -> bool:
        if not self.config.gateway_keys:
            return True
        presented = _caller_key(headers) or ""
        return any(hmac.compare_digest(presented, key) for key in self.config.gateway_keys)

    def metadata(self, headers: Dict[str, str]) -> Dict[str, object]:
        claims = _claims(_caller_key(headers))
        user = (
            headers.get("x-ggate-user")
            or headers.get("x-ms-client-principal-name")
            or claims.get("upn")
            or claims.get("preferred_username")
            or claims.get("oid")
            or claims.get("appid")
            or claims.get("azp")
            or claims.get("sub")
        )
        meta = {
            "framework": FRAMEWORK,
            "provider": headers.get("x-ggate-provider") or _provider(self.config.upstream_url),
            "user": user,
            "session_id": headers.get("x-ggate-session-id") or headers.get("x-ms-conversation-id"),
            "request_id": headers.get("x-ms-client-request-id") or headers.get("x-request-id"),
            "agent_id": headers.get("x-ms-agent-id") or headers.get("x-ggate-agent-id"),
        }
        return {k: v for k, v in meta.items() if v}

    # -- request handling -------------------------------------------------------------------

    def handle(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> Reply:
        headers = {k.lower(): v for k, v in headers.items()}
        if not self.authorized(headers):
            return _json(401, {"error": {"code": "unauthorized", "message": "missing or wrong gateway key"}})
        upstream_path = path[len(self.prefix):] if path.startswith(self.prefix) else path
        try:
            request_body = json.loads(body) if body else None
        except ValueError:
            request_body = None
        fmt = llm.format_for_path(upstream_path, request_body if isinstance(request_body, dict) else None)
        if method != "POST" or not fmt or not isinstance(request_body, dict):
            return self.forward(method, upstream_path, headers, body)
        guard = self.guard_for(headers.get("x-ggate-agent-name"))
        meta = self.metadata(headers)
        verdict = guard.check_request(fmt, request_body, **meta)
        if verdict.blocked:
            logger.info("blocked a %s request: %s", fmt, verdict.reason)
            reply = guard.blocked_body(fmt, request_body, verdict.reason)
            if isinstance(reply, str):
                return Reply(200, {"content-type": "text/event-stream", "cache-control": "no-cache"}, reply.encode())
            return _json(200, reply)
        if verdict.changed:
            logger.info("%s in a %s request: %s", verdict.change_summary(), fmt, verdict.reason)
            body = json.dumps(verdict.body).encode()
            request_body = verdict.body
        reply = self.forward(method, upstream_path, headers, body)
        if reply.status >= 400:
            return reply
        text = reply.body.decode("utf-8", errors="replace")
        streamed = "text/event-stream" in reply.headers.get("content-type", "") or llm.is_sse(text)
        try:
            answer = text if streamed else json.loads(text)
        except ValueError:
            return reply
        checked = guard.check_response(fmt, answer, request_body=request_body, **meta)
        if checked.changed:
            logger.info("%s a %s response: %s", "replaced" if checked.blocked else "edited", fmt, checked.reason)
            if isinstance(checked.body, str):
                return Reply(200, {**reply.headers, "content-type": "text/event-stream"}, checked.body.encode())
            return Reply(reply.status, {**reply.headers, "content-type": "application/json"}, json.dumps(checked.body).encode())
        return reply

    def forward(self, method: str, path: str, headers: Dict[str, str], body: bytes) -> Reply:
        url = self.config.upstream_url + path
        outgoing = {k: v for k, v in headers.items() if k not in _HOP_BY_HOP and not k.startswith("x-ggate-")}
        if self.config.upstream_api_key:
            for name in _CREDENTIAL_HEADERS:
                outgoing.pop(name, None)
            if self.config.upstream_auth_header == "authorization":
                outgoing["authorization"] = f"Bearer {self.config.upstream_api_key}"
            else:
                outgoing[self.config.upstream_auth_header] = self.config.upstream_api_key
        request = urllib.request.Request(url, data=body if method not in ("GET", "HEAD") else None, headers=outgoing, method=method)
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout, context=ssl.create_default_context()) as response:
                return Reply(response.status, _response_headers(response.headers), response.read())
        except urllib.error.HTTPError as error:
            return Reply(error.code, _response_headers(error.headers), error.read())
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            logger.warning("upstream %s failed: %s", url, error)
            return _json(502, {"error": {"code": "upstream_unavailable", "message": str(error)}})


def _response_headers(headers) -> Dict[str, str]:
    return {k.lower(): v for k, v in headers.items() if k.lower() not in _HOP_BY_HOP}


def _json(status: int, value) -> Reply:
    return Reply(status, {"content-type": "application/json"}, json.dumps(value).encode())


def _provider(url: str) -> str:
    url = url.lower()
    if "openai.azure.com" in url or "cognitiveservices.azure.com" in url:
        return "azure-openai"
    if "services.ai.azure.com" in url:
        return "azure-foundry"
    if "anthropic.com" in url:
        return "anthropic"
    if "bedrock" in url:
        return "aws-bedrock"
    return "openai-compatible"
