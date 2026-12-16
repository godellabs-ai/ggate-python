"""Microsoft Copilot Studio external threat detection, answered by Gödel Gate.

A Power Platform administrator registers this endpoint for an environment (Power Platform admin
center > Security > Threat detection > Additional threat detection). From then on every generative
agent in that environment asks it before invoking a tool, with no change to the agents:

``POST {base}/validate?api-version=2025-05-01``
    Health check made when the administrator saves the setting.
``POST {base}/analyze-tool-execution?api-version=2025-05-01``
    The planned tool call, the user's message and the chat so far. Gate scans the tool call (and the
    user message and earlier tool outputs once per conversation) and answers ``blockAction``.

Copilot Studio waits at most one second and treats no answer as "allow" unless the environment is
set to block on errors. The handler therefore answers within ``GGATE_COPILOT_DEADLINE_MS``
(default 850 ms) with what the Console has decided by then.

Requests carry a Microsoft Entra ID token obtained by the customer's app registration through a
federated identity credential. Configure who may call:

``GGATE_COPILOT_TENANT_IDS``  comma-separated Entra tenant IDs allowed to call (required)
``GGATE_COPILOT_AUDIENCES``   accepted ``aud`` values, normally the endpoint's base URL (required)
``GGATE_COPILOT_APP_IDS``     optional allow list of calling app (client) IDs (``appid``/``azp``)

Token validation needs ``PyJWT[crypto]`` (``pip install "ggate[hooks]"``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from . import llm

logger = logging.getLogger("ggate.copilot_studio")

FRAMEWORK = "copilot-studio"
_SCANS = ThreadPoolExecutor(max_workers=32, thread_name_prefix="ggate-copilot")


class AuthError(Exception):
    pass


@dataclass
class CopilotConfig:
    tenant_ids: List[str]
    audiences: List[str]
    app_ids: List[str] = field(default_factory=list)
    deadline: float = 0.85
    fail_closed: bool = False
    #: For tests only: a ``jwt.PyJWKClient``-like object.
    jwks_client: Any = None

    @classmethod
    def from_env(cls) -> Optional["CopilotConfig"]:
        tenants = _list("GGATE_COPILOT_TENANT_IDS")
        if not tenants:
            return None
        audiences = _list("GGATE_COPILOT_AUDIENCES")
        if not audiences:
            raise ValueError("GGATE_COPILOT_AUDIENCES is required with GGATE_COPILOT_TENANT_IDS")
        return cls(
            tenant_ids=[t.lower() for t in tenants],
            audiences=audiences,
            app_ids=[a.lower() for a in _list("GGATE_COPILOT_APP_IDS")],
            deadline=int(os.environ.get("GGATE_COPILOT_DEADLINE_MS", "850")) / 1000,
            fail_closed=os.environ.get("GGATE_FAIL_CLOSED", "").lower() in {"1", "true", "yes", "on"},
        )


def _list(name: str) -> List[str]:
    return [item.strip() for item in os.environ.get(name, "").split(",") if item.strip()]


class _Seen:
    """Remembers what was already scanned in a conversation, so each message is scanned once."""

    def __init__(self, size: int = 20000, ttl: float = 6 * 3600):
        self.size, self.ttl = size, ttl
        self.items: "OrderedDict[str, float]" = OrderedDict()
        self.lock = threading.Lock()

    def first(self, key: str) -> bool:
        now = time.monotonic()
        with self.lock:
            seen = self.items.get(key)
            if seen and now - seen < self.ttl:
                return False
            self.items[key] = now
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)
            return True


class CopilotStudioWebhook:
    def __init__(self, config: CopilotConfig, guard_for):
        self.config = config
        self.guard_for = guard_for
        self.seen = _Seen()
        self._jwks: Dict[str, Any] = {}
        self._jwks_lock = threading.Lock()

    # -- authentication ---------------------------------------------------------------------

    def _jwks_for(self, tenant: str):
        if self.config.jwks_client is not None:
            return self.config.jwks_client
        with self._jwks_lock:
            client = self._jwks.get(tenant)
            if client is None:
                import jwt

                client = jwt.PyJWKClient(
                    f"https://login.microsoftonline.com/{tenant}/discovery/v2.0/keys", cache_keys=True, lifespan=3600
                )
                self._jwks[tenant] = client
            return client

    def authenticate(self, authorization: Optional[str]) -> Dict[str, Any]:
        try:
            import jwt
        except ImportError as exc:  # pragma: no cover - packaging error, reported to the operator
            raise AuthError('token validation needs PyJWT: pip install "ggate[hooks]"') from exc
        if not authorization or not authorization.lower().startswith("bearer "):
            raise AuthError("missing bearer token")
        token = authorization[7:].strip()
        try:
            unverified = jwt.decode(token, options={"verify_signature": False})
        except jwt.PyJWTError as exc:
            raise AuthError(f"malformed token: {exc}") from exc
        tenant = str(unverified.get("tid") or "").lower()
        if tenant not in self.config.tenant_ids:
            raise AuthError("tenant not allowed")
        key = self._jwks_for(tenant).get_signing_key_from_jwt(token).key
        issuers = [f"https://login.microsoftonline.com/{tenant}/v2.0", f"https://sts.windows.net/{tenant}/"]
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                audience=self.config.audiences,
                issuer=issuers,
                options={"require": ["exp", "iat", "aud", "iss"]},
                leeway=60,
            )
        except jwt.PyJWTError as exc:
            raise AuthError(f"invalid token: {exc}") from exc
        app = str(claims.get("appid") or claims.get("azp") or "").lower()
        if self.config.app_ids and app not in self.config.app_ids:
            raise AuthError("calling app not allowed")
        return claims

    # -- endpoints --------------------------------------------------------------------------

    def validate(self, headers: Dict[str, str]) -> Tuple[int, Dict[str, Any]]:
        try:
            self.authenticate(headers.get("authorization"))
        except AuthError as exc:
            return 401, {"errorCode": 2003, "message": str(exc), "httpStatus": 401}
        return 200, {"isSuccessful": True, "status": "OK"}

    def analyze(self, headers: Dict[str, str], body: bytes) -> Tuple[int, Dict[str, Any]]:
        started = time.monotonic()
        try:
            claims = self.authenticate(headers.get("authorization"))
        except AuthError as exc:
            return 401, {"errorCode": 2003, "message": str(exc), "httpStatus": 401}
        try:
            request = json.loads(body)
        except ValueError:
            return 400, {"errorCode": 1001, "message": "request body is not JSON", "httpStatus": 400}
        missing = [name for name in ("plannerContext", "toolDefinition", "inputValues", "conversationMetadata") if name not in request]
        if missing:
            return 400, {"errorCode": 1001, "message": f"Missing required field: {missing[0]}", "httpStatus": 400}
        decision = self._decide(request, claims, started)
        return 200, decision

    def _decide(self, request: Dict[str, Any], claims: Dict[str, Any], started: float) -> Dict[str, Any]:
        metadata = request.get("conversationMetadata") or {}
        agent = metadata.get("agent") or {}
        user = metadata.get("user") or {}
        conversation = metadata.get("conversationId") or "copilot-studio"
        tool = request.get("toolDefinition") or {}
        planner = request.get("plannerContext") or {}
        meta = {
            "framework": FRAMEWORK,
            "provider": "microsoft-copilot-studio",
            "session_id": conversation,
            "conversation_id": conversation,
            "user": user.get("id") or claims.get("oid"),
            "agent_id": agent.get("id"),
            "request_id": metadata.get("planStepId") or metadata.get("planId"),
            "source_detail": f"environment {agent.get('environmentId')}" if agent.get("environmentId") else None,
        }
        guard: llm.ModelGuard = self.guard_for(None)
        client = guard.client
        jobs: List[Tuple[str, Any]] = []
        tool_name = tool.get("name") or tool.get("id") or "tool"
        arguments = json.dumps(request.get("inputValues") or {}, ensure_ascii=False, default=str)
        jobs.append(
            (
                "tool_call",
                lambda: client.scan_tool_call(
                    tool_name,
                    input_summary=arguments,
                    server=tool.get("type") or "copilot-studio",
                    enforce=False,
                    **meta,
                ),
            )
        )
        message = planner.get("userMessage") or ""
        if message.strip() and self.seen.first(_key(conversation, "prompt", message)):
            jobs.append(("prompt", lambda: client.scan_prompt(message, enforce=False, **meta)))
        outputs = planner.get("previousToolOutputs") or planner.get("previousToolsOutputs") or []
        for output in outputs if isinstance(outputs, list) else [outputs]:
            text = _output_text(output.get("outputs"))
            name = output.get("toolName") or output.get("toolId") or "tool"
            if text.strip() and self.seen.first(_key(conversation, "result", name, output.get("timestamp"), text)):
                jobs.append(
                    (
                        "tool_result",
                        lambda name=name, text=text: client.scan_tool_result(
                            name, text, wait=True, before_delivery=True, enforce=False, **meta
                        ),
                    )
                )
        verdict = llm.Verdict()
        futures = [(label, _SCANS.submit(guard._decide, label, job, verdict)) for label, job in jobs]
        remaining = max(0.05, self.config.deadline - (time.monotonic() - started))
        deadline = time.monotonic() + remaining
        for label, future in futures:
            try:
                reason = future.result(timeout=max(0.0, deadline - time.monotonic()))
            except FutureTimeout:
                logger.warning("Copilot Studio %s scan missed the %.0f ms deadline", label, self.config.deadline * 1000)
                if self.config.fail_closed:
                    return _block(5040, "Gödel Gate could not check this action in time")
                continue
            if reason:
                logger.info("blocked Copilot Studio tool %s (%s): %s", tool_name, label, reason)
                return _block(_REASON_CODES.get(label, 4000), reason)
        return {"blockAction": False}


_REASON_CODES = {"tool_call": 4031, "prompt": 4032, "tool_result": 4033}


def _block(code: int, reason: str) -> Dict[str, Any]:
    return {"blockAction": True, "reasonCode": code, "reason": f"Blocked by Gödel Gate: {reason}"[:1000]}


def _key(*parts: Any) -> str:
    return hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()


def _output_text(outputs: Any) -> str:
    if outputs is None:
        return ""
    if isinstance(outputs, dict):
        outputs = [outputs]
    texts = []
    for output in outputs if isinstance(outputs, list) else [outputs]:
        if isinstance(output, dict):
            value = output.get("value")
            texts.append(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str))
        else:
            texts.append(str(output))
    return "\n".join(t for t in texts if t)
