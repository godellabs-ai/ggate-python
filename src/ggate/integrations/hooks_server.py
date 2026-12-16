"""``ggate-hooks``: one small HTTP service for the Gate hooks that need an endpoint.

    /model/...                       scanning model gateway (see :mod:`.model_gateway`)
    /copilot-studio/validate         Copilot Studio threat detection (see :mod:`.copilot_studio`)
    /copilot-studio/analyze-tool-execution
    /health                          liveness

Each part runs when its settings are present. Common settings are the SDK's (``GGATE_CONSOLE_URL``,
``GGATE_API_KEY`` or ``GGATE_API_KEY_FILE``, ``GGATE_TEAM``) plus:

``GGATE_HOOKS_LISTEN``   ``host:port`` to listen on (default ``0.0.0.0:8080``)
``GGATE_AGENT_NAME``     agent name for scans whose caller does not send ``x-ggate-agent-name``

Run it behind TLS (a load balancer, Azure Container Apps ingress, App Service, nginx). Requests are
handled on threads; scans wait for the Console, so size the host for concurrent model calls.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, Optional

from . import llm
from .copilot_studio import CopilotConfig, CopilotStudioWebhook
from .model_gateway import GatewayConfig, ModelGateway

logger = logging.getLogger("ggate.hooks")

_MAX_BODY = 32 * 1024 * 1024


class Hooks:
    def __init__(self, gateway: Optional[ModelGateway], copilot: Optional[CopilotStudioWebhook]):
        self.gateway = gateway
        self.copilot = copilot


def _guards(default_agent: str):
    from ..core.client import Client
    from ..core.config import Config

    lock = threading.Lock()
    guards: Dict[str, llm.ModelGuard] = {}
    fail_closed = os.environ.get("GGATE_FAIL_CLOSED", "").lower() in {"1", "true", "yes", "on"}

    def guard_for(agent_name: Optional[str], framework_label: str = "hooks") -> llm.ModelGuard:
        name = (agent_name or default_agent).strip()[:200]
        with lock:
            guard = guards.get(name)
            if guard is None:
                client = Client(
                    Config.from_values(
                        agent_name=name,
                        team=os.environ.get("GGATE_TEAM") or "Unassigned",
                        mode="sync",
                        user=os.environ.get("GGATE_USER") or "ggate-hooks",
                        workstation_id=os.environ.get("GGATE_WORKSTATION_ID") or f"ggate-hooks:{os.uname().nodename}",
                        labels={"integration": "ggate-hooks"},
                    )
                )
                guard = llm.ModelGuard(client, fail_closed=fail_closed)
                guards[name] = guard
            return guard

    return guard_for


def build() -> Hooks:
    gateway_config = GatewayConfig.from_env()
    copilot_config = CopilotConfig.from_env()
    if gateway_config is None and copilot_config is None:
        raise SystemExit("ggate-hooks: set GGATE_MODEL_UPSTREAM_URL and/or GGATE_COPILOT_TENANT_IDS")
    gateway = None
    copilot = None
    if gateway_config:
        gateway = ModelGateway(gateway_config, _guards(os.environ.get("GGATE_AGENT_NAME") or "Model gateway agents"))
    if copilot_config:
        copilot = CopilotStudioWebhook(
            copilot_config, _guards(os.environ.get("GGATE_COPILOT_AGENT_NAME") or "Copilot Studio agents")
        )
    return Hooks(gateway, copilot)


def handler_class(hooks: Hooks):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "ggate-hooks"

        def log_message(self, fmt, *args):  # route access logs through logging
            logger.debug("%s %s", self.address_string(), fmt % args)

        def _body(self) -> bytes:
            length = int(self.headers.get("content-length") or 0)
            if length > _MAX_BODY:
                raise ValueError("request too large")
            return self.rfile.read(length) if length else b""

        def _send(self, status: int, headers: Dict[str, str], body: bytes) -> None:
            self.send_response(status)
            for key, value in headers.items():
                if key.lower() not in ("content-length", "transfer-encoding", "connection"):
                    self.send_header(key, value)
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, status: int, value) -> None:
            self._send(status, {"content-type": "application/json"}, json.dumps(value).encode())

        def _route(self) -> None:
            path = self.path.split("?", 1)[0]
            try:
                body = self._body()
            except ValueError:
                return self._json(413, {"error": "request too large"})
            headers = {k.lower(): v for k, v in self.headers.items()}
            if path in ("/health", "/healthz"):
                return self._json(200, {"status": "ok", "model_gateway": bool(hooks.gateway), "copilot_studio": bool(hooks.copilot)})
            if hooks.copilot and path.rstrip("/") in ("/copilot-studio/validate", "/copilot-studio/analyze-tool-execution"):
                if self.command != "POST":
                    return self._json(405, {"error": "use POST"})
                if path.rstrip("/").endswith("/validate"):
                    status, value = hooks.copilot.validate(headers)
                else:
                    status, value = hooks.copilot.analyze(headers, body)
                return self._json(status, value)
            if hooks.gateway and (path == hooks.gateway.prefix or path.startswith(hooks.gateway.prefix + "/")):
                reply = hooks.gateway.handle(self.command, self.path, headers, body)
                return self._send(reply.status, reply.headers, reply.body)
            return self._json(404, {"error": "not found"})

        def do_GET(self):
            self._route()

        def do_POST(self):
            self._route()

        def do_DELETE(self):
            self._route()

        def do_HEAD(self):
            self._route()

    return Handler


def main(argv=None) -> int:
    logging.basicConfig(level=os.environ.get("GGATE_LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s", stream=sys.stderr)
    hooks = build()
    listen = os.environ.get("GGATE_HOOKS_LISTEN", "0.0.0.0:8080")
    host, _, port = listen.rpartition(":")
    server = ThreadingHTTPServer((host or "0.0.0.0", int(port)), handler_class(hooks))
    server.daemon_threads = True
    logger.info(
        "ggate-hooks listening on %s (model gateway: %s, Copilot Studio: %s)",
        listen,
        "on" if hooks.gateway else "off",
        "on" if hooks.copilot else "off",
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
