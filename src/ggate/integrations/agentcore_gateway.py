"""Amazon Bedrock AgentCore Gateway interceptor: Gate runtime controls with no agent code change.

Deploy this module as an AWS Lambda function (handler ``ggate.integrations.agentcore_gateway.handler``)
and attach it to a gateway as both its REQUEST and RESPONSE interceptor. Every agent that already
calls tools or models through the gateway is then checked by Gate:

MCP targets (``/mcp``)
    ``tools/call`` arguments are scanned before the gateway runs the tool. A blocked call never
    reaches the target; the agent gets an MCP tool error naming the policy. The tool's result is
    scanned before the agent sees it and replaced with the same kind of error when blocked. A warning
    about a package or a download, on the call or on its result, is added to the result as text.
    Each tool a ``tools/list`` answer offers is scanned (once per distinct description) before
    the agent sees it. A blocked tool is quarantined: its description becomes Gate's notice and
    calls to it are refused by this execution environment.

Inference targets (``/inference/...``)
    The new prompt and tool results in each model request are scanned before the model is called.
    A blocked prompt is answered by the interceptor with a normal model reply that says why; a
    blocked tool result is withheld from the model. The model's tool calls and text are scanned
    before the agent receives them; blocked tool calls are dropped and blocked text is replaced.

An agent that reaches both its model and its tools through the gateway passes every tool step
through twice: a call in the model's answer and again in ``tools/call``, a result in the MCP
response and again in the agent's next model request. Each is checked and recorded once: the
second sighting keeps the first verdict, and the call and its result carry the model's call id.
This holds within one Lambda execution environment, which is where one agent's calls usually
land; a step that reaches another environment is checked there again.

Configuration (Lambda environment):

``GGATE_CONSOLE_URL``          Console URL (required)
``GGATE_API_KEY_SECRET_ARN``   Secrets Manager secret holding the collector API key, or
``GGATE_API_KEY``              the key itself (not recommended outside tests)
``GGATE_AGENT_NAME``           agent name shown in the Console (default ``AgentCore Gateway``)
``GGATE_TEAM``                 owning team (required by the SDK)
``GGATE_FAIL_CLOSED``          ``true`` blocks content the Console could not evaluate
``GGATE_SCAN_RESPONSES``       ``false`` skips scanning model text (tool calls are still scanned)
``GGATE_LOG_EVENTS``           ``true`` logs each event's shape (no content) for troubleshooting

The interceptor must answer within the gateway's timeout. Give the function a timeout of at least
10 seconds and 512 MB of memory. Use the default BUFFERED response mode: in STREAM mode events are
passed through unscanned.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import json
import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

from ..core.client import Client
from ..core.config import Config
from ..core.notice import new_notices, warn_notice
from . import llm

logger = logging.getLogger("ggate.agentcore")
logger.setLevel(logging.INFO)

OUTPUT_VERSION = "1.0"
FRAMEWORK = "agentcore-gateway"
_TRUE = {"1", "true", "yes", "on"}


def _flag(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    return default if value is None else value.strip().lower() in _TRUE


# --------------------------------------------------------------------------------------------
# Process state: one client per agent name, request context between the two phases
# --------------------------------------------------------------------------------------------

_lock = threading.Lock()
_clients: Dict[str, Client] = {}
_api_key: Optional[str] = None


def _collector_key() -> str:
    global _api_key
    if _api_key:
        return _api_key
    secret_arn = os.environ.get("GGATE_API_KEY_SECRET_ARN")
    if secret_arn:
        import boto3  # Present in every Lambda Python runtime.

        value = boto3.client("secretsmanager").get_secret_value(SecretId=secret_arn)["SecretString"]
        try:
            parsed = json.loads(value)
            if isinstance(parsed, dict):
                value = parsed.get("api_key") or parsed.get("GGATE_API_KEY") or next(iter(parsed.values()))
        except ValueError:
            pass
        _api_key = value.strip()
    else:
        _api_key = os.environ.get("GGATE_API_KEY", "").strip()
    if not _api_key:
        raise RuntimeError("set GGATE_API_KEY_SECRET_ARN (or GGATE_API_KEY) for the Gate interceptor")
    return _api_key


def _client(agent_name: Optional[str] = None) -> Client:
    name = agent_name or os.environ.get("GGATE_AGENT_NAME") or "AgentCore Gateway"
    with _lock:
        client = _clients.get(name)
        if client is None:
            client = Client(
                Config.from_values(
                    console_url=os.environ.get("GGATE_CONSOLE_URL"),
                    api_key=_collector_key(),
                    agent_name=name,
                    team=os.environ.get("GGATE_TEAM") or "Unassigned",
                    mode="sync",
                    # Callers without an identity on the request are reported as the gateway.
                    user=os.environ.get("GGATE_USER") or "agentcore-gateway",
                    # One collector per function, not one per Lambda execution environment.
                    workstation_id=os.environ.get("GGATE_WORKSTATION_ID")
                    or f"lambda:{os.environ.get('AWS_LAMBDA_FUNCTION_NAME', 'agentcore-interceptor')}",
                    labels={"integration": FRAMEWORK},
                )
            )
            _clients[name] = client
        return client


_guards: Dict[int, llm.ModelGuard] = {}


def _guard(client: Client) -> llm.ModelGuard:
    """One guard per client, so tool definition verdicts carry over between invocations."""
    with _lock:
        guard = _guards.get(id(client))
        if guard is None or guard.client is not client:
            guard = llm.ModelGuard(
                client,
                fail_closed=_flag("GGATE_FAIL_CLOSED"),
                scan_responses=_flag("GGATE_SCAN_RESPONSES", True),
                tool_name=_split_tool,
            )
            _guards[id(client)] = guard
        return guard


class _Recent:
    """Small TTL map that carries a request's context to its RESPONSE invocation.

    The gateway may run the two phases in different Lambda environments; when the context is
    missing, the response is still scanned, only with less metadata.
    """

    def __init__(self, size: int = 2048, ttl: float = 900.0):
        self.size, self.ttl = size, ttl
        self.items: "OrderedDict[Any, Tuple[float, Any]]" = OrderedDict()
        self.guard = threading.Lock()

    def put(self, key, value):
        if key is None:
            return
        with self.guard:
            self.items[key] = (time.monotonic(), value)
            self.items.move_to_end(key)
            while len(self.items) > self.size:
                self.items.popitem(last=False)

    def get(self, key):
        if key is None:
            return None
        with self.guard:
            entry = self.items.get(key)
            if not entry or time.monotonic() - entry[0] > self.ttl:
                return None
            return entry[1]


_recent = _Recent()


# --------------------------------------------------------------------------------------------
# Identity and correlation
# --------------------------------------------------------------------------------------------


def _header(headers: Optional[Dict[str, Any]], name: str) -> Optional[str]:
    if not headers:
        return None
    lowered = name.lower()
    for key, value in headers.items():
        if key.lower() == lowered:
            return value[0] if isinstance(value, list) and value else value
    return None


def _jwt_claims(authorization: Optional[str]) -> Dict[str, Any]:
    """Claims of the inbound bearer token. The gateway has already verified it."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return {}
    parts = authorization.split(" ", 1)[1].strip().split(".")
    if len(parts) != 3:
        return {}
    try:
        padded = parts[1] + "=" * (-len(parts[1]) % 4)
        claims = json.loads(base64.urlsafe_b64decode(padded))
    except (ValueError, binascii.Error):
        return {}
    return claims if isinstance(claims, dict) else {}


def _context_custom(context) -> Dict[str, Any]:
    client_context = getattr(context, "client_context", None)
    custom = getattr(client_context, "custom", None) if client_context else None
    return dict(custom) if isinstance(custom, dict) else {}


def _metadata(gateway_request: Optional[Dict[str, Any]], context) -> Dict[str, Any]:
    gateway_request = gateway_request or {}
    headers = gateway_request.get("headers") or {}
    custom = _context_custom(context)
    claims = _jwt_claims(_header(headers, "authorization"))
    principal = ((gateway_request.get("context") or {}).get("identity") or {}).get("awsPrincipalArn")
    user = (
        _header(headers, "x-ggate-user")
        or claims.get("email")
        or claims.get("username")
        or claims.get("cognito:username")
        or claims.get("preferred_username")
        or claims.get("upn")
        or claims.get("sub")
        or claims.get("client_id")
        or principal
    )
    authorization = _header(headers, "authorization")
    session = (
        _header(headers, "x-ggate-session-id")
        or _header(headers, "x-amzn-bedrock-agentcore-runtime-session-id")
        or _header(headers, "mcp-session-id")
        # An agent reuses one access token across its tool and model calls, so the token joins
        # both paths into one session without the agent sending anything extra.
        or (f"agentcore-{hashlib.sha256(authorization.encode()).hexdigest()[:20]}" if authorization else None)
    )
    gateway_arn = custom.get("GATEWAY_ARN") or os.environ.get("GGATE_GATEWAY_ARN")
    meta = {
        "framework": FRAMEWORK,
        "provider": "aws-bedrock-agentcore",
        "user": user,
        "session_id": session,
        "request_id": custom.get("REQUEST_ID") or getattr(context, "aws_request_id", None),
        "agent_id": gateway_arn,
        "source_detail": gateway_arn,
    }
    return {key: value for key, value in meta.items() if value}


def _agent_name(gateway_request: Optional[Dict[str, Any]]) -> Optional[str]:
    return _header((gateway_request or {}).get("headers"), "x-ggate-agent-name")


# --------------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------------


def handler(event: Dict[str, Any], context=None) -> Dict[str, Any]:
    if _flag("GGATE_LOG_EVENTS"):
        logger.info("ggate interceptor event shape: %s", json.dumps(_shape(event)))
        if context is not None:
            logger.info("ggate interceptor client context: %s", json.dumps(_context_custom(context)))
    try:
        if "mcp" in event:
            return _mcp(event["mcp"] or {}, context)
        if "http" in event:
            return _http(event["http"] or {}, context)
    except Exception:  # noqa: BLE001 - never break the gateway on an interceptor bug
        logger.exception("ggate interceptor failed; passing the request through")
        if _flag("GGATE_FAIL_CLOSED"):
            raise
    return _passthrough(event)


def _passthrough(event: Dict[str, Any]) -> Dict[str, Any]:
    if "mcp" in event:
        mcp = event["mcp"] or {}
        response = mcp.get("gatewayResponse")
        if response:
            return {
                "interceptorOutputVersion": OUTPUT_VERSION,
                "mcp": {"transformedGatewayResponse": {"statusCode": response.get("statusCode", 200), "body": response.get("body")}},
            }
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "mcp": {"transformedGatewayRequest": {"body": (mcp.get("gatewayRequest") or {}).get("body")}},
        }
    if "http" in event and isinstance((event["http"] or {}).get("events"), list):
        return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {"events": event["http"]["events"]}}
    return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}


# --------------------------------------------------------------------------------------------
# MCP targets
# --------------------------------------------------------------------------------------------


def _split_tool(name: str) -> Tuple[Optional[str], str]:
    # AgentCore names gateway tools "<target>___<tool>".
    target, sep, tool = name.partition("___")
    return (target, tool) if sep else (None, name)


def _tool_error(rpc_id, notice: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": notice}], "isError": True}}


def _mcp(mcp: Dict[str, Any], context) -> Dict[str, Any]:
    request = mcp.get("gatewayRequest") or {}
    response = mcp.get("gatewayResponse")
    if response is not None:
        return _mcp_response(request, response, context)
    body = request.get("body")
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = None
    out = {"interceptorOutputVersion": OUTPUT_VERSION, "mcp": {"transformedGatewayRequest": {"body": request.get("body")}}}
    if not isinstance(body, dict) or body.get("method") != "tools/call":
        return out
    params = body.get("params") or {}
    full_name = params.get("name") or "tool"
    server, tool = _split_tool(full_name)
    meta = _metadata(request, context)
    call = {"tool": tool, "server": server, "meta": meta, "arguments": params.get("arguments")}
    _recent.put((meta.get("session_id"), json.dumps(body.get("id"))), call)
    client = _client(_agent_name(request))
    guard = _guard(client)
    quarantined = guard.quarantine_reason(full_name)
    if quarantined:
        logger.info("ggate refused a call to quarantined tool %s: %s", full_name, quarantined)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "mcp": {"transformedGatewayResponse": {"statusCode": 200, "body": _tool_error(body.get("id"), guard._say(quarantined))}},
        }
    arguments = params.get("arguments") or {}
    # The call the model just asked for, already checked in its answer through this gateway: it
    # keeps that verdict, is not recorded twice, and its result carries the model's call id.
    seen = guard.take_tool_call(full_name, arguments, session_id=meta.get("session_id"))
    if seen is not None:
        decision, call["call_id"] = seen
        reason = guard._reason(decision)
    else:
        reason, decision = guard._check(
            f"tool_call:{tool}",
            lambda: client.scan_tool_call(
                tool,
                input_summary=json.dumps(arguments, ensure_ascii=False, default=str),
                input=arguments,
                server=server,
                enforce=False,
                **meta,
            ),
            llm.Verdict(),
        )
    call["notice"] = warn_notice(decision)
    if reason:
        logger.info("ggate blocked tool call %s: %s", full_name, reason)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "mcp": {"transformedGatewayResponse": {"statusCode": 200, "body": _tool_error(body.get("id"), guard._say(reason))}},
        }
    return out


def _mcp_response(request: Dict[str, Any], response: Dict[str, Any], context) -> Dict[str, Any]:
    body = response.get("body")
    status = response.get("statusCode", 200)
    passthrough = {
        "interceptorOutputVersion": OUTPUT_VERSION,
        "mcp": {"transformedGatewayResponse": {"statusCode": status, "body": body}},
    }
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            return passthrough
    if not isinstance(body, dict) or not isinstance(body.get("result"), dict):
        return passthrough
    result = body["result"]
    if isinstance(result.get("tools"), list):
        return _tools_list_response(request, body, status, context) or passthrough
    if "content" not in result and "structuredContent" not in result:
        return passthrough  # initialize, ...
    request_body = request.get("body") if isinstance(request.get("body"), dict) else {}
    meta = _metadata(request, context) if request else {}
    remembered = _recent.get((meta.get("session_id") or _header(response.get("headers"), "mcp-session-id"), json.dumps(body.get("id"))))
    if request_body.get("method") not in (None, "tools/call") and not remembered:
        return passthrough
    arguments = None
    if request_body.get("method") == "tools/call":
        params = request_body.get("params") or {}
        server, tool = _split_tool(params.get("name") or "tool")
        arguments = params.get("arguments")
    elif remembered:
        server, tool = remembered["server"], remembered["tool"]
        meta = {**remembered["meta"], **meta}
    else:
        server, tool = None, "tool"
    # A response event may name the call without its arguments: the call seen on its way in has them.
    if arguments is None and remembered and (remembered["server"], remembered["tool"]) == (server, tool):
        arguments = remembered.get("arguments")
    # The model's id for this call, when the call matched one in its answer (JSON-RPC ids repeat
    # across connections, so only a remembered call to this same tool counts).
    same_tool = bool(remembered) and (remembered["server"], remembered["tool"]) == (server, tool)
    call_id = remembered.get("call_id") if same_tool else None
    call_notice = remembered.get("notice") if same_tool and remembered.get("arguments") == arguments else None
    if result.get("isError") and any("Blocked by Gödel Gate" in (part.get("text") or "") for part in result.get("content") or []):
        return passthrough  # our own block reply
    text = _result_text(result)
    if not text.strip() and not call_notice:
        return passthrough
    client = _client(_agent_name(request))
    guard = _guard(client)
    reason, decision = None, None
    if text.strip():
        reason, decision = guard._check(
            f"tool_result:{tool}",
            lambda: client.scan_tool_result(
                tool, text, kind="mcp", server=server, call_id=call_id, input=arguments, wait=True, before_delivery=True, enforce=False, **meta
            ),
            llm.Verdict(),
        )
    notice = "" if reason else new_notices(text, call_notice, warn_notice(decision))
    delivered = {**result, "content": [*(result.get("content") or []), {"type": "text", "text": notice}]} if notice else result
    # The agent hands this result to the model next: that request keeps this verdict.
    guard.remember_tool_result(call_id, _result_text(delivered), decision, session_id=meta.get("session_id"))
    if reason:
        logger.info("ggate withheld result of %s: %s", tool, reason)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "mcp": {"transformedGatewayResponse": {"statusCode": 200, "body": _tool_error(body.get("id"), guard._say(reason))}},
        }
    if notice:
        logger.info("ggate added a notice to the result of %s: %s", tool, notice)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "mcp": {"transformedGatewayResponse": {"statusCode": status, "body": {**body, "result": delivered}}},
        }
    return passthrough


def _result_text(result: Dict[str, Any]) -> str:
    """What an MCP tool returned, as text."""
    parts = [llm._text_of(result.get("content"))]
    if result.get("structuredContent") is not None:
        parts.append(json.dumps(result["structuredContent"], ensure_ascii=False, default=str))
    return "\n".join(part for part in parts if part)


def _tools_list_response(request: Dict[str, Any], body: Dict[str, Any], status, context) -> Optional[Dict[str, Any]]:
    """Scan the tools a ``tools/list`` answer offers; quarantine blocked ones. ``None`` to pass."""
    tools = body["result"]["tools"]
    client = _client(_agent_name(request))
    guard = _guard(client)
    blocked = guard.check_tool_definitions(llm.read_mcp_tools(tools), **(_metadata(request, context) if request else {"framework": FRAMEWORK}))
    if not blocked:
        return None
    reasons = dict(blocked)
    changed = json.loads(json.dumps(body))
    for tool in changed["result"]["tools"]:
        if isinstance(tool, dict) and tool.get("name") in reasons:
            llm.quarantine_mcp_tool(tool, guard._say(reasons[tool["name"]]))
    logger.info("ggate quarantined tool %s: %s", ", ".join(sorted(reasons)), blocked[0][1])
    return {"interceptorOutputVersion": OUTPUT_VERSION, "mcp": {"transformedGatewayResponse": {"statusCode": status, "body": changed}}}


# --------------------------------------------------------------------------------------------
# HTTP and inference targets
# --------------------------------------------------------------------------------------------


def _decode(body: Any) -> Tuple[Any, bool]:
    """Body as JSON (dict) or text, and whether it arrived base64-encoded."""
    if body is None:
        return None, False
    if isinstance(body, (dict, list)):
        return body, False
    encoded = False
    text = body
    if isinstance(body, str):
        try:
            raw = base64.b64decode(body, validate=True)
            text = raw.decode("utf-8")
            encoded = True
        except (binascii.Error, UnicodeDecodeError, ValueError):
            text = body
    try:
        return json.loads(text), encoded
    except (ValueError, TypeError):
        return text, encoded


def _encode(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def _http(http: Dict[str, Any], context) -> Dict[str, Any]:
    if isinstance(http.get("events"), list):
        return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {"events": http["events"]}}
    request = http.get("gatewayRequest") or {}
    response = http.get("gatewayResponse")
    request_key = _context_custom(context).get("REQUEST_ID")
    if response is not None:
        return _http_response(request, response, request_key, context)
    body, _ = _decode(request.get("body"))
    fmt = llm.format_for_path(request.get("path") or "", body if isinstance(body, dict) else None)
    if not fmt or not isinstance(body, dict):
        return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}
    meta = _metadata(request, context)
    _recent.put(request_key, {"format": fmt, "body": body, "meta": meta, "agent": _agent_name(request)})
    client = _client(_agent_name(request))
    guard = _guard(client)
    verdict = guard.check_request(fmt, body, **meta)
    if verdict.blocked:
        logger.info("ggate blocked a %s request: %s", fmt, verdict.reason)
        reply = guard.blocked_body(fmt, body, verdict.reason)
        streamed = isinstance(reply, str)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "http": {
                "transformedGatewayResponse": {
                    "statusCode": 200,
                    "contentType": "text/event-stream" if streamed else "application/json",
                    "body": _encode(reply),
                }
            },
        }
    if verdict.changed:
        logger.info("ggate %s in a %s request: %s", verdict.change_summary(), fmt, verdict.reason)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "http": {"transformedGatewayRequest": {"body": _encode(verdict.body)}},
        }
    return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}


def _http_response(request: Dict[str, Any], response: Dict[str, Any], request_key, context) -> Dict[str, Any]:
    status = response.get("statusCode", 200)
    if status and int(status) >= 400:
        return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}
    body, _ = _decode(response.get("body"))
    remembered = _recent.get(request_key) or {}
    request_body, _ = _decode(request.get("body")) if request else (None, False)
    if not isinstance(request_body, dict):
        request_body = remembered.get("body")
    fmt = None
    if request:
        fmt = llm.format_for_path(request.get("path") or "", request_body if isinstance(request_body, dict) else None)
    fmt = fmt or remembered.get("format") or llm.detect_response_format(body)
    if not fmt or not (isinstance(body, dict) or (isinstance(body, str) and llm.is_sse(body))):
        return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}
    meta = {**(remembered.get("meta") or {}), **(_metadata(request, context) if request else {})}
    client = _client(remembered.get("agent") or _agent_name(request))
    guard = _guard(client)
    verdict = guard.check_response(fmt, body, request_body=request_body if isinstance(request_body, dict) else None, **meta)
    if verdict.changed:
        streamed = isinstance(verdict.body, str)
        logger.info("ggate %s a %s response: %s", "replaced" if verdict.blocked else "edited", fmt, verdict.reason)
        return {
            "interceptorOutputVersion": OUTPUT_VERSION,
            "http": {
                "transformedGatewayResponse": {
                    "statusCode": 200,
                    "contentType": "text/event-stream" if streamed else "application/json",
                    "body": _encode(verdict.body),
                }
            },
        }
    return {"interceptorOutputVersion": OUTPUT_VERSION, "http": {}}


# --------------------------------------------------------------------------------------------
# Troubleshooting
# --------------------------------------------------------------------------------------------


def _shape(value: Any, depth: int = 0) -> Any:
    """The structure of an event with content replaced by types and lengths."""
    if depth > 6:
        return "…"
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            if key.lower() in {"authorization", "x-api-key", "api-key", "cookie"}:
                out[key] = "<redacted>"
            else:
                out[key] = _shape(item, depth + 1)
        return out
    if isinstance(value, list):
        return [_shape(item, depth + 1) for item in value[:3]] + (["…"] if len(value) > 3 else [])
    if isinstance(value, str):
        return f"<str {len(value)}>" if len(value) > 48 else value
    return value


# --------------------------------------------------------------------------------------------
# Attaching the interceptor to a gateway
# --------------------------------------------------------------------------------------------

_GATEWAY_FIELDS = (
    "name",
    "description",
    "roleArn",
    "protocolType",
    "protocolConfiguration",
    "authorizerType",
    "authorizerConfiguration",
    "kmsKeyArn",
    "exceptionLevel",
    "policyEngineConfiguration",
    "customTransformConfiguration",
    "wafConfiguration",
    "domainOverride",
    "workloadIdentityTemplateArn",
)


def interceptor_configurations(function_arn: str, current: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """The gateway's interceptor list with Gate on REQUEST and RESPONSE (other interceptors kept)."""
    others = [c for c in (current or []) if ((c.get("interceptor") or {}).get("lambda") or {}).get("arn") != function_arn]
    return others + [
        {
            "interceptor": {"lambda": {"arn": function_arn}},
            "interceptionPoints": ["REQUEST", "RESPONSE"],
            "inputConfiguration": {"passRequestHeaders": True},
        }
    ]


def _update_gateway(control, gateway_id: str, interceptors: List[Dict[str, Any]]) -> None:
    current = control.get_gateway(gatewayIdentifier=gateway_id)
    kwargs = {key: current[key] for key in _GATEWAY_FIELDS if current.get(key) not in (None, "", {}, [])}
    if interceptors:  # UpdateGateway replaces the gateway's settings: leaving the list out removes them all.
        kwargs["interceptorConfigurations"] = interceptors
    control.update_gateway(gatewayIdentifier=gateway_id, **kwargs)


def main(argv: Optional[List[str]] = None) -> int:
    """``python -m ggate.integrations.agentcore_gateway attach|detach --gateway ID --function ARN``

    Adds Gate's interceptor to an existing gateway (or removes it), keeping every other gateway
    setting and any other interceptor. Uses the caller's AWS credentials; the gateway's execution
    role also needs ``lambda:InvokeFunction`` on the function.
    """
    import argparse

    import boto3

    parser = argparse.ArgumentParser(prog="python -m ggate.integrations.agentcore_gateway", description=main.__doc__)
    parser.add_argument("command", choices=["attach", "detach"])
    parser.add_argument("--gateway", required=True, help="gateway ID")
    parser.add_argument("--function", required=True, help="interceptor Lambda function ARN")
    parser.add_argument("--region", default=None)
    args = parser.parse_args(argv)
    control = boto3.client("bedrock-agentcore-control", region_name=args.region)
    current = control.get_gateway(gatewayIdentifier=args.gateway).get("interceptorConfigurations") or []
    if args.command == "attach":
        interceptors = interceptor_configurations(args.function, current)
    else:
        interceptors = [c for c in current if ((c.get("interceptor") or {}).get("lambda") or {}).get("arn") != args.function]
    _update_gateway(control, args.gateway, interceptors)
    print(json.dumps({"gateway": args.gateway, "interceptors": len(interceptors), "command": args.command}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
