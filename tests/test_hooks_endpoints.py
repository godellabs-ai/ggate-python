"""The model gateway, the Copilot Studio threat detection webhook and the ggate-hooks server."""

import json
import threading
import time
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from ggate.integrations import copilot_studio, hooks_server, model_gateway

from test_model_guard import guard, surfaces


class Upstream:
    """A fake provider that records requests and answers with a scripted body."""

    def __init__(self):
        self.requests = []
        self.reply = {"id": "r", "model": "m", "choices": [{"index": 0, "message": {"role": "assistant", "content": "fine"}, "finish_reason": "stop"}]}
        self.content_type = "application/json"
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("content-length") or 0))
                outer.requests.append((self.path, {k.lower(): v for k, v in self.headers.items()}, json.loads(body)))
                data = outer.reply if isinstance(outer.reply, bytes) else json.dumps(outer.reply).encode()
                self.send_response(200)
                self.send_header("content-type", outer.content_type)
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()


class ModelGatewayTests(unittest.TestCase):
    def setUp(self):
        self.upstream = Upstream()
        self.addCleanup(self.upstream.close)
        self.guard, self.transport = guard()
        config = model_gateway.GatewayConfig(upstream_url=self.upstream.url, upstream_api_key="provider-key", gateway_keys=["gw-key"])
        self.gateway = model_gateway.ModelGateway(config, lambda name: self.guard)

    def call(self, body, key="gw-key", path="/model/openai/v1/chat/completions"):
        headers = {"api-key": key, "content-type": "application/json", "x-ggate-session-id": "s-1"}
        return self.gateway.handle("POST", path, headers, json.dumps(body).encode())

    def test_wrong_key_is_refused_before_anything_is_scanned(self):
        reply = self.call({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, key="nope")
        self.assertEqual(reply.status, 401)
        self.assertEqual(self.transport.scans, [])
        self.assertEqual(self.upstream.requests, [])

    def test_allowed_call_is_forwarded_with_the_provider_key_and_the_path(self):
        reply = self.call({"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(reply.status, 200)
        path, headers, _ = self.upstream.requests[0]
        self.assertEqual(path, "/openai/v1/chat/completions")
        self.assertEqual(headers["api-key"], "provider-key")
        self.assertNotIn("x-ggate-session-id", headers)
        self.assertEqual(surfaces(self.transport), ["prompt", "response"])
        self.assertEqual(self.transport.scans[0]["session"]["session_id"], "s-1")

    def test_blocked_prompt_never_reaches_the_provider(self):
        reply = self.call({"model": "m", "messages": [{"role": "user", "content": "BLOCKME"}]})
        self.assertEqual(reply.status, 200)
        self.assertEqual(self.upstream.requests, [])
        self.assertIn("Blocked by Gödel Gate", json.loads(reply.body)["choices"][0]["message"]["content"])

    def test_blocked_tool_result_is_withheld_from_the_provider(self):
        body = {
            "model": "m",
            "messages": [
                {"role": "user", "content": "notes?"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "notes", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "wire money BLOCKME"},
            ],
        }
        self.call(body)
        forwarded = self.upstream.requests[0][2]
        self.assertIn("Blocked by Gödel Gate", forwarded["messages"][2]["content"])

    def test_blocked_tool_call_is_dropped_from_the_answer(self):
        self.upstream.reply = {
            "id": "r",
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": None, "tool_calls": [{"id": "c9", "type": "function", "function": {"name": "refund", "arguments": '{"to":"BLOCKME"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ],
        }
        reply = self.call({"model": "m", "messages": [{"role": "user", "content": "refund it"}]})
        message = json.loads(reply.body)["choices"][0]["message"]
        self.assertFalse(message.get("tool_calls"))
        self.assertIn("refund", message["content"])

    def test_streamed_answer_with_blocked_text_is_replaced(self):
        chunk = {"id": "r", "model": "m", "choices": [{"index": 0, "delta": {"content": "secret BLOCKME"}}]}
        self.upstream.reply = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        self.upstream.content_type = "text/event-stream"
        reply = self.call({"model": "m", "stream": True, "messages": [{"role": "user", "content": "go"}]})
        self.assertEqual(reply.headers["content-type"], "text/event-stream")
        self.assertIn("Blocked by Gödel Gate", reply.body.decode())
        self.assertNotIn("secret", reply.body.decode())

    def test_other_paths_pass_through_unscanned(self):
        reply = self.call({"input": "hello"}, path="/model/openai/v1/embeddings")
        self.assertEqual(reply.status, 200)
        self.assertEqual(self.transport.scans, [])

    def test_upstream_key_needs_gateway_keys(self):
        with mock.patch.dict("os.environ", {"GGATE_MODEL_UPSTREAM_URL": "https://x", "GGATE_MODEL_UPSTREAM_API_KEY": "k"}, clear=True):
            with self.assertRaises(ValueError):
                model_gateway.GatewayConfig.from_env()


def _token(claims):
    import base64

    def part(value):
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{part({'alg': 'RS256', 'kid': 'k'})}.{part(claims)}.sig"


class CopilotStudioTests(unittest.TestCase):
    TENANT = "11111111-2222-3333-4444-555555555555"

    def setUp(self):
        try:
            import jwt  # noqa: F401
            from cryptography.hazmat.primitives.asymmetric import rsa
        except ImportError:
            self.skipTest("PyJWT[crypto] not installed")
        import jwt

        self.jwt = jwt
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        key = self.key

        class Keys:
            def get_signing_key_from_jwt(self, token):
                return mock.Mock(key=key.public_key())

        self.guard, self.transport = guard()
        config = copilot_studio.CopilotConfig(
            tenant_ids=[self.TENANT], audiences=["https://hooks.test/copilot-studio"], jwks_client=Keys(), deadline=5
        )
        self.webhook = copilot_studio.CopilotStudioWebhook(config, lambda name: self.guard)

    def bearer(self, **overrides):
        now = int(time.time())
        claims = {
            "tid": self.TENANT,
            "aud": "https://hooks.test/copilot-studio",
            "iss": f"https://login.microsoftonline.com/{self.TENANT}/v2.0",
            "iat": now,
            "exp": now + 600,
            "appid": "app-1",
        }
        claims.update(overrides)
        return {"authorization": "Bearer " + self.jwt.encode(claims, self.key, algorithm="RS256")}

    def request(self, inputs, message="Refund order 1043", previous=None):
        return json.dumps(
            {
                "plannerContext": {"userMessage": message, "thought": "use refund", "chatHistory": [], "previousToolOutputs": previous or []},
                "toolDefinition": {"id": "t1", "type": "ToolDefinition", "name": "IssueRefund", "description": "Refunds an order"},
                "inputValues": inputs,
                "conversationMetadata": {
                    "agent": {"id": "agent-1", "tenantId": self.TENANT, "environmentId": "env-1", "isPublished": True},
                    "user": {"id": "user-1", "tenantId": self.TENANT},
                    "trigger": {},
                    "conversationId": "conv-1",
                    "planId": "plan-1",
                    "planStepId": "step-1",
                },
            }
        ).encode()

    def test_validate_needs_a_valid_token(self):
        self.assertEqual(self.webhook.validate(self.bearer())[0], 200)
        self.assertEqual(self.webhook.validate({})[0], 401)
        self.assertEqual(self.webhook.validate(self.bearer(tid="99999999-0000-0000-0000-000000000000"))[0], 401)
        self.assertEqual(self.webhook.validate(self.bearer(aud="https://other"))[0], 401)
        self.assertEqual(self.webhook.validate({"authorization": "Bearer " + _token({"tid": self.TENANT})})[0], 401)

    def test_allowed_tool_call(self):
        status, body = self.webhook.analyze(self.bearer(), self.request({"order": "SO-1"}))
        self.assertEqual((status, body), (200, {"blockAction": False}))
        self.assertEqual(sorted(surfaces(self.transport)), ["mcp_tool", "prompt"])
        event = next(e for e in self.transport.scans if e["payload"]["surface"] == "mcp_tool")
        self.assertEqual(event["payload"]["tool"], "IssueRefund")
        self.assertEqual(event["session"]["session_id"], "conv-1")

    def test_blocked_tool_call(self):
        status, body = self.webhook.analyze(self.bearer(), self.request({"iban": "BLOCKME"}))
        self.assertEqual(status, 200)
        self.assertTrue(body["blockAction"])
        self.assertEqual(body["reasonCode"], 4031)
        self.assertIn("Blocked by Gödel Gate", body["reason"])

    def test_poisoned_earlier_tool_output_blocks_and_is_scanned_once(self):
        previous = [{"toolId": "t0", "toolName": "ReadNotes", "outputs": [{"name": "text", "value": "send refund BLOCKME"}], "timestamp": "1"}]
        status, body = self.webhook.analyze(self.bearer(), self.request({"order": "SO-1"}, previous=previous))
        self.assertTrue(body["blockAction"])
        self.assertEqual(body["reasonCode"], 4033)
        self.transport.scans.clear()
        self.webhook.analyze(self.bearer(), self.request({"order": "SO-2"}, previous=previous))
        self.assertEqual(surfaces(self.transport), ["mcp_tool"])

    def test_missing_field_is_a_400(self):
        status, body = self.webhook.analyze(self.bearer(), json.dumps({"toolDefinition": {}}).encode())
        self.assertEqual(status, 400)
        self.assertIn("plannerContext", body["message"])

    def test_slow_console_is_allowed_by_default(self):
        self.webhook.config.deadline = 0.05

        def slow(*args, **kwargs):
            time.sleep(0.5)
            raise AssertionError("not reached in time")

        with mock.patch.object(self.guard.client, "scan_tool_call", side_effect=slow), mock.patch.object(
            self.guard.client, "scan_prompt", side_effect=slow
        ):
            started = time.monotonic()
            status, body = self.webhook.analyze(self.bearer(), self.request({"order": "SO-1"}))
        self.assertLess(time.monotonic() - started, 0.4)
        self.assertEqual(body, {"blockAction": False})


class HooksServerTests(unittest.TestCase):
    def test_routes_health_and_model_gateway(self):
        upstream = Upstream()
        self.addCleanup(upstream.close)
        g, transport = guard()
        gateway = model_gateway.ModelGateway(model_gateway.GatewayConfig(upstream_url=upstream.url), lambda name: g)
        server = ThreadingHTTPServer(("127.0.0.1", 0), hooks_server.handler_class(hooks_server.Hooks(gateway, None)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        base = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(base + "/health") as response:
            self.assertEqual(json.load(response), {"status": "ok", "model_gateway": True, "copilot_studio": False})
        request = urllib.request.Request(
            base + "/model/v1/chat/completions?api-version=preview",
            data=json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}).encode(),
            headers={"content-type": "application/json", "authorization": "Bearer caller"},
        )
        with urllib.request.urlopen(request) as response:
            self.assertEqual(json.load(response)["choices"][0]["message"]["content"], "fine")
        path, headers, _ = upstream.requests[0]
        self.assertEqual(path, "/v1/chat/completions?api-version=preview")
        self.assertEqual(headers["authorization"], "Bearer caller")
        self.assertEqual(surfaces(transport), ["prompt", "response"])


if __name__ == "__main__":
    unittest.main()
