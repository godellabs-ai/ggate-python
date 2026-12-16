"""AgentCore Gateway interceptor: MCP and inference events in, gateway instructions out."""

import base64
import json
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from ggate.core.client import Client
from ggate.core.config import Config
from ggate.integrations import agentcore_gateway as gw
from test_model_guard import ScriptedTransport


def b64(value):
    text = value if isinstance(value, str) else json.dumps(value)
    return base64.b64encode(text.encode()).decode()


def unb64(value):
    return base64.b64decode(value).decode()


def token(claims):
    part = base64.urlsafe_b64encode(json.dumps(claims).encode()).decode().rstrip("=")
    return f"Bearer h.{part}.s"


class InterceptorTests(unittest.TestCase):
    def setUp(self):
        self.transport = ScriptedTransport()
        client = Client(Config.from_values(console_url="https://console.test", api_key="k"), transport=self.transport)
        patcher = mock.patch.object(gw, "_client", return_value=client)
        patcher.start()
        self.addCleanup(patcher.stop)
        gw._recent = gw._Recent()
        self.context = SimpleNamespace(client_context=SimpleNamespace(custom={"REQUEST_ID": "r-1", "GATEWAY_ARN": "arn:gw"}), aws_request_id="l-1")

    def mcp_request(self, arguments, rpc_id=7):
        return {
            "interceptorInputVersion": "1.0",
            "mcp": {
                "gatewayRequest": {
                    "path": "/mcp",
                    "httpMethod": "POST",
                    "headers": {"Mcp-Session-Id": "s-1", "Authorization": token({"sub": "abc", "username": "dana"})},
                    "body": {"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {"name": "orders___refund", "arguments": arguments}},
                }
            },
        }

    def test_allowed_tool_call_passes_the_body_on(self):
        event = self.mcp_request({"order": "SO-1"})
        out = gw.handler(event, self.context)
        self.assertEqual(out["mcp"]["transformedGatewayRequest"]["body"], event["mcp"]["gatewayRequest"]["body"])
        scan = self.transport.scans[0]
        self.assertEqual(scan["payload"]["tool"], "refund")
        self.assertEqual(scan["payload"]["server"], "orders")
        self.assertEqual(scan["identity"]["user"], "dana")
        self.assertEqual(scan["session"]["session_id"], "s-1")
        self.assertEqual(scan["source"]["client"], "agentcore-gateway")

    def test_blocked_tool_call_is_answered_with_a_tool_error(self):
        out = gw.handler(self.mcp_request({"to": "BLOCKME"}), self.context)
        body = out["mcp"]["transformedGatewayResponse"]["body"]
        self.assertEqual(body["id"], 7)
        self.assertTrue(body["result"]["isError"])
        self.assertIn("Blocked by Gödel Gate", body["result"]["content"][0]["text"])

    def test_tool_result_is_scanned_using_the_remembered_call(self):
        gw.handler(self.mcp_request({"order": "SO-1"}), self.context)
        response = {
            "interceptorInputVersion": "1.0",
            "mcp": {
                "gatewayRequest": None,
                "gatewayResponse": {
                    "statusCode": 200,
                    "headers": {"Mcp-Session-Id": "s-1"},
                    "body": {"jsonrpc": "2.0", "id": 7, "result": {"content": [{"type": "text", "text": "note: BLOCKME"}], "isError": False}},
                },
            },
        }
        out = gw.handler(response, self.context)
        self.assertEqual(self.transport.scans[-1]["payload"]["surface"], "tool_result")
        self.assertEqual(self.transport.scans[-1]["payload"]["tool"], "refund")
        self.assertTrue(out["mcp"]["transformedGatewayResponse"]["body"]["result"]["isError"])

    def test_tools_list_is_not_scanned(self):
        event = {"mcp": {"gatewayRequest": {"body": {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}}}}
        out = gw.handler(event, self.context)
        self.assertEqual(out["mcp"]["transformedGatewayRequest"]["body"]["method"], "tools/list")
        listed = {"mcp": {"gatewayRequest": event["mcp"]["gatewayRequest"], "gatewayResponse": {"statusCode": 200, "body": {"jsonrpc": "2.0", "id": 1, "result": {"tools": []}}}}}
        gw.handler(listed, self.context)
        self.assertEqual(self.transport.scans, [])

    def inference(self, messages, stream=False):
        return {
            "interceptorInputVersion": "1.0",
            "http": {
                "gatewayRequest": {
                    "path": "/inference/v1/chat/completions",
                    "httpMethod": "POST",
                    "headers": {"Content-Type": "application/json"},
                    "body": b64({"model": "openai/gpt-5-mini", "stream": stream, "messages": messages}),
                }
            },
        }

    def test_blocked_prompt_gets_a_model_reply_from_the_interceptor(self):
        out = gw.handler(self.inference([{"role": "user", "content": "BLOCKME please"}]), self.context)
        response = out["http"]["transformedGatewayResponse"]
        self.assertEqual(response["contentType"], "application/json")
        self.assertIn("Blocked by Gödel Gate", json.loads(unb64(response["body"]))["choices"][0]["message"]["content"])
        streamed = gw.handler(self.inference([{"role": "user", "content": "BLOCKME"}], stream=True), self.context)
        self.assertEqual(streamed["http"]["transformedGatewayResponse"]["contentType"], "text/event-stream")

    def test_allowed_prompt_passes_and_tool_results_are_withheld(self):
        self.assertEqual(gw.handler(self.inference([{"role": "user", "content": "hi"}]), self.context)["http"], {})
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "web", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "BLOCKME"},
        ]
        out = gw.handler(self.inference(messages), self.context)
        forwarded = json.loads(unb64(out["http"]["transformedGatewayRequest"]["body"]))
        self.assertIn("Blocked by Gödel Gate", forwarded["messages"][2]["content"])

    def test_response_tool_call_is_dropped(self):
        gw.handler(self.inference([{"role": "user", "content": "hi"}]), self.context)
        reply = {
            "model": "gpt-5-mini",
            "choices": [{"message": {"role": "assistant", "tool_calls": [{"id": "x", "function": {"name": "delete_db", "arguments": '{"why":"BLOCKME"}'}}]}, "finish_reason": "tool_calls"}],
        }
        event = {"http": {"gatewayRequest": None, "gatewayResponse": {"statusCode": 200, "body": b64(reply)}}}
        out = gw.handler(event, self.context)
        edited = json.loads(unb64(out["http"]["transformedGatewayResponse"]["body"]))
        self.assertEqual(edited["choices"][0]["finish_reason"], "stop")
        self.assertEqual(self.transport.scans[-1]["payload"]["tool"], "delete_db")

    def test_models_listing_and_stream_mode_pass_through(self):
        event = {"http": {"gatewayRequest": {"path": "/inference/v1/models", "httpMethod": "GET"}}}
        self.assertEqual(gw.handler(event, self.context), {"interceptorOutputVersion": "1.0", "http": {}})
        streaming = {"http": {"events": [{"data": "x"}]}}
        self.assertEqual(gw.handler(streaming, self.context)["http"]["events"], [{"data": "x"}])

    def test_interceptor_errors_pass_through_unless_fail_closed(self):
        with mock.patch.object(gw, "_mcp", side_effect=RuntimeError("bug")):
            event = self.mcp_request({})
            self.assertIn("transformedGatewayRequest", gw.handler(event, self.context)["mcp"])
            with mock.patch.dict(os.environ, {"GGATE_FAIL_CLOSED": "true"}):
                with self.assertRaises(RuntimeError):
                    gw.handler(event, self.context)


if __name__ == "__main__":
    unittest.main()


class AttachTests(unittest.TestCase):
    def control(self, interceptors):
        control = mock.Mock()
        control.get_gateway.return_value = {
            "gatewayId": "gw-1",
            "name": "orders",
            "roleArn": "arn:aws:iam::1:role/gw",
            "protocolType": "MCP",
            "authorizerType": "CUSTOM_JWT",
            "authorizerConfiguration": {"customJWTAuthorizer": {"discoveryUrl": "https://idp/.well-known"}},
            "description": "",
            "interceptorConfigurations": interceptors,
            "status": "READY",
        }
        return control

    def test_attach_keeps_settings_and_other_interceptors(self):
        other = {"interceptor": {"lambda": {"arn": "arn:other"}}, "interceptionPoints": ["REQUEST"]}
        control = self.control([other])
        gw._update_gateway(control, "gw-1", gw.interceptor_configurations("arn:gate", [other]))
        kwargs = control.update_gateway.call_args.kwargs
        self.assertEqual(kwargs["name"], "orders")
        self.assertEqual(kwargs["authorizerType"], "CUSTOM_JWT")
        self.assertNotIn("description", kwargs)
        self.assertNotIn("status", kwargs)
        arns = [c["interceptor"]["lambda"]["arn"] for c in kwargs["interceptorConfigurations"]]
        self.assertEqual(arns, ["arn:other", "arn:gate"])
        self.assertEqual(kwargs["interceptorConfigurations"][1]["interceptionPoints"], ["REQUEST", "RESPONSE"])

    def test_attach_twice_does_not_duplicate(self):
        once = gw.interceptor_configurations("arn:gate", [])
        self.assertEqual(len(gw.interceptor_configurations("arn:gate", once)), 1)

    def test_detaching_the_last_interceptor_leaves_the_list_out(self):
        control = self.control([])
        gw._update_gateway(control, "gw-1", [])
        self.assertNotIn("interceptorConfigurations", control.update_gateway.call_args.kwargs)
