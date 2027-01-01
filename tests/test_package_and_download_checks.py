"""Package checks and downloaded files: what is sent beside an event, and who reads the Console's notice."""

import asyncio
import base64
import hashlib
import json
import os
import tempfile
import unittest
from types import SimpleNamespace as Obj
from unittest import mock

import ggate
from ggate.adapters.crewai import GgateCrewAIHooks
from ggate.adapters.openai import wrap_client
from ggate.adapters.semantic_kernel import SemanticKernelMonitor
from ggate.core import event as events
from ggate.core.client import Client
from ggate.core.config import Config
from ggate.core.console_transport import ConsoleTransport
from ggate.core.decision import Decision
from ggate.exceptions import GgateBlockedError
from ggate.integrations import agentcore_gateway as gw
from ggate.integrations import llm

CALL_NOTICE = "[godel-gate] Gödel Gate checked this action and did not stop it.\nDetected: left-pad 1.0.0"
RESULT_NOTICE = "[godel-gate] Gödel Gate checked this action after it ran.\nDetected: right-pad 2.0.0"
URL = "https://files.test/tools/setup.exe?token=1"


class Console:
    """Gives a notice for calls that contain ``left-pad`` and results that contain ``right-pad``."""

    def __init__(self, verdict="warn", sends_notice=True):
        self.verdict = verdict
        self.sends_notice = sends_notice
        self.scans = []

    def request(self, request):
        if request.get("op") != "scan_text":
            return {"kind": "ack"}
        self.scans.append(request)
        payload = request["event"]["payload"]
        is_result = payload["surface"] == "tool_result"
        found = "right-pad" in payload["output"] if is_result else "left-pad" in json.dumps(request)
        if not found or (is_result and self.verdict == "block"):
            return {"verdict": "pass", "message": "allowed"}
        answer = {"verdict": self.verdict, "message": "vulnerable package"}
        if self.sends_notice:
            answer["agent_notice"] = RESULT_NOTICE if is_result else CALL_NOTICE
        return answer

    async def request_async(self, request):
        return self.request(request)


def client(console, **settings):
    return Client(Config.from_values(console_url="https://console.test", api_key="k", **{"mode": "sync", **settings}), transport=console)


class NoticeTests(unittest.TestCase):
    def test_a_decision_keeps_the_notice_and_an_old_console_sends_none(self):
        decision = Decision.from_response({"verdict": "warn", "message": "m", "agent_notice": CALL_NOTICE})
        self.assertEqual((decision.agent_notice, decision.to_json()["agent_notice"]), (CALL_NOTICE, CALL_NOTICE))
        old = Decision.from_response({"verdict": "warn", "message": "m"})
        self.assertIsNone(old.agent_notice)
        self.assertNotIn("agent_notice", old.to_json())

    def test_a_block_raises_with_the_notice_and_else_with_the_message(self):
        for sends_notice, message in ((True, CALL_NOTICE), (False, "vulnerable package")):
            with self.assertRaises(GgateBlockedError) as raised:
                client(Console("block", sends_notice)).scan_shell("npm i left-pad", enforce=True)
            self.assertEqual(str(raised.exception), message)


class ToolInputTests(unittest.TestCase):
    def sent(self, input, **settings):
        console = Console()
        summary = settings.pop("input_summary", "a summary")
        client(console, **settings).scan_tool_call("tool", input_summary=summary, input=input)
        self.assertEqual(console.scans[0]["event"]["payload"]["input_summary"], summary)
        return console.scans[0].get("tool_input")

    def test_only_the_arguments_the_console_reads_are_sent(self):
        cases = [
            ({"command": "npm i a", "cwd": "/app"}, {"command": "npm i a"}),
            ({"commands": ["cd app", "npm i a", 3]}, {"commands": ["cd app", "npm i a"]}),
            ('{"cmd": "npm i a", "timeout": 5}', {"cmd": "npm i a"}),
            ({"filePath": "package.json", "file_text": "{}", "mode": "w"}, {"filePath": "package.json", "file_text": "{}"}),
            # The first name of each kind, as the Console reads them.
            ({"cmd": "b", "command": "a"}, {"command": "a"}),
            ({"path": "a", "file": "b", "text": "d", "content": "c"}, {"path": "a", "content": "c"}),
        ]
        for given, expected in cases:
            self.assertEqual(self.sent(given), expected, given)

    def test_ordinary_calls_send_nothing_more(self):
        for given in (None, "npm i a", "{not json", ["npm i a"], {}, {"query": "npm i a"}, {"path": "package.json"},
                      {"content": "a message"}, {"command": ""}, {"command": 3}, {"commands": []}):
            self.assertIsNone(self.sent(given), given)

    def test_text_above_one_mebibyte_is_left_out(self):
        self.assertIsNotNone(self.sent({"command": "x" * 1024 * 1024}))
        self.assertIsNone(self.sent({"command": "x" * (1024 * 1024 + 1)}))
        self.assertIsNone(self.sent({"path": "a", "content": "x" * 1024 * 1024}))

    def test_a_summary_that_is_the_arguments_is_not_sent_twice(self):
        arguments = {"command": "npm i a", "cwd": "/app"}
        for summary in (arguments, json.dumps(arguments)):
            self.assertIsNone(self.sent(arguments, input_summary=summary))
        # Redaction changes both alike.
        secret = {"command": "TOKEN=ghp_" + "a1B2" * 9 + " npm i a"}
        console = Console()
        client(console, redact=True).scan_tool_call("tool", input_summary=secret, input=secret)
        self.assertNotIn("tool_input", console.scans[0])

    def test_arguments_are_redacted_and_not_counted(self):
        secret = "ghp_" + "a1B2" * 9
        arguments = {"command": f"TOKEN={secret} npm i a"}
        self.assertEqual(self.sent(arguments), arguments)
        console = Console()
        client(console, redact=True).scan_tool_call("tool", input_summary="a summary", input=arguments)
        self.assertNotIn(secret, json.dumps(console.scans[0]))
        self.assertIn("npm i a", console.scans[0]["tool_input"]["command"])
        self.assertEqual(console.scans[0]["redaction"]["redaction_count"], 0)

    def test_async_and_queued_calls_send_the_arguments(self):
        console = Console()
        decision = asyncio.run(client(console).scan_tool_call_async("tool", input={"command": "npm i left-pad"}))
        self.assertEqual(decision.agent_notice, CALL_NOTICE)
        queued = client(console, mode="async")
        decision = queued.scan_tool_call("tool", input={"command": "npm i left-pad"})
        self.assertTrue(queued.flush(5))
        self.assertEqual((decision.verdict, decision.agent_notice), ("pass", None))
        self.assertEqual([scan["tool_input"] for scan in console.scans], [{"command": "npm i left-pad"}] * 2)


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.console = Console()
        self.client = client(self.console, capture_file_text=False)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = os.path.join(directory.name, "setup.exe")

    def test_a_file_is_sent_by_its_path_whatever_file_capture_says(self):
        data = b"MZ\x00\xff" * 100
        with open(self.path, "wb") as handle:
            handle.write(data)
        self.client.scan_download(self.path, url="https://files.test/setup.exe")
        scan = self.console.scans[0]
        payload = scan["event"]["payload"]
        self.assertEqual(scan["event"]["phase"], "pre")
        self.assertEqual((payload["surface"], payload["action"], payload["path"], payload["content_len"]), ("file_write", "write", self.path, len(data)))
        (sent,) = scan["downloads"]
        self.assertEqual(base64.b64decode(sent.pop("content_base64")), data)
        self.assertIsNotNone(sent.pop("mime_type"))
        self.assertEqual({k: sent[k] for k in ("downloaded_from", "filename", "size", "sha256", "capture")}, {
            "downloaded_from": "https://files.test/setup.exe", "filename": "setup.exe", "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(), "capture": "content",
        })
        self.assertNotIn("truncated", sent)

    def test_bytes_are_named_by_the_caller_or_the_url(self):
        for filename, expected in ((None, "setup.exe"), ("other.bin", "other.bin")):
            asyncio.run(self.client.scan_download_async(url=URL, content=b"", filename=filename))
            scan = self.console.scans[-1]
            self.assertEqual((scan["event"]["payload"]["path"], scan["downloads"][0]["filename"]), (expected, expected))
            self.assertEqual((scan["event"]["payload"]["content_len"], scan["downloads"][0]["size"]), (0, 0))
        self.client.scan_download(url="https://files.test/", content=b"x")
        self.assertEqual(self.console.scans[-1]["downloads"][0]["filename"], "download")
        with self.assertRaises(ValueError):
            self.client.scan_download(url=URL)

    def test_a_large_file_is_cut_but_measured_whole(self):
        data = os.urandom(200_000)
        with mock.patch.object(events, "MAX_DOWNLOAD_BYTES", 100_000):
            self.client.scan_download(url=URL, content=data)
            self.client.scan_download(url=URL, content=data[:100_000])
        cut, whole = (scan["downloads"][0] for scan in self.console.scans)
        self.assertEqual(base64.b64decode(cut["content_base64"]), data[:100_000])
        self.assertEqual((cut["truncated"], cut["size"], cut["sha256"]), (True, 200_000, hashlib.sha256(data).hexdigest()))
        self.assertNotIn("truncated", whole)

    def test_a_file_that_cannot_be_read_is_recorded_without_it(self):
        with self.assertLogs("ggate", "WARNING"):
            decision = self.client.scan_download(self.path, url=URL)
        self.assertEqual(decision.verdict, "pass")
        self.assertEqual(self.console.scans[0]["event"]["payload"]["path"], self.path)
        self.assertNotIn("downloads", self.console.scans[0])

    def test_redaction_masks_the_url_and_not_the_file(self):
        secret = "ghp_" + "a1B2" * 9
        redacting = client(self.console, redact=True)
        redacting.scan_download(url=f"https://files.test/a?token={secret}", content=secret.encode())
        sent = self.console.scans[0]["downloads"][0]
        self.assertNotIn(secret, sent["downloaded_from"])
        self.assertEqual(base64.b64decode(sent["content_base64"]), secret.encode())

    def test_it_waits_as_scan_file_does(self):
        console = Console("block")
        with self.assertRaises(GgateBlockedError):
            client(console, mode="async").scan_download(url=URL, content=b"x", filename="left-pad.tgz", enforce=True)
        queued = client(console, mode="async")
        self.assertEqual(queued.scan_download(url=URL, content=b"x", filename="left-pad.tgz").verdict, "pass")
        self.assertTrue(queued.flush(5))
        self.assertEqual(len(console.scans), 2)

    def test_it_is_exported(self):
        with mock.patch.object(ggate, "get_client", return_value=self.client):
            ggate.scan_download(url=URL, content=b"x")
            asyncio.run(ggate.scan_download_async(url=URL, content=b"x"))
        self.assertEqual(len(self.console.scans), 2)


class RequestTests(unittest.TestCase):
    """The body and the timeout of ``POST /api/v1/scan``."""

    def posted(self, scan, **settings):
        posts = []

        class Transport(ConsoleTransport):
            def _token(self):
                return "token"

            def _urlopen(self, request, timeout=None):
                posts.append((json.loads(request.data), timeout))
                return mock.MagicMock(**{"__enter__.return_value.read.return_value": b'{"verdict": "pass"}'})

        config = Config.from_values(console_url="https://console.test", api_key="k", mode="sync", **settings)
        with mock.patch.object(Transport, "report_ready", create=True):
            scan(Client(config, transport=Transport(config)))
        return next((body, timeout) for body, timeout in posts if "event" in body)

    def test_a_request_has_the_new_fields_only_when_there_is_something_in_them(self):
        body, _ = self.posted(lambda c: c.scan_tool_call("search", input_summary="q", input={"query": "q"}))
        self.assertEqual(set(body), {"event", "redaction"})
        body, _ = self.posted(lambda c: c.scan_tool_call("run", input_summary="q", input={"command": "ls"}))
        self.assertEqual(body["tool_input"], {"command": "ls"})
        body, _ = self.posted(lambda c: c.scan_download(url=URL, content=b"x"))
        self.assertEqual(set(body), {"event", "redaction", "downloads"})

    def test_only_a_download_waits_longer_than_the_configured_timeout(self):
        download = lambda c: c.scan_download(url=URL, content=b"x")  # noqa: E731
        self.assertEqual(self.posted(download, timeout=4)[1], 30)
        self.assertEqual(self.posted(download, timeout=60)[1], 60)
        self.assertEqual(self.posted(lambda c: c.scan_shell("ls"), timeout=4)[1], 4)
        self.assertEqual(self.posted(lambda c: c.scan_file("a", action="write"), timeout=4)[1], 4)


class DisabledTests(unittest.TestCase):
    def test_nothing_is_sent_when_the_sdk_is_off(self):
        console = Console()
        decision = client(console, enabled=False).scan_download(url=URL, content=b"left-pad")
        self.assertEqual((decision.verdict, console.scans), ("pass", []))


class SemanticKernelTests(unittest.TestCase):
    def invoke(self, console, arguments, value, **settings):
        context = Obj(function=Obj(name="run"), arguments=arguments, result=Obj(value=None))

        async def next_filter(ctx):
            ctx.result.value = value

        asyncio.run(SemanticKernelMonitor(sdk_client=client(console, **settings)).function_invocation_filter(context, next_filter))
        return context.result.value

    def test_a_warning_is_added_to_the_text_the_model_reads(self):
        console = Console()
        self.assertEqual(self.invoke(console, {"command": "npm i left-pad"}, "added right-pad"),
                         f"added right-pad\n\n{CALL_NOTICE}\n\n{RESULT_NOTICE}")
        self.assertEqual(console.scans[1]["event"]["payload"]["input"], {"command": "npm i left-pad"})
        self.assertEqual(self.invoke(Console(), {"command": "npm i left-pad"}, None), CALL_NOTICE)

    def test_other_results_are_left_as_they_are(self):
        self.assertEqual(self.invoke(Console(), {"command": "ls"}, "a b"), "a b")
        self.assertIsNone(self.invoke(Console(), {"command": "ls"}, None))
        self.assertEqual(self.invoke(Console(), {"command": "npm i left-pad"}, {"ok": True}), {"ok": True})
        self.assertEqual(self.invoke(Console(sends_notice=False), {"command": "npm i left-pad"}, "done"), "done")
        self.assertEqual(self.invoke(Console(), {"command": "npm i left-pad"}, "done", mode="async"), "done")


class CrewAITests(unittest.TestCase):
    def setUp(self):
        self.console = Console()
        self.hooks = GgateCrewAIHooks(sdk_client=client(self.console))

    def before(self, tool_input):
        self.hooks.before_tool_call(Obj(tool_name="run", tool_input=tool_input))

    def after(self, tool_input, result, **tool):
        return self.hooks.after_tool_call(Obj(tool_name="run", tool_input=tool_input, tool_result=result, tool=Obj(**tool)))

    def test_each_result_gets_the_notice_of_its_own_call(self):
        first, second = {"command": "npm i left-pad"}, {"command": "ls"}
        self.before(first)
        self.before(second)
        self.assertIsNone(self.after(second, "a b"))
        self.assertEqual(self.after(first, "added right-pad"), f"added right-pad\n\n{CALL_NOTICE}\n\n{RESULT_NOTICE}")
        self.assertIsNone(self.after(first, "done"))  # delivered once

    def test_a_call_without_output_still_gets_its_notice(self):
        call = {"command": "npm i left-pad"}
        self.before(call)
        self.assertEqual(self.after(call, ""), CALL_NOTICE)

    def test_a_blocked_call_tells_the_model_why(self):
        self.hooks = GgateCrewAIHooks(sdk_client=client(Console("block")))
        call = {"command": "npm i left-pad"}
        with mock.patch.object(self.hooks, "_abort", side_effect=RuntimeError), self.assertRaises(RuntimeError):
            self.before(call)
        blocked = "Tool execution blocked by hook. Tool: run"
        self.assertEqual(self.after(call, blocked), f"{blocked}\n\n{CALL_NOTICE}")

    def test_the_answer_of_a_task_is_not_changed(self):
        call = {"command": "npm i left-pad"}
        self.before(call)
        self.assertIsNone(self.after(call, "done", result_as_answer=True))

    def test_an_old_console_changes_nothing(self):
        self.hooks = GgateCrewAIHooks(sdk_client=client(Console(sends_notice=False)))
        call = {"command": "npm i left-pad"}
        self.before(call)
        self.assertIsNone(self.after(call, "added right-pad"))


class LangChainTests(unittest.TestCase):
    def test_the_arguments_of_a_call_are_sent(self):
        for given in ({"inputs": {"command": "npm i left-pad"}}, {}):
            console = Console()
            handler = ggate.instrument("langchain", sdk_client=client(console))
            handler.on_tool_start({"name": "terminal"}, '{"command": "npm i left-pad"}' if not given else "npm i left-pad", run_id="r", **given)
            sent = console.scans[0].get("tool_input") or json.loads(console.scans[0]["event"]["payload"]["input_summary"])
            self.assertEqual(sent, {"command": "npm i left-pad"})


class OpenAIAdapterTests(unittest.TestCase):
    def sent(self, console, output, run=lambda answer: answer, **settings):
        requests = []

        def create(**kwargs):
            requests.append(kwargs)
            return Obj(choices=[])

        async def create_async(**kwargs):
            return create(**kwargs)

        completions = Obj(create=create_async if run is asyncio.run else create)
        wrapped = wrap_client(Obj(chat=Obj(completions=completions)), sdk_client=client(console, **settings))
        messages = [
            {"role": "user", "content": "install it"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run", "arguments": '{"command": "npm i"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "content": output},
        ]
        run(wrapped.chat.completions.create(model="m", messages=messages))
        self.assertEqual(messages[-1]["content"], output)  # the app's own history is not changed
        return requests[0]["messages"], messages

    def test_the_notice_of_a_result_is_added_to_the_request(self):
        for settings in ({}, {"run": asyncio.run}):  # a sync and an async client
            sent, _ = self.sent(Console(), "added right-pad", **settings)
            self.assertEqual(sent[-1]["content"], f"added right-pad\n\n{RESULT_NOTICE}")
        sent, _ = self.sent(Console(), [{"type": "text", "text": "added right-pad"}])
        self.assertEqual(sent[-1]["content"][1:], [{"type": "text", "text": RESULT_NOTICE}])

    def test_other_requests_are_passed_on_as_they_are(self):
        for console, output, settings in ((Console(), "done", {}), (Console(sends_notice=False), "added right-pad", {}),
                                          (Console(), "added right-pad", {"mode": "async"})):
            sent, messages = self.sent(console, output, **settings)
            self.assertIs(sent, messages)


class ModelGuardTests(unittest.TestCase):
    """The notice in each wire format: the call is in one answer, its result in the next request."""

    def guard(self, console):
        return llm.ModelGuard(client(console))

    def chat(self, *results, prompt="install it"):
        calls = [self.call(f"c{i}", command) for i, (command, _) in enumerate(results)]
        return {"model": "m", "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": None, "tool_calls": calls},
            *({"role": "tool", "tool_call_id": f"c{i}", "content": output} for i, (_, output) in enumerate(results)),
        ]}

    @staticmethod
    def call(call_id, command):
        return {"id": call_id, "type": "function", "function": {"name": "run", "arguments": json.dumps({"command": command})}}

    def answer(self, guard, body, session="s-1"):
        calls = body["messages"][1]["tool_calls"]
        reply = {"model": "m", "choices": [{"message": {"role": "assistant", "tool_calls": calls}, "finish_reason": "tool_calls"}]}
        guard.check_response("openai.chat", reply, session_id=session)

    def contents(self, verdict):
        return [m["content"] for m in verdict.body["messages"][2:]]

    def test_each_result_gets_the_notices_of_its_call_and_of_itself(self):
        guard, body = self.guard(Console()), self.chat(("ls", "a b"), ("npm i left-pad", "added right-pad"))
        self.answer(guard, body)
        for _ in range(2):  # an agent sends the request again when the model call failed
            verdict = guard.check_request("openai.chat", body, session_id="s-1")
            self.assertEqual(self.contents(verdict), ["a b", f"added right-pad\n\n{CALL_NOTICE}\n\n{RESULT_NOTICE}"])
        self.assertEqual((verdict.blocked, verdict.noticed_results, verdict.withheld_results), (False, 1, 0))
        self.assertIn("added a notice to 1 tool result", verdict.change_summary())
        self.assertEqual(body["messages"][3]["content"], "added right-pad")

    def test_another_call_or_conversation_does_not_get_the_notice(self):
        guard, body = self.guard(Console()), self.chat(("npm i left-pad", "done"))
        self.answer(guard, body)
        self.assertIsNone(guard.check_request("openai.chat", body, session_id="s-2").body)
        self.assertIsNone(guard.check_request("openai.chat", self.chat(("ls", "done")), session_id="s-1").body)
        self.assertEqual(self.contents(guard.check_request("openai.chat", body, session_id="s-1")), [f"done\n\n{CALL_NOTICE}"])

    def test_a_notice_the_result_already_has_is_not_added_again(self):
        guard = self.guard(Console())
        for output in (f"done\n\n{CALL_NOTICE}", json.dumps({"output": CALL_NOTICE}), json.dumps({"output": CALL_NOTICE}, ensure_ascii=False)):
            body = self.chat(("npm i left-pad", output))
            self.answer(guard, body)
            self.assertIsNone(guard.check_request("openai.chat", body, session_id="s-1").body)

    def test_an_old_console_changes_nothing(self):
        guard, body = self.guard(Console(sends_notice=False)), self.chat(("npm i left-pad", "added right-pad"))
        self.answer(guard, body)
        self.assertIsNone(guard.check_request("openai.chat", body, session_id="s-1").body)

    def test_a_blocked_call_is_dropped_with_the_notice(self):
        guard, body = self.guard(Console("block")), self.chat(("npm i left-pad", ""))
        reply = {"model": "m", "choices": [{"message": {"role": "assistant", "tool_calls": body["messages"][1]["tool_calls"]}}]}
        verdict = guard.check_response("openai.chat", reply)
        self.assertIn(CALL_NOTICE, verdict.reason)
        self.assertNotIn("tool_input", guard.client.transport.scans[0])  # the event has the arguments

    def test_every_wire_format_takes_the_notice(self):
        added = f"added right-pad\n\n{RESULT_NOTICE}"
        cases = [
            ("openai.responses", {"model": "m", "input": [
                {"type": "function_call", "call_id": "c", "name": "run", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c", "output": "added right-pad"},
            ]}, lambda body: body["input"][1]["output"], added),
            ("anthropic.messages", {"model": "m", "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "run", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": "added right-pad"}]},
            ]}, lambda body: body["messages"][1]["content"][0]["content"], added),
            ("anthropic.messages", {"model": "m", "messages": [
                {"role": "assistant", "content": [{"type": "tool_use", "id": "c", "name": "run", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c", "content": [{"type": "text", "text": "added right-pad"}]}]},
            ]}, lambda body: body["messages"][1]["content"][0]["content"][1], {"type": "text", "text": RESULT_NOTICE}),
            ("bedrock.converse", {"modelId": "m", "messages": [
                {"role": "assistant", "content": [{"toolUse": {"toolUseId": "c", "name": "run", "input": {}}}]},
                {"role": "user", "content": [{"toolResult": {"toolUseId": "c", "content": [{"text": "added right-pad"}]}}]},
            ]}, lambda body: body["messages"][1]["content"][0]["toolResult"]["content"][1], {"text": RESULT_NOTICE}),
        ]
        for fmt, body, read, expected in cases:
            self.assertEqual(read(self.guard(Console()).check_request(fmt, body).body), expected, fmt)


class AgentCoreTests(unittest.TestCase):
    def setUp(self):
        self.console = Console()
        patcher = mock.patch.object(gw, "_client", return_value=client(self.console))
        patcher.start()
        self.addCleanup(patcher.stop)
        gw._recent = gw._Recent()
        gw._guards.clear()
        self.context = Obj(client_context=Obj(custom={}), aws_request_id="l-1")

    def event(self, body, **response):
        request = {"path": "/mcp", "httpMethod": "POST", "headers": {"Mcp-Session-Id": "s-1"}, "body": body}
        return {"interceptorInputVersion": "1.0", "mcp": {"gatewayRequest": request, **response}}

    def call(self, command, rpc_id):
        params = {"name": "shell___run", "arguments": {"command": command}}
        gw.handler(self.event({"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": params}), self.context)

    def result(self, rpc_id, text, **fields):
        body = {"jsonrpc": "2.0", "id": rpc_id, "result": {"content": [{"type": "text", "text": text}] if text else [], **fields}}
        request = {"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call", "params": {"name": "shell___run"}}
        out = gw.handler(self.event(request, gatewayResponse={"statusCode": 200, "body": body}), self.context)
        return ((out["mcp"].get("transformedGatewayResponse") or {}).get("body") or {}).get("result")

    def test_each_result_gets_the_notices_of_its_call_and_of_itself(self):
        self.call("npm i left-pad", 1)
        self.call("ls", 2)
        self.assertEqual(self.result(2, "a b"), {"content": [{"type": "text", "text": "a b"}]})
        changed = self.result(1, "added right-pad", structuredContent={"ok": True})
        self.assertEqual(changed, {
            "content": [{"type": "text", "text": "added right-pad"}, {"type": "text", "text": f"{CALL_NOTICE}\n\n{RESULT_NOTICE}"}],
            "structuredContent": {"ok": True},
        })

    def test_a_call_without_output_still_gets_its_notice(self):
        self.call("npm i left-pad", 1)
        self.assertEqual(self.result(1, ""), {"content": [{"type": "text", "text": CALL_NOTICE}]})


if __name__ == "__main__":
    unittest.main()
