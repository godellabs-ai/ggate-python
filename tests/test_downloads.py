"""Files the agent downloaded: what is sent beside the event, and what the Console says about them."""

import asyncio
import base64
import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

import ggate
from ggate.core import event as events
from ggate.core.client import Client
from ggate.core.config import Config
from ggate.core.console_transport import ConsoleTransport
from ggate.core.decision import Decision
from ggate.exceptions import GgateBlockedError

NOTICE = "[godel-gate] Gödel Gate checked this action and stopped it.\nDetected: malware in setup.exe"
URL = "https://files.test/tools/setup.exe?token=1"


class Console:
    """Answers every scan with one verdict, and with a notice for the agent unless it is an old one."""

    def __init__(self, verdict="pass", sends_notice=True):
        self.answer = {"verdict": verdict, "message": "malware found"}
        if sends_notice and verdict != "pass":
            self.answer["agent_notice"] = NOTICE
        self.scans = []

    def request(self, request):
        if request.get("op") != "scan_text":
            return {"kind": "ack"}
        self.scans.append(request)
        return self.answer

    async def request_async(self, request):
        return self.request(request)


def client(console, **settings):
    return Client(Config.from_values(console_url="https://console.test", api_key="k", **{"mode": "sync", **settings}), transport=console)


class NoticeTests(unittest.TestCase):
    def test_a_decision_keeps_the_notice_and_an_old_console_sends_none(self):
        decision = Decision.from_response({"verdict": "warn", "message": "m", "agent_notice": NOTICE})
        self.assertEqual((decision.agent_notice, decision.to_json()["agent_notice"]), (NOTICE, NOTICE))
        old = Decision.from_response({"verdict": "warn", "message": "m"})
        self.assertIsNone(old.agent_notice)
        self.assertNotIn("agent_notice", old.to_json())

    def test_a_block_raises_with_the_notice_and_else_with_the_message(self):
        for sends_notice, message in ((True, NOTICE), (False, "malware found")):
            with self.assertRaises(GgateBlockedError) as raised:
                client(Console("block", sends_notice)).scan_download(url=URL, content=b"x", enforce=True)
            self.assertEqual(str(raised.exception), message)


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
            client(console, mode="async").scan_download(url=URL, content=b"x", enforce=True)
        queued = client(console, mode="async")
        self.assertEqual(queued.scan_download(url=URL, content=b"x").verdict, "pass")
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

    def test_only_a_download_has_files_beside_its_event(self):
        body, _ = self.posted(lambda c: c.scan_tool_call("run", input_summary={"command": "ls"}))
        self.assertEqual(set(body), {"event", "redaction"})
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
        decision = client(console, enabled=False).scan_download(url=URL, content=b"x")
        self.assertEqual((decision.verdict, console.scans), ("pass", []))

if __name__ == "__main__":
    unittest.main()
