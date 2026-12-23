"""Offline tests. Only synthetic templates and a mock HTTPS client are used."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from src.api import report_wording as kit


class ReportWordingTests(unittest.TestCase):
    def test_missing_key(self):
        with patch.dict(kit.os.environ, {"GEMINI_API_KEY": ""}), patch.object(kit, "Thread") as worker:
            state = SimpleNamespace()
            kit.prepare(state)
            worker.assert_not_called()
            self.assertEqual(state.wording, {})

    def test_rendering_constraints(self):
        self.assertTrue(kit.valid_line("early", "Highlighted clips start in the first half."))
        self.assertFalse(kit.valid_line("early", "Highlighted clips start in the second half."))
        self.assertTrue(kit.valid_line("run", "Listen to {count} consecutive clips from {start} to {end}."))
        self.assertTrue(kit.valid_line("single", "Replay the single highlighted clip at {start}."))
        for line in ["Replay {count} clips.", "Listen to {count} consecutive clips from {end} to {start}.",
                     "Listen to {count} severe consecutive clips from {start} to {end}.",
                     "Review 5 clips.", "<b>Replay</b>", None]:
            self.assertFalse(kit.valid_line("run", line))
        self.assertFalse(kit.valid_line("none", "Replay any highlighted clip."))

    @patch.object(kit, "HTTPSConnection")
    def test_provider_failure_and_partial_response(self, connection):
        client = connection.return_value
        reply = client.getresponse.return_value
        reply.status = 429
        self.assertEqual(kit.generate("mock"), {})
        reply.status = 200
        for data in [b'{}', b'not json', b'{"candidates":[{"finishReason":"SAFETY"}]}']:
            reply.read.return_value = data
            self.assertEqual(kit.generate("mock"), {})
        sample = {"none": "Replay any clip at your own pace.", "single": "Review the wrong time."}
        reply.read.return_value = json.dumps({"candidates": [
            {"finishReason": "STOP", "content": {"parts": [{"text": json.dumps(sample)}]}}
        ]}).encode()
        self.assertEqual(kit.generate("mock"), {"none": sample["none"]})
        client.getresponse.side_effect = TimeoutError("network failure")
        self.assertEqual(kit.generate("mock"), {})
        self.assertEqual(client.close.call_count, 6)
        # No key in the URL or prompt. Only constant text can reach Gemini.
        for call in client.request.call_args_list:
            self.assertNotIn("mock", call.args[1])
            content = json.loads(call.kwargs["body"])["contents"]
            self.assertEqual(content, [{"parts": [{"text": kit.PROMPT}]}])
            self.assertEqual(call.kwargs["headers"]["x-goog-api-key"], "mock")
