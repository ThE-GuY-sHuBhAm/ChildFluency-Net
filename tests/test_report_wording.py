"""Offline checks of the report boundary. Uses only synthetic scores."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.api import report_wording as kit


def add(scores, previous=None, threshold=.5):
    windows = [SimpleNamespace(start_sec=i*2, sld_prob=v) for i, v in enumerate(scores) if v is not None]
    return kit.extend(previous, threshold, len(scores)*2+2, windows)


class ReportTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        kit._pending.clear()
        kit._recent.clear()

    async def test_quiet_chunk_partial_tail_and_one_time_references(self):
        a = add([.8, .6, .1])
        b = add([None, None, None], a)
        self.assertIsNone(kit.consume(a, 8))
        data = kit.consume(b, 15.5)
        self.assertIsNone(kit.consume(b, 15.5))
        self.assertEqual(data["total_clips"], 4)
        self.assertEqual(data["flagged_clips"], 1)
        self.assertEqual(data["analyzed_clips"], 2)
        self.assertEqual([s["score"] for s in data["clips"]], [.8, .1, None, None])
        self.assertEqual([s["status"] for s in data["clips"]],
                         ["highlighted", "below_threshold", "quiet", "too_short"])
        self.assertEqual(data["clips"][-1]["end"], 15.5)
        self.assertEqual([s["start"] for s in data["overlapping_windows"]], [2, 6, 10])

    async def test_full_minute_and_interleaved_recordings(self):
        a, b = None, add([.3])
        for _ in range(9):
            a = add([.8, .45, .2], a)
        a = add([.4, .7], a)
        self.assertEqual(kit.consume(b, 4)["flagged_clips"], 0)
        data = kit.consume(a, 60)
        self.assertEqual(len(data["clips"]), 15)
        self.assertEqual(len(data["overlapping_windows"]), 14)
        self.assertEqual(data["clips"][-1]["start"], 56)
        self.assertEqual(data["clips"][-1]["score"], .7)

    async def test_sections_match_the_personal_timeline(self):
        values = [.9 if i in {0,4,8,24,28,32,44,48,52} else .2 for i in range(0,56,2)]
        data = kit.consume(add(values), 58)
        self.assertEqual(data["sections_seconds"], [[0,12],[24,36],[44,56]])
        self.assertEqual(data["marked_ranges"], ["0:00 to 0:12","0:24 to 0:36","0:44 to 0:56"])
        self.assertEqual(data["clip_frequency"], "9 of 14")
        report = ("Possible signs of stuttering appeared in 9 of 14 four-second clips. "
                  "They fell into three parts, from 0:00 to 0:12, 0:24 to 0:36 and 0:44 to 0:56.")
        self.assertEqual(kit.validate(report, data), report)
        for bad in [report.replace("9 of 14", "9 of 15"), report.replace("9 of 14", "8 of 14"),
                    report.replace("0:24 to 0:36 ", ""), report.replace("0:56", "0:58"),
                    report+" Did you hear that?", report+" Listen to the last part.",
                    report+" The speaker stuttered nine times."]:
            self.assertIsNone(kit.validate(bad, data))
        self.assertIsNone(kit.validate("Listen from 0:00 to 0:12. How about before?", data))
        end = kit.consume(add([.1]*26+[.9,.5,.9]), 60)
        self.assertEqual(end["marked_ranges"], ["0:52 to 1:00"])

    async def test_invalid_input_and_quota(self):
        self.assertIsNone(kit.consume(add([.22]), 60))
        self.assertIsNone(kit.consume(add([None]), 4))
        self.assertIsNone(add([.4], add([.7]), .6))
        self.assertIsNone(add([.4], "expired"))
        self.assertEqual([kit.within_quota() for _ in range(4)], [True, True, True, False])

    async def test_guarded_report_uses_server_decisions_and_omits_type_cues(self):
        windows = [SimpleNamespace(start_sec=i*2, sld_prob=.56, prediction=v, repetition_cue=True)
                   for i, v in enumerate(["SLD", "SLD", "uncertain"])]
        data = kit.consume(kit.extend(None, .775, 8, windows), 8)
        self.assertEqual(data["clip_frequency"], "1 of 2")
        self.assertEqual(data["uncertain_clips"], 1)
        self.assertEqual(data["marked_ranges"], ["0:00 to 0:04"])
        self.assertNotIn("repetition", json.dumps(data))
        text = ("1 of 2 four-second clips contained possible signs of stuttering. "
                "The marked clip runs from 0:00 to 0:04.")
        self.assertEqual(kit.validate(text, data), text)
        self.assertIsNone(kit.validate(text + " There were no uncertain clips.", data))
        windows[0].prediction = "uncertain"
        self.assertIsNone(kit.consume(kit.extend(None, .775, 8, windows), 8))

    async def test_untrusted_report(self):
        data = kit.consume(add([.1, .3, .9]), 8)
        for line in ["Review the clip at 0:00.", "Severe stuttering starts at 0:04.",
                     "No clips were highlighted at 0:04.", "Review the clip at 4:04.",
                     "An event was found in 100 percent of clips at 0:04.", "<script>0:04</script>"]:
            self.assertIsNone(kit.validate(line, data))
        self.assertIsNone(kit.validate("Review the data from 0:04 to 0:08.", data))
        self.assertIsNone(kit.validate("Listen to the clusters from 0:04 to 0:08.", data))
        self.assertIsNone(kit.validate("Listen to the audio from 0:04 to 0:12.", data))
        text = "Listen from 0:04 to 0:08. Does the speaker get stuck on a word?"
        self.assertIsNone(kit.validate(text, data))

    @patch.dict(kit.os.environ, {"GEMINI_API_KEY": "mock"})
    @patch.object(kit, "HTTPSConnection")
    async def test_actual_ordered_predictions_in_each_request(self, connection):
        client = connection.return_value
        reply = client.getresponse.return_value
        reply.status = 200
        for scores, summary in [([.9, .7, .1], "Possible signs of stuttering appeared in 1 of 2 four-second clips. The marked part ran from 0:00 to 0:04."),
                                ([.1, .7, .2], "Possible signs of stuttering appeared in 0 of 2 four-second clips. No parts were marked.")]:
            ref = add(scores)
            data = kit.consume(ref, 8)
            reply.read.return_value = json.dumps({"candidates": [
                {"finishReason":"STOP","content":{"parts":[{"text":summary}]}}
            ]}).encode()
            self.assertEqual(kit.generate(data), summary)
            body = client.request.call_args.kwargs["body"].decode()
            self.assertNotIn(ref, body)
            packet = json.loads(json.loads(body)["contents"][0]["parts"][1]["text"])
            self.assertEqual(packet, data)
            self.assertEqual([s["score"] for s in packet["clips"]], scores[::2])
            self.assertEqual(packet["overlapping_windows"][0]["score"], scores[1])
            self.assertTrue(set(packet).isdisjoint({"filename", "audio", "reference", "name"}))
        self.assertEqual(client.request.call_count, 2)

    @patch.object(kit, "HTTPSConnection")
    async def test_failure_fallback(self, connection):
        data = kit.consume(add([.2]), 4)
        with patch.dict(kit.os.environ, {"GEMINI_API_KEY": ""}):
            self.assertIsNone(kit.generate(data))
            connection.assert_not_called()
        with patch.dict(kit.os.environ, {"GEMINI_API_KEY": "mock"}):
            reply = connection.return_value.getresponse.return_value
            reply.status = 429
            self.assertIsNone(kit.generate(data))
            reply.status = 200
            for body in [b'not json', b'{"candidates":[{"finishReason":"SAFETY"}]}']:
                reply.read.return_value = body
                self.assertIsNone(kit.generate(data))
            connection.return_value.getresponse.side_effect = TimeoutError()
            self.assertIsNone(kit.generate(data))
