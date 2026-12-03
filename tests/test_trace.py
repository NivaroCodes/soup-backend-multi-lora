"""CPU tests of the trace log (jobtrace.py): the format, the failure rules and the pass numbers."""
import json
import os
import tempfile
import unittest

import jobtrace
import torch


class Trace(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "trace.jsonl")
        jobtrace.enable(self.path)
        self.addCleanup(jobtrace.enable, None)

    def read(self):
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_event_is_one_json_line_with_time_and_name(self):
        jobtrace.event("queued", job_id="abc", arrival=3)
        jobtrace.event("done", job_id="abc")
        records = self.read()
        self.assertEqual([r["event"] for r in records], ["queued", "done"])
        self.assertEqual(records[0]["job_id"], "abc")
        self.assertEqual(records[0]["arrival"], 3)
        self.assertIsInstance(records[0]["t"], float)
        self.assertLessEqual(records[0]["t"], records[1]["t"])

    def test_nothing_is_written_while_disabled(self):
        jobtrace.enable(None)
        jobtrace.event("queued", job_id="abc")
        self.assertFalse(os.path.exists(self.path))

    def test_an_unwritable_path_is_ignored_and_does_not_raise(self):
        jobtrace.enable(os.path.join(self.tmp.name, "missing-dir", "trace.jsonl"))
        jobtrace.event("queued", job_id="abc")  # must not raise
        jobtrace.event("done", job_id="abc")  # disabled after the first failure: no retry

    def test_values_that_json_cannot_hold_are_written_as_text(self):
        jobtrace.event("oddity", value=object())
        self.assertIn("object", self.read()[0]["value"])

    def test_pass_stats(self):
        stats = jobtrace.pass_stats([10, 5, 3])
        self.assertEqual(stats, {"rows": 3, "longest": 10, "padded_tokens": 30,
                                 "real_tokens": 18, "padding_share": 0.4})

    def test_pass_stats_of_equal_rows_has_no_padding(self):
        self.assertEqual(jobtrace.pass_stats([128] * 4)["padding_share"], 0.0)

    def test_device_memory_is_none_off_the_gpu(self):
        self.assertIsNone(jobtrace.device_memory(torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
