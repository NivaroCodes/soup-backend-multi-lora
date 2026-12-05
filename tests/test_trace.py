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

    def test_a_missing_folder_is_created_and_written_to(self):
        self.path = os.path.join(self.tmp.name, "new", "nested", "trace.jsonl")
        jobtrace.enable(self.path)
        jobtrace.event("queued", job_id="abc")
        self.assertEqual(self.read()[0]["job_id"], "abc")

    def test_an_unwritable_path_is_ignored_and_does_not_raise(self):
        blocker = os.path.join(self.tmp.name, "a-file")
        with open(blocker, "w", encoding="utf-8") as f:
            f.write("x")
        jobtrace.enable(os.path.join(blocker, "trace.jsonl"))  # its parent is a file
        jobtrace.event("queued", job_id="abc")  # must not raise
        jobtrace.event("done", job_id="abc")  # disabled after the first failure: no retry

    def test_values_that_json_cannot_hold_are_written_as_text(self):
        jobtrace.event("oddity", value=object())
        self.assertIn("object", self.read()[0]["value"])

    def test_the_environment_switches_the_trace_on_only_when_the_variable_is_set(self):
        from unittest import mock
        jobtrace.enable(None)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SOUP_TRACE_LOG", None)
            jobtrace.enable_from_env()
            self.assertFalse(jobtrace.enabled())
        with mock.patch.dict(os.environ, {"SOUP_TRACE_LOG": self.path}):
            jobtrace.enable_from_env()
            self.assertTrue(jobtrace.enabled())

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
