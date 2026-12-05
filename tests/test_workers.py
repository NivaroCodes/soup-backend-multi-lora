"""CPU tests of SOUP_WORKERS: how many devices (workers) are used, and that one worker runs one
queue. A tiny random model stands in for Qwen3-0.6B."""
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import check_single
import server
import trainer
from tests.test_service import job_body


def setUpModule():
    global TMP, BASE
    TMP = tempfile.TemporaryDirectory()
    model_path = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(model_path)
    BASE = trainer.load_base(model_path, device="cpu")


def tearDownModule():
    TMP.cleanup()


class SelectDevices(unittest.TestCase):
    two = ["cuda:0", "cuda:1"]

    def test_default_is_two_when_two_devices_are_visible(self):
        self.assertEqual(server.select_devices(self.two, None), self.two)
        self.assertEqual(server.select_devices(self.two, ""), self.two)
        self.assertEqual(server.select_devices(self.two, "2"), self.two)

    def test_one_uses_only_the_first_device(self):
        self.assertEqual(server.select_devices(self.two, "1"), ["cuda:0"])

    def test_more_than_the_devices_gives_what_there_is(self):
        self.assertEqual(server.select_devices(["cpu"], "2"), ["cpu"])

    def test_other_values_are_refused(self):
        for bad in ("0", "3", "x", "2.0", " 1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                server.select_devices(self.two, bad)


class OneWorkerOneQueue(unittest.TestCase):
    def test_one_base_gives_one_worker_on_one_queue(self):
        # Count the threads this call starts: workers of earlier tests may still be alive.
        real_thread = threading.Thread
        started = []

        def recording(*args, **kwargs):
            if kwargs.get("target") is server._worker:
                started.append(kwargs)
            return real_thread(*args, **kwargs)

        with mock.patch.object(server.threading, "Thread", recording):
            srv = server.make_server([BASE], port=0)
        self.addCleanup(srv.server_close)
        self.assertEqual(len(started), 1)
        self.assertEqual(srv.healthy_workers, 1)
        self.assertIsNotNone(srv.job_queue)

    def test_the_single_worker_takes_jobs_from_the_queue(self):
        srv = server.make_server([BASE], port=0)
        self.addCleanup(srv.server_close)
        resp = server.create_job(job_body(seed=9), srv.tokenizer, srv.job_queue)
        job_id = resp["job_id"]
        self.addCleanup(server.JOBS.pop, job_id, None)
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            with server.LOCK:
                status = server.JOBS[job_id]["status"]
            if status in ("done", "failed"):
                break
            time.sleep(0.05)
        self.assertEqual(status, "done")
        self.assertTrue(srv.job_queue.empty())


if __name__ == "__main__":
    unittest.main()
