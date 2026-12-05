"""CPU tests of hypothesis B (rows sorted by length inside a group) and of the trace timers.
A tiny random model stands in for Qwen3-0.6B."""
import json
import os
import tempfile
import unittest
from unittest import mock

import torch

import check_single
import jobtrace
import server
import trainer
from tests.test_batched import make_job, read_adapter

LOSS_DELTA = 1e-5
WEIGHT_ATOL = 1e-5


def setUpModule():
    global TMP, BASE
    TMP = tempfile.TemporaryDirectory()
    model_path = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(model_path)
    BASE = trainer.load_base(model_path, device="cpu")


def tearDownModule():
    TMP.cleanup()


def train_group(jobs, sort):
    """Losses per (job, step), weights per job, and padded tokens of every pass."""
    losses, shapes = [], []
    hook = BASE.model.model.register_forward_pre_hook(
        lambda module, args, kwargs: shapes.append(tuple(kwargs["input_ids"].shape)),
        with_kwargs=True)
    try:
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(trainer, "SORT_ROWS", sort):
            dirs = [os.path.join(tmp, str(i)) for i in range(len(jobs))]
            trainer.train_job_group(jobs, dirs, BASE,
                                    on_step=lambda i, step, loss: losses.append((i, step, loss)))
            weights = [read_adapter(d)[0] for d in dirs]
    finally:
        hook.remove()
    padded = sum(rows * length for rows, length in shapes)
    return losses, weights, padded


class SortingRows(unittest.TestCase):
    def jobs(self):
        # Rows of very different lengths (words > 0), so that sorting changes the passes.
        return [make_job(1, r=4, batch_size=5, words=4), make_job(2, r=16, batch_size=8, words=9),
                make_job(3, r=8, batch_size=3)]

    def test_sorted_and_unsorted_give_the_same_losses_and_weights(self):
        plain_losses, plain_weights, _ = train_group(self.jobs(), sort=False)
        sorted_losses, sorted_weights, _ = train_group(self.jobs(), sort=True)
        self.assertEqual([(i, s) for i, s, _ in sorted_losses],
                         [(i, s) for i, s, _ in plain_losses])  # same jobs, same steps
        for (_, _, got), (_, _, want) in zip(sorted_losses, plain_losses):
            if want is None:
                self.assertIsNone(got)
            else:
                self.assertAlmostEqual(got, want, delta=LOSS_DELTA)
        for got, want in zip(sorted_weights, plain_weights):
            self.assertEqual(got.keys(), want.keys())
            for name in want:
                torch.testing.assert_close(got[name], want[name], rtol=0, atol=WEIGHT_ATOL,
                                           msg=name)

    def test_sorting_does_not_add_padding(self):
        _, _, plain_padded = train_group(self.jobs(), sort=False)
        _, _, sorted_padded = train_group(self.jobs(), sort=True)
        self.assertLessEqual(sorted_padded, plain_padded)

    def test_the_same_number_of_rows_goes_through_the_model(self):
        """Direct check on group_backward_step. Only the row count is compared here; the job
        binding is checked by the equal weights and losses above."""
        members = [trainer._Member(i, job, "unused", BASE)
                   for i, job in enumerate(self.jobs())]
        work = [(m, [m.examples[i] for i in m.batches[0]]) for m in members]
        seen = {}
        for sort in (False, True):
            passes = []
            hook = BASE.model.model.register_forward_pre_hook(
                lambda module, args, kwargs: passes.append(kwargs["input_ids"].shape[0]),
                with_kwargs=True)
            try:
                stack = trainer.AdapterStack(BASE.model,
                                             {n for m in members for n in m.adapter})
                stack.install()
                try:
                    trainer.group_backward_step(stack, work, 0, "cpu", sort_rows=sort)
                finally:
                    stack.remove()
            finally:
                hook.remove()
            seen[sort] = sorted(passes)
        # The same number of rows goes through the model, whatever the order.
        self.assertEqual(sum(seen[False]), sum(seen[True]))


class Timers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.trace = os.path.join(self.tmp.name, "trace.jsonl")

    def events(self):
        jobtrace.enable(None)  # closes the file before it is read
        with open(self.trace, encoding="utf-8") as f:
            return [json.loads(line) for line in f]

    def test_new_timer_events_are_written(self):
        jobtrace.enable(self.trace)
        self.addCleanup(jobtrace.enable, None)
        jobs = [make_job(1, batch_size=2, words=2), make_job(2, batch_size=2)]
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [os.path.join(tmp, str(i)) for i in range(2)]
            trainer.train_job_group(jobs, dirs, BASE)
        names = {e["event"] for e in self.events()}
        for name in ("lora_init_wait", "lora_init", "adapter_step_loop", "between_passes_cpu"):
            self.assertIn(name, names)
        for e in self.events():
            if e["event"] in ("lora_init_wait", "lora_init", "adapter_step_loop",
                              "between_passes_cpu"):
                self.assertGreaterEqual(e["seconds"], 0.0)

    def test_the_first_pass_of_a_second_call_has_no_between_passes_event(self):
        """between_passes_cpu must not span the time between two calls (queueing, waiting)."""
        jobs = [make_job(1, batch_size=2, words=2), make_job(2, batch_size=2)]
        jobtrace.enable(self.trace)
        self.addCleanup(jobtrace.enable, None)
        with tempfile.TemporaryDirectory() as tmp:
            trainer.train_job_group(jobs, [os.path.join(tmp, str(i)) for i in range(2)], BASE)
            with open(self.trace, encoding="utf-8") as f:
                first_call = sum(1 for _ in f)
            trainer.train_job_group(jobs, [os.path.join(tmp, "b" + str(i)) for i in range(2)],
                                    BASE)
        second = self.events()[first_call:]
        passes = [e for e in second if e["event"] == "pass"]
        between = [e for e in second if e["event"] == "between_passes_cpu"]
        self.assertGreater(len(passes), 1)
        # One event for every pass except the first of the call.
        self.assertEqual(len(between), len(passes) - 1)

    def test_nothing_is_timed_or_written_while_the_trace_is_off(self):
        jobtrace.enable(None)
        class NoClock:  # trainer's own clock: any timer that runs while the trace is off fails
            @staticmethod
            def perf_counter():
                raise AssertionError("timer ran while the trace is off")

        with mock.patch.object(trainer, "time", NoClock):
            with tempfile.TemporaryDirectory() as tmp:
                dirs = [os.path.join(tmp, "0")]
                trainer.train_job_group([make_job(1, batch_size=2)], dirs, BASE)
        self.assertFalse(os.path.exists(self.trace))


if __name__ == "__main__":
    unittest.main()
