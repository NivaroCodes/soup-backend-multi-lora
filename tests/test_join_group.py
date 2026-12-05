"""CPU tests of adding a job to a running group between steps (train_job_group's take_more hook,
AdapterStack.add and the server's queue rules). A tiny random model stands in for Qwen3-0.6B."""
import os
import queue
import tempfile
import unittest
from unittest import mock

import torch

import batched_lora
import check_single
import server
import trainer
from tests.test_batched import FOUR, QV, make_job, read_adapter
from tests.test_service import job_body

ATOL = 1e-5
LOSS_DELTA = 1e-5


def setUpModule():
    global TMP, BASE
    TMP = tempfile.TemporaryDirectory()
    model_path = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(model_path)
    BASE = trainer.load_base(model_path, device="cpu")


def tearDownModule():
    TMP.cleanup()


def run_group(jobs, joining=(), after_steps=3, hook=True):
    """Train jobs as a group. The jobs in joining enter once the group has done after_steps
    steps. Returns (losses {(index, step): loss}, weights per index)."""
    calls, losses = [0], {}
    with tempfile.TemporaryDirectory() as tmp:
        out_dirs = [os.path.join(tmp, str(i)) for i in range(len(jobs))]

        def take_more(n_active):
            calls[0] += 1
            if calls[0] != after_steps + 1:  # the first call is before the first step
                return []
            new = []
            for job in joining:
                out_dirs.append(os.path.join(tmp, str(len(out_dirs))))
                new.append((job, out_dirs[-1]))
            return new

        trainer.train_job_group(
            jobs, out_dirs, BASE,
            on_step=lambda i, step, loss: losses.__setitem__((i, step), loss),
            take_more=take_more if hook else None)
        weights = [read_adapter(d)[0] for d in out_dirs]
    return losses, weights


def run_alone(job):
    losses = {}
    with tempfile.TemporaryDirectory() as out_dir:
        trainer.train_one_job(job, out_dir, base=BASE,
                              on_step=lambda step, loss: losses.__setitem__(step, loss))
        return losses, read_adapter(out_dir)[0]


def assert_weights_close(testcase, got, want):
    testcase.assertEqual(got.keys(), want.keys())
    for name in want:
        torch.testing.assert_close(got[name], want[name], rtol=0, atol=ATOL, msg=name)


class JoiningAGroup(unittest.TestCase):
    def jobs(self):
        # 8 steps each; the joining job has 4 steps (one epoch).
        a = make_job(1, r=4, batch_size=8, epochs=2, words=2)
        b = make_job(2, r=8, batch_size=8, epochs=2)
        c = make_job(3, r=16, batch_size=8, epochs=1, words=3)
        return a, b, c

    def test_a_joined_job_matches_training_it_alone(self):
        a, b, c = self.jobs()
        losses, weights = run_group([a, b], joining=[c], after_steps=3)
        alone_losses, alone_weights = run_alone(c)
        self.assertEqual(sorted(s for (i, s) in losses if i == 2), [1, 2, 3, 4])
        for step, want in alone_losses.items():
            self.assertAlmostEqual(losses[(2, step)], want, delta=LOSS_DELTA)
        assert_weights_close(self, weights[2], alone_weights)

    def test_the_other_jobs_do_not_change(self):
        a, b, c = self.jobs()
        with_c, with_c_weights = run_group([a, b], joining=[c], after_steps=3)
        without, without_weights = run_group([a, b])
        for index in (0, 1):
            steps = sorted(s for (i, s) in without if i == index)
            self.assertEqual(sorted(s for (i, s) in with_c if i == index), steps)  # same steps
            for step in steps:
                self.assertAlmostEqual(with_c[(index, step)], without[(index, step)],
                                       delta=LOSS_DELTA)
            assert_weights_close(self, with_c_weights[index], without_weights[index])

    def test_a_hook_that_adds_nothing_changes_nothing(self):
        a, b, _ = self.jobs()
        hooked, hooked_weights = run_group([a, b], hook=True)
        plain, plain_weights = run_group([a, b], hook=False)
        self.assertEqual(hooked, plain)
        for got, want in zip(hooked_weights, plain_weights):
            for name in want:
                self.assertTrue(torch.equal(got[name], want[name]), name)

    def test_a_job_with_other_targets_can_join(self):
        a = make_job(4, targets=QV, batch_size=8, epochs=2)
        joiner = make_job(5, r=8, targets=FOUR, batch_size=8, epochs=1)
        losses, weights = run_group([a], joining=[joiner], after_steps=2)
        _, alone_weights = run_alone(joiner)
        assert_weights_close(self, weights[1], alone_weights)


class AddToTheStack(unittest.TestCase):
    def test_add_wraps_only_the_new_modules_and_leaves_the_wrapped_ones(self):
        qv = trainer._Member(0, make_job(6, targets=QV), "unused", BASE)
        four = trainer._Member(1, make_job(7, targets=FOUR), "unused", BASE)
        stack = batched_lora.AdapterStack(BASE.model, set(qv.adapter))
        stack.install()
        try:
            before = {name: BASE.model.get_submodule(name) for name in qv.adapter}
            stack.add(four.adapter)
            for name, wrapper in before.items():
                self.assertIs(BASE.model.get_submodule(name), wrapper)  # not touched
            for name in four.adapter:
                layer = BASE.model.get_submodule(name)
                self.assertIsInstance(layer, batched_lora.BatchedLoraLinear)
                self.assertNotIsInstance(layer.base_layer, batched_lora.BatchedLoraLinear)
            stack.install()  # idempotent: nothing is wrapped twice
            for name in four.adapter:
                layer = BASE.model.get_submodule(name)
                self.assertNotIsInstance(layer.base_layer, batched_lora.BatchedLoraLinear)
        finally:
            stack.remove()
        for name in four.adapter:
            self.assertNotIsInstance(BASE.model.get_submodule(name),
                                     batched_lora.BatchedLoraLinear)

    def test_add_while_removed_wraps_nothing_until_install(self):
        qv = trainer._Member(0, make_job(8, targets=QV), "unused", BASE)
        four = trainer._Member(1, make_job(9, targets=FOUR), "unused", BASE)
        stack = batched_lora.AdapterStack(BASE.model, set(qv.adapter))
        stack.install()
        try:
            with stack.removed():
                stack.add(four.adapter)
                for name in four.adapter:
                    self.assertNotIsInstance(BASE.model.get_submodule(name),
                                             batched_lora.BatchedLoraLinear)
            for name in four.adapter:  # removed() puts all the modules of the stack back
                self.assertIsInstance(BASE.model.get_submodule(name),
                                      batched_lora.BatchedLoraLinear)
        finally:
            stack.remove()


class QueueRules(unittest.TestCase):
    def entries(self, *spec):
        q = queue.PriorityQueue()
        for arrival, (tier, solo) in enumerate(spec):
            q.put((server.TIER_PRIORITY[tier], arrival, f"job{arrival}", {"solo": solo}))
        return q

    def ids(self, entries):
        return [e[2] for e in entries]

    def drain(self, q):
        return [q.get()[2] for _ in range(q.qsize())]

    def test_takes_same_tier_in_order_up_to_the_room(self):
        q = self.entries(("batch", False), ("batch", False), ("batch", False))
        pulled = server._pull_same_tier(q, server.TIER_PRIORITY["batch"], 2)
        self.assertEqual(self.ids(pulled), ["job0", "job1"])
        self.assertEqual(self.drain(q), ["job2"])

    def test_no_room_takes_nothing(self):
        q = self.entries(("batch", False))
        self.assertEqual(server._pull_same_tier(q, server.TIER_PRIORITY["batch"], 0), [])
        self.assertEqual(self.drain(q), ["job0"])

    def test_a_fast_job_at_the_head_keeps_its_priority_over_batch_jobs(self):
        q = self.entries(("batch", False), ("fast", False), ("batch", False))
        pulled = server._pull_same_tier(q, server.TIER_PRIORITY["batch"], 4)
        self.assertEqual(pulled, [])  # the fast job is the head of the queue
        self.assertEqual(self.drain(q), ["job1", "job0", "job2"])  # order unchanged

    def test_a_batch_job_is_not_added_to_a_fast_group(self):
        q = self.entries(("fast", False), ("batch", False))
        pulled = server._pull_same_tier(q, server.TIER_PRIORITY["fast"], 4)
        self.assertEqual(self.ids(pulled), ["job0"])
        self.assertEqual(self.drain(q), ["job1"])

    def test_a_job_that_must_run_alone_stays_in_the_queue(self):
        q = self.entries(("batch", False), ("batch", True), ("batch", False))
        pulled = server._pull_same_tier(q, server.TIER_PRIORITY["batch"], 4)
        self.assertEqual(self.ids(pulled), ["job0"])
        self.assertEqual(self.drain(q), ["job1", "job2"])


class GroupInTheServer(unittest.TestCase):
    def register(self, job_id, tier="batch"):
        server.JOBS[job_id] = {"token": "t", "status": "queued", "done_steps": 0,
                               "total_steps": 1, "loss": None, "done_at": None,
                               "adapter": None, "tier": tier}
        self.addCleanup(server.JOBS.pop, job_id, None)

    def test_a_queued_job_of_the_same_tier_joins_the_running_group(self):
        priority = server.TIER_PRIORITY["batch"]
        entries = [(priority, i, f"join-{i}", server.validate(job_body(seed=20 + i)))
                   for i in range(3)]
        for entry in entries:
            self.register(entry[2])
        jobs_queue = queue.PriorityQueue()
        jobs_queue.put(entries[2])  # waiting when the group starts
        ok = server._run_group(entries[:2], BASE, jobs_queue)
        self.assertTrue(ok)
        for entry in entries:
            self.assertEqual(server.JOBS[entry[2]]["status"], "done", entry[2])
            self.assertIsNotNone(server.JOBS[entry[2]]["adapter"])
        self.assertTrue(jobs_queue.empty())


class JoinFailure(unittest.TestCase):
    """A job that cannot join a running group goes back into the queue to run alone. The others
    of the group go on, and none of them gets the status failed."""

    def register(self, job_id, tier="batch"):
        server.JOBS[job_id] = {"token": "t", "status": "queued", "done_steps": 0,
                               "total_steps": 1, "loss": None, "done_at": None,
                               "adapter": None, "tier": tier}
        self.addCleanup(server.JOBS.pop, job_id, None)

    def entries(self):
        a = (server.TIER_PRIORITY["batch"], 0, "fail-a", server.validate(job_body(seed=30)))
        b = (server.TIER_PRIORITY["batch"], 1, "fail-b", server.validate(job_body(seed=31)))
        c = (server.TIER_PRIORITY["batch"], 2, "fail-c", server.validate(job_body(seed=32)))
        for entry in (a, b, c):
            self.register(entry[2])
        return a, b, c

    def run_with_failing_join(self, fail_member, fail_add=False):
        a, b, c = self.entries()
        queue_ = queue.PriorityQueue()
        queue_.put(c)  # waiting when the group starts; it tries to join after the first step
        failed_before = server.STATS["failed"]
        real_member = trainer._Member
        real_add = batched_lora.AdapterStack.add

        def member(index, job, out_dir, base):
            if fail_member and job["train"]["seed"] == 32:
                raise RuntimeError("CUDA out of memory (stub: while creating the LoRA)")
            return real_member(index, job, out_dir, base)

        def add(self, names):
            if fail_add:
                raise RuntimeError("CUDA out of memory (stub: while wrapping the layers)")
            return real_add(self, names)

        with mock.patch.object(trainer, "_Member", member),                 mock.patch.object(batched_lora.AdapterStack, "add", add),                 mock.patch("traceback.print_exc"), mock.patch("builtins.print"):
            ok = server._run_group([a, b], BASE, queue_)
        return (a, b, c), queue_, ok, failed_before

    def check_outcome(self, entries, queue_, ok, failed_before):
        a, b, c = entries
        self.assertTrue(ok)  # the group itself did not fail
        self.assertEqual(server.JOBS[a[2]]["status"], "done")
        self.assertEqual(server.JOBS[b[2]]["status"], "done")
        self.assertIsNotNone(server.JOBS[a[2]]["adapter"])
        self.assertIsNotNone(server.JOBS[b[2]]["adapter"])
        # c is queued again, to run alone, and is not failed
        self.assertEqual(server.JOBS[c[2]]["status"], "queued")
        self.assertEqual(server.JOBS[c[2]]["done_steps"], 0)
        self.assertEqual(server.STATS["failed"], failed_before)
        self.assertEqual(queue_.qsize(), 1)
        priority, arrival, job_id, job = queue_.get()
        self.assertEqual((priority, arrival, job_id), (c[0], c[1], c[2]))  # same place in order
        self.assertTrue(job["solo"])  # it will take the single-adapter path

    def test_out_of_memory_while_creating_the_lora_requeues_the_joiner_solo(self):
        entries, queue_, ok, failed_before = self.run_with_failing_join(fail_member=True)
        self.check_outcome(entries, queue_, ok, failed_before)

    def test_out_of_memory_while_wrapping_the_layers_requeues_the_joiner_solo(self):
        entries, queue_, ok, failed_before = self.run_with_failing_join(
            fail_member=False, fail_add=True)
        self.check_outcome(entries, queue_, ok, failed_before)

    def test_the_requeued_job_then_runs_alone_and_is_done(self):
        entries, queue_, ok, failed_before = self.run_with_failing_join(fail_member=True)
        priority, arrival, job_id, job = queue_.get()
        server._run_job(job_id, job, BASE)  # what the worker does with a solo entry
        self.assertEqual(server.JOBS[job_id]["status"], "done")


class AddIsAllOrNothing(unittest.TestCase):
    def test_a_failed_add_puts_back_the_layers_it_wrapped(self):
        qv = trainer._Member(0, make_job(12, targets=QV), "unused", BASE)
        four = trainer._Member(1, make_job(13, targets=FOUR), "unused", BASE)
        stack = batched_lora.AdapterStack(BASE.model, set(qv.adapter))
        stack.install()
        real_wrapper = batched_lora.BatchedLoraLinear
        made = []

        def flaky(base_layer, name, owner):
            if len(made) == 2:  # the third new layer fails, after two were wrapped
                raise RuntimeError("CUDA out of memory (stub)")
            made.append(name)
            return real_wrapper(base_layer, name, owner)

        try:
            with mock.patch.object(batched_lora, "BatchedLoraLinear", flaky):
                with self.assertRaises(RuntimeError):
                    stack.add(four.adapter)
            self.assertEqual(stack.module_names, sorted(qv.adapter))  # the list is as before
            new_names = set(four.adapter) - set(qv.adapter)  # q_proj and v_proj are shared
            self.assertTrue(new_names)
            for name in new_names:
                self.assertNotIsInstance(BASE.model.get_submodule(name), real_wrapper)
            for name in qv.adapter:  # still wrapped exactly once
                layer = BASE.model.get_submodule(name)
                self.assertIsInstance(layer, real_wrapper)
                self.assertNotIsInstance(layer.base_layer, real_wrapper)
        finally:
            stack.remove()
        for name in qv.adapter:
            self.assertNotIsInstance(BASE.model.get_submodule(name), real_wrapper)
        self.assertEqual(stack.module_names, sorted(qv.adapter))


if __name__ == "__main__":
    unittest.main()
