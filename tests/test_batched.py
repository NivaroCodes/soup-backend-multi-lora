"""CPU tests of batched multi-adapter training with a tiny random model.

The tiny model is fp32 on the CPU, and batched and single-adapter results then differ only by
rounding (other matrix routines, other padding widths). One test converts the base to fp16 to
go through the dtype casts of the GPU path; it is not a test of GPU arithmetic.
"""
import json
import os
import tempfile
import threading
import time
import unittest
from unittest import mock

import torch
from safetensors.torch import load

import batched_lora
import check_single
import server
import trainer
from tests.test_service import CUT, GOOD, Workers, job_body

# The largest difference seen between batched and single-adapter weights is about 3e-7 with an
# fp32 base and 1.4e-5 with an fp16 base (one longer fp16 case is looser, see Fp16Base).
# Trained lora_B weights are about 1e-3, so a row that used the wrong adapter would be far
# outside ATOL and FP16_ATOL.
ATOL = 2e-6
# fp16 rounding differs with the pass sizes. AdamW turns rounding noise in directions with a
# (near) zero gradient into steps of about lr, so after a few steps a weight can differ by up to
# about 8e-4 (lr is at most 2e-4); the losses agree to about 1e-5. The fp32 tests keep the strict
# tolerance (ATOL) and check the logic; these fp16 tests check that nothing is off by much.
FP16_ATOL = 1e-3
LOSS_DELTA = 1e-5
FP16_LOSS_DELTA = 1e-4
QV = ["q_proj", "v_proj"]
FOUR, SEVEN = (list(targets) for targets in sorted(server.ALLOWED_TARGETS, key=len)[1:])


def setUpModule():
    global TMP, MODEL_PATH, BASE, PRISTINE
    TMP = tempfile.TemporaryDirectory()
    MODEL_PATH = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(MODEL_PATH)
    BASE = trainer.load_base(MODEL_PATH, device="cpu")
    PRISTINE = {name: value.clone() for name, value in BASE.model.state_dict().items()}


def tearDownModule():
    TMP.cleanup()


def make_job(seed, r=8, targets=QV, batch_size=8, epochs=1, lr=2e-4, n=32, words=0):
    """words > 0 gives rows of different lengths, so that the passes need padding."""
    examples = [{"instruction": f"What is {i} plus {i}? " + "very " * (words * (i % 3)),
                 "output": f"The answer is {2 * i}."} for i in range(n)]
    body = job_body(examples, seed=seed, batch_size=batch_size, epochs=epochs, lr=lr)
    body["lora"] = {"r": r, "alpha": 2 * r, "targets": list(targets)}
    return server.validate(body)


def varied_jobs(targets=(QV, QV, QV)):
    """Three jobs that differ in rank (up to 64), seed, batch size, epochs, learning rate,
    number of steps and sequence lengths."""
    return [make_job(1, r=4, targets=targets[0], batch_size=8, epochs=2),
            make_job(2, r=64, targets=targets[1], batch_size=5, lr=1e-4, n=40, words=4),
            make_job(3, r=16, targets=targets[2], batch_size=16, epochs=2, lr=1.5e-4, n=48,
                     words=9)]


def read_adapter(out_dir):
    with open(os.path.join(out_dir, "adapter_model.safetensors"), "rb") as f:
        weights = load(f.read())
    with open(os.path.join(out_dir, "adapter_config.json"), encoding="utf-8") as f:
        config = json.load(f)
    config["target_modules"] = sorted(config["target_modules"])  # PEFT writes a set
    return weights, config


class Base(unittest.TestCase):
    base_dtype_atol, loss_delta = ATOL, LOSS_DELTA

    def assert_base_unchanged(self, base=None):
        model = (base or BASE).model
        state = model.state_dict()
        self.assertEqual(state.keys(), PRISTINE.keys())
        for name, value in state.items():
            self.assertTrue(torch.equal(value.float(), PRISTINE[name]), name)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertFalse(any(isinstance(m, batched_lora.BatchedLoraLinear)
                             for m in model.modules()))

    def single(self, job, base=None):
        """(weights, config, losses of every step) from the single-adapter path."""
        losses = []
        with tempfile.TemporaryDirectory() as out_dir:
            trainer.train_one_job(job, out_dir, base=base or BASE,
                                  on_step=lambda done, loss: losses.append(loss))
            return (*read_adapter(out_dir), losses)

    def group(self, jobs, base=None):
        """The same for every job of a group; None for a dropped job. Also checks callbacks."""
        losses = [[] for _ in jobs]
        done, failed = [], []

        def on_step(i, steps, loss):
            losses[i].append(loss)
            self.assertEqual(steps, len(losses[i]))

        with tempfile.TemporaryDirectory() as tmp:
            out_dirs = [os.path.join(tmp, str(i)) for i in range(len(jobs))]

            def on_done(i, loss):
                read_adapter(out_dirs[i])  # the files exist when the job is reported done
                done.append(i)

            trainer.train_job_group(jobs, out_dirs, base or BASE, on_step=on_step,
                                    on_done=on_done, on_failed=lambda i, e: failed.append(i))
            self.done, self.failed = done, failed
            return [None if i in failed else (*read_adapter(out_dirs[i]), losses[i])
                    for i in range(len(jobs))]

    def assert_same_result(self, got, expected):
        weights, config, losses = got
        self.assertEqual(config, expected[1])
        self.assertEqual(sorted(weights), sorted(expected[0]))
        for name in weights:
            self.assertEqual(weights[name].dtype, torch.float32, name)
            torch.testing.assert_close(weights[name], expected[0][name], rtol=0,
                                       atol=self.base_dtype_atol, msg=name)
        self.assertEqual(len(losses), len(expected[2]))
        for step, (loss, other) in enumerate(zip(losses, expected[2])):
            self.assertAlmostEqual(loss, other, delta=self.loss_delta, msg=f"step {step + 1}")


class Equivalence(Base):
    def check(self, jobs):
        alone = [self.single(job) for job in jobs]
        for got, expected in zip(self.group(jobs), alone, strict=True):
            self.assert_same_result(got, expected)
        self.assert_base_unchanged()

    def test_q_v_targets_with_ranks_up_to_64(self):
        self.check(varied_jobs())

    def test_all_target_sets_in_one_group(self):
        self.check(varied_jobs((SEVEN, QV, FOUR)))

    def test_jobs_that_share_all_seven_targets(self):
        self.check(varied_jobs((SEVEN, SEVEN, SEVEN)))

    def test_group_of_one(self):
        self.check([make_job(5, r=64, targets=SEVEN, words=3)])

    def test_finished_jobs_are_delivered_before_the_longer_ones_end(self):
        jobs = [make_job(1, epochs=2), make_job(2, batch_size=16), make_job(3)]  # 8, 2, 4 steps
        self.group(jobs)
        self.assertEqual(self.done, [1, 2, 0])

    def test_clipping_sees_one_job_at_a_time(self):
        real_clip = torch.nn.utils.clip_grad_norm_
        norms = []

        def recording_clip(params, max_norm):
            self.assertEqual(max_norm, 1.0)
            norm = real_clip(params, max_norm)
            norms.append(norm.item())
            return norm

        jobs = [make_job(1, r=64), make_job(2, r=4, targets=SEVEN)]
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", recording_clip):
            alone = []
            for job in jobs:
                norms.clear()
                self.single(job)
                alone.append(list(norms))
            norms.clear()
            self.group(jobs)
        self.assertGreater(max(map(max, alone)), 1.0)  # clipping is really active
        for index in range(2):  # equal steps: the calls alternate between the two jobs
            self.assertEqual(len(norms[index::2]), len(alone[index]))
            for got, expected in zip(norms[index::2], alone[index]):
                self.assertAlmostEqual(got, expected, delta=1e-5)

    def test_steps_and_micro_batches_without_answers(self):
        """Job 0 has steps without any answer token; job 1 has micro-batches without one
        inside steps that have some."""
        bodies = [job_body([GOOD] * 24 + [CUT] * 8, batch_size=1),
                  job_body([GOOD] * 8 + [CUT] * 24, batch_size=16, epochs=2, seed=7)]
        jobs = [server.validate(body) for body in bodies]
        self.check(jobs)


class Fp16Base(Equivalence):
    """The equivalence cases again, with the base weights and activations in fp16."""
    base_dtype_atol, loss_delta = FP16_ATOL, FP16_LOSS_DELTA

    @classmethod
    def setUpClass(cls):
        cls.fp16 = trainer.load_base(MODEL_PATH, device="cpu")
        cls.fp16.model.half()

    def single(self, job, base=None):
        return super().single(job, base or self.fp16)

    def group(self, jobs, base=None):
        return super().group(jobs, base or self.fp16)

    def assert_base_unchanged(self, base=None):
        self.assertTrue(all(p.dtype == torch.float16 for p in self.fp16.model.parameters()))

    def test_steps_and_micro_batches_without_answers(self):
        """32 steps with very small gradients. Where rounding noise is as large as a gradient,
        AdamW still moves by about lr, so single weight entries can differ by that much: up to
        2e-4 was seen (5 of 3584 entries above FP16_ATOL). The fp32 run of this case, with the
        tight limit, is the check of the logic."""
        self.base_dtype_atol, self.loss_delta = 1e-3, 2e-4
        super().test_steps_and_micro_batches_without_answers()

    def test_group_of_one(self):
        # One group pass against the single path's passes of 4 rows: other fp16 rounding. The
        # largest weight difference seen is about 6e-4 (r=64, all targets); the losses agree to
        # 3e-6. The fp32 run of this case, with the tight limit, is the check of the logic.
        self.base_dtype_atol = 1e-3
        super().test_group_of_one()

    test_clipping_sees_one_job_at_a_time = None  # does not depend on the base dtype
    test_finished_jobs_are_delivered_before_the_longer_ones_end = None


class Isolation(Base):
    """A job's result does not depend on who shares its passes (within rounding)."""

    def test_adding_neighbours_does_not_change_a_job(self):
        job = make_job(11, r=16, epochs=2)
        long_rows = make_job(12, r=64, targets=SEVEN, batch_size=16, words=12, n=48)
        other = make_job(13, r=4, targets=FOUR, batch_size=3, lr=1e-4)
        alone = self.group([job])[0]
        for jobs, position in (([job, long_rows], 0), ([long_rows, job], 1),
                               ([other, job, long_rows], 1)):
            self.assert_same_result(self.group(jobs)[position], alone)
        self.assert_base_unchanged()

    def test_same_data_different_seed_stays_different(self):
        """Guards the row index: with a wrong one, neighbours would get each other's update."""
        jobs = [make_job(21), make_job(22)]
        first, second = self.group(jobs)
        self.assertTrue(any((first[0][name] - second[0][name]).abs().max() > 1000 * ATOL
                            for name in first[0]))

    def overflowing(self, index, above_scale):
        """Job index gets infinite gradients while its loss scale is above above_scale."""
        real_member = trainer._Member

        def member(i, *args):
            made = real_member(i, *args)
            if i == index:
                made.params[0].register_hook(
                    lambda g: g * float("inf") if made.loss_scale > above_scale else g)
            return made

        return mock.patch.object(trainer, "_Member", member)

    def count_rows(self):
        """Rows of every body pass."""
        rows = []
        hook = BASE.model.model.register_forward_pre_hook(
            lambda module, args, kwargs: rows.append(kwargs["input_ids"].shape[0]),
            with_kwargs=True)
        self.addCleanup(hook.remove)
        return rows

    def test_overflow_recomputes_only_the_job_that_overflowed(self):
        jobs = [make_job(31), make_job(32, r=16)]  # 4 steps of 8 rows each
        alone = [self.single(job) for job in jobs]
        rows = self.count_rows()
        with self.overflowing(1, above_scale=trainer.INITIAL_LOSS_SCALE / 2):
            got = self.group(jobs)
        for result, expected in zip(got, alone):
            self.assert_same_result(result, expected)
        # Step 1: 16 rows in four passes, then 8 rows (job 1 alone, half the scale) in two. The
        # smaller scale is kept, so no later step overflows.
        self.assertEqual(rows, [16, 8, 16, 16, 16])

    def test_job_without_finite_gradients_is_dropped_alone(self):
        jobs = [make_job(41), make_job(42, targets=SEVEN), make_job(43, r=64)]
        alone = [self.single(job) for job in jobs]
        with self.overflowing(1, above_scale=0):
            got = self.group(jobs)
        self.assertEqual(self.failed, [1])
        self.assertEqual(sorted(self.done), [0, 2])
        self.assert_same_result(got[0], alone[0])
        self.assert_same_result(got[2], alone[2])
        self.assert_base_unchanged()

    def test_base_is_restored_after_an_error_in_the_group(self):
        def boom(i, steps, loss):
            raise RuntimeError("stub")

        with tempfile.TemporaryDirectory() as tmp, self.assertRaisesRegex(RuntimeError, "stub"):
            trainer.train_job_group([make_job(1, targets=SEVEN), make_job(2)],
                                    [os.path.join(tmp, "a"), os.path.join(tmp, "b")], BASE,
                                    on_step=boom)
        self.assert_base_unchanged()

    def test_single_adapter_path_is_unaffected_by_an_earlier_group(self):
        job = make_job(51, r=16, targets=SEVEN)
        before = self.single(job)
        self.group(varied_jobs((SEVEN, QV, FOUR)))
        after = self.single(job)
        for name in before[0]:
            self.assertTrue(torch.equal(before[0][name], after[0][name]), name)


class ForwardPasses(Base):
    def passes(self, jobs):
        """(body passes with the flag off, with the flag on) for these jobs."""
        calls = []
        hook = BASE.model.model.register_forward_pre_hook(lambda module, args: calls.append(1))
        self.addCleanup(hook.remove)
        for job in jobs:
            self.single(job)
        off = len(calls)
        calls.clear()
        self.group(jobs)
        return off, len(calls)

    def test_four_equal_jobs(self):
        # 8 steps; 4 jobs * 8 rows = 32 short rows per step: one pass per step. Off: 4 jobs
        # * 2 passes per step. The cap uses up the saving: both need 64 passes.
        self.assertEqual(self.passes([make_job(s, epochs=2) for s in range(4)]), (64, 8))

    def test_four_jobs_with_the_largest_batch(self):
        # 2 steps of 64 rows: 16 passes per step, as when the jobs are trained one by one.
        self.assertEqual(self.passes([make_job(s, batch_size=16) for s in range(4)]), (32, 2))

    def test_a_step_needs_as_many_passes_as_its_rows_need(self):
        # Steps 1-2: 24 rows, 6 passes. Steps 3-4: 8 rows, 2 passes. Off: 2*4 + 4*2.
        self.assertEqual(self.passes([make_job(1, batch_size=16), make_job(2)]), (16, 4))

    def test_four_jobs_of_batch_2_need_two_passes_per_step(self):
        # The worst case of the smoke script: 8 rows per step, 16 steps. Before the cap that was
        # one pass of 8 rows per step (16 passes); now two of 4 (32). Off: 4 jobs * 16 steps.
        self.assertEqual(self.passes([make_job(s, batch_size=2) for s in range(4)]),
                         (64, 16))


class TokenCap(Base):
    """group_backward_step cuts the rows of a group into chunks: rows times the longest row of
    the chunk stay within max_tokens."""

    def step(self, jobs, max_tokens, rows=None):
        """(losses, [[grad of every parameter] per job]) of the first step of these jobs.
        rows, if given, collects the (rows, length) shape of every forward pass."""
        members = [trainer._Member(i, job, "unused", BASE) for i, job in enumerate(jobs)]
        generator = torch.Generator().manual_seed(0)
        for member in members:  # B starts at zero, so A would have no gradient: make both real
            for p in member.params:
                p.data = torch.randn(p.shape, generator=generator) * 0.05
        stack = batched_lora.AdapterStack(BASE.model, {n for m in members for n in m.adapter})
        work = [(m, [m.examples[i] for i in m.batches[0]]) for m in members]
        if rows is not None:
            hook = BASE.model.model.register_forward_pre_hook(
                lambda module, args, kwargs: rows.append(tuple(kwargs["input_ids"].shape)),
                with_kwargs=True)
            self.addCleanup(hook.remove)
        try:
            stack.install()
            BASE.model.train()
            base_model = BASE.model.model
            base_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
            try:
                losses, failed = trainer.group_backward_step(stack, work, 0, "cpu",
                                                             max_tokens=max_tokens)
            finally:
                BASE.model.gradient_checkpointing_disable()
        finally:
            stack.remove()
        self.assertEqual(failed, [])
        return losses, [[p.grad.clone() for p in m.params] for m in members]

    def test_split_and_unsplit_agree(self):
        """Chunking changes the passes, not the losses and gradients (with checkpointing on)."""
        jobs = [make_job(1, r=4, batch_size=5, words=4), make_job(2, r=16, targets=SEVEN,
                batch_size=8, words=9), make_job(3, r=8, batch_size=3)]
        passes = []
        whole_losses, whole = self.step(jobs, max_tokens=10 ** 6, rows=passes)
        self.assertEqual(len(passes), 1)
        longest = passes[0][1]
        for max_tokens in (7 * longest, 4 * longest, longest):
            losses, grads = self.step(jobs, max_tokens=max_tokens)
            self.assertEqual(losses.keys(), whole_losses.keys())
            for index in losses:
                self.assertAlmostEqual(losses[index], whole_losses[index], delta=LOSS_DELTA)
                for got, expected in zip(grads[index], whole[index]):
                    self.assertGreater(expected.abs().max().item(), 0)
                    torch.testing.assert_close(got, expected, rtol=1e-4, atol=1e-6)

    def test_no_forward_pass_exceeds_the_token_limit(self):
        jobs = [make_job(1, batch_size=5, words=4), make_job(2, batch_size=8, words=9),
                make_job(3, batch_size=3)]
        passes = []
        self.step(jobs, max_tokens=10 ** 6, rows=passes)
        longest = passes[0][1]
        for max_tokens in (3 * longest, 2 * longest + 1):
            passes = []
            self.step(jobs, max_tokens=max_tokens, rows=passes)
            self.assertGreater(len(passes), 1)
            for n_rows, length in passes:
                self.assertLessEqual(n_rows * length, max_tokens)

    def test_a_row_longer_than_the_limit_runs_alone(self):
        passes = []
        self.step([make_job(1, batch_size=4, words=4)], max_tokens=1, rows=passes)
        self.assertEqual([n_rows for n_rows, _ in passes], [1] * 4)

    def test_chunks_keep_order_and_the_limit(self):
        rows = [{"input_ids": [0] * n} for n in (100, 100, 300, 50, 50, 50, 50, 5000, 10)]
        chunks = trainer._chunk_by_tokens([("job", row) for row in rows], 400)
        self.assertEqual([[len(e[-1]["input_ids"]) for e in c] for c in chunks],
                         [[100, 100], [300], [50, 50, 50, 50], [5000], [10]])
        self.assertEqual([e[-1] for c in chunks for e in c], rows)

    def test_default_cap_in_a_whole_group_run(self):
        passes = []
        hook = BASE.model.model.register_forward_pre_hook(
            lambda module, args, kwargs: passes.append(tuple(kwargs["input_ids"].shape)),
            with_kwargs=True)
        self.addCleanup(hook.remove)
        self.group([make_job(s, batch_size=3, words=2) for s in range(4)])
        self.assertTrue(passes)
        for n_rows, length in passes:
            self.assertLessEqual(n_rows * length, trainer.MAX_GROUP_TOKENS)


class Grouping(unittest.TestCase):
    """Which queued jobs a worker takes together."""

    def take(self, entries):
        jobs = server.queue.PriorityQueue()
        for priority, arrival, job in entries:
            jobs.put((priority, arrival, f"job{arrival}", job))
        group = server._take_group(jobs, jobs.get())
        left = [jobs.get()[1] for _ in range(jobs.qsize())]
        return [entry[1] for entry in group], left

    def test_up_to_the_limit_in_arrival_order(self):
        taken, left = self.take([(0, i, {}) for i in range(6)])
        self.assertEqual((taken, left), ([0, 1, 2, 3], [4, 5]))

    def test_one_tier_only(self):
        taken, left = self.take([(1, 0, {}), (0, 1, {}), (0, 2, {}), (1, 3, {})])
        self.assertEqual((taken, left), ([1, 2], [0, 3]))

    def test_a_job_that_must_run_alone_is_not_grouped(self):
        solo = {"solo": True}
        self.assertEqual(self.take([(0, 0, solo), (0, 1, {})]), ([0], [1]))
        self.assertEqual(self.take([(0, 0, {}), (0, 1, solo), (0, 2, {})]), ([0], [1, 2]))


class BatchedServer(Base):
    """The worker with the flag on and off. The first job is held back, so that the others
    are all queued when the worker becomes free."""

    wait = Workers.wait
    weights = ("adapter_config.json", "adapter_model.safetensors")

    def run_jobs(self, batched, seeds, group_trainer=None, solo_trainer=None, reloads=0):
        """Returns (job ids after the first, sizes of the groups, seeds trained alone).

        reloads is the number of base reloads the run must cause. The worker reloads after it
        has marked its jobs, so this also waits for the reloads: one that was still running
        when the test ends would overlap the next test's model load, and from_pretrained
        changes process-wide torch state.
        """
        release, started = threading.Event(), threading.Event()
        groups, solos = [], []
        real_one, real_group = trainer.train_one_job, trainer.train_job_group

        def one(job, out_dir, base=None, on_step=None):
            if job["train"]["seed"] == 0 and not started.is_set():  # flag off: held here
                started.set()
                release.wait(60)
            solos.append(job["train"]["seed"])
            return (solo_trainer or real_one)(job, out_dir, base=base, on_step=on_step)

        def many(jobs, *args, **kwargs):
            seeds = [job["train"]["seed"] for job in jobs]
            if 0 in seeds and not started.is_set():
                # The first job holds the worker; the others queue up and join its group.
                started.set()
                release.wait(60)
            groups.append(seeds)
            return (group_trainer or real_group)(jobs, *args, **kwargs)

        real_reload, reloaded = server._load_clean_base, []

        def counting_reload(model_path, device):
            fresh = real_reload(model_path, device)
            reloaded.append(1)
            return fresh

        base = trainer.load_base(MODEL_PATH, device="cpu")
        srv = server.make_server(base, port=0, batched=batched)
        self.addCleanup(srv.server_close)
        with mock.patch.object(trainer, "train_one_job", one), \
                mock.patch.object(trainer, "train_job_group", many),                 mock.patch.object(server, "_load_clean_base", counting_reload), \
                mock.patch("traceback.print_exc"), mock.patch("builtins.print"):
            submit = lambda seed: server.create_job(  # noqa: E731
                job_body(seed=seed), srv.tokenizer, srv.job_queue)["job_id"]
            first = submit(0)
            try:
                self.assertTrue(started.wait(30))
                ids = [submit(seed) for seed in seeds]
            finally:
                release.set()
            self.states = self.wait(first, *ids)[1:]
            deadline = time.monotonic() + 60
            while len(reloaded) < reloads and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(len(reloaded), reloads)
        return ids, groups, solos

    def assert_adapters_equal_those_trained_alone(self, ids, seeds):
        for job_id, seed in zip(ids, seeds):
            expected = self.single(server.validate(job_body(seed=seed)))
            record = server.JOBS[job_id]
            self.assertEqual(record["done_steps"], record["total_steps"])
            self.assertAlmostEqual(record["loss"], expected[2][-1], delta=LOSS_DELTA)
            with server.tarfile.open(fileobj=server.io.BytesIO(record["adapter"])) as tar:
                self.assertEqual(sorted(tar.getnames()), sorted(self.weights))
                got = load(tar.extractfile("adapter_model.safetensors").read())
            for name in expected[0]:
                torch.testing.assert_close(got[name], expected[0][name], rtol=0, atol=ATOL)

    def test_flag_is_off_by_default(self):
        srv = server.make_server(trainer.load_base(MODEL_PATH, device="cpu"), port=0)
        self.addCleanup(srv.server_close)
        self.assertFalse(srv.batched)

    def test_flag_off_trains_one_job_at_a_time(self):
        ids, groups, solos = self.run_jobs(False, [1, 2, 3])
        self.assertEqual((groups, solos), ([], [0, 1, 2, 3]))
        self.assertEqual(self.states, ["done"] * 3)

    def test_flag_on_trains_the_queued_jobs_together(self):
        ids, groups, solos = self.run_jobs(True, [1, 2, 3])
        self.assertEqual((groups, solos), ([[0]], []))  # 1, 2, 3 joined the group of 0
        self.assertEqual(self.states, ["done"] * 3)
        self.assert_adapters_equal_those_trained_alone(ids, [1, 2, 3])

    def test_after_a_group_error_each_job_runs_alone(self):
        """The group dies after a step, as with out of memory. Job 2 also fails on its own."""
        real_one = trainer.train_one_job

        def failing_group(jobs, out_dirs, base, on_step=None, **kwargs):
            on_step(0, 1, 1.0)
            raise RuntimeError("stub: out of memory")

        def solo(job, *args, **kwargs):
            if job["train"]["seed"] == 2:
                raise RuntimeError("stub: this job is broken")
            return real_one(job, *args, **kwargs)

        done, failed = server.STATS["done"], server.STATS["failed"]
        # Three reloads: after the group of 0, after the group of 1, 2, 3, and after job 2.
        ids, groups, solos = self.run_jobs(True, [1, 2, 3], failing_group, solo, reloads=3)
        self.assertEqual((groups, solos), ([[0], [1, 2, 3]], [0, 1, 2, 3]))
        self.assertEqual(self.states, ["done", "failed", "done"])
        self.assertEqual(server.STATS["done"], done + 3)  # also the held-back first job
        self.assertEqual(server.STATS["failed"], failed + 1)  # once, and only job 2
        self.assert_adapters_equal_those_trained_alone([ids[0], ids[2]], [1, 3])

    def test_a_dropped_job_fails_and_the_base_is_reloaded(self):
        real_group = trainer.train_job_group
        real_member = trainer._Member

        def member(i, *args):
            made = real_member(i, *args)
            if i == 1:
                made.params[0].register_hook(lambda g: g * float("inf"))
            return made

        def group(*args, **kwargs):
            with mock.patch.object(trainer, "_Member", member):
                return real_group(*args, **kwargs)

        ids, groups, solos = self.run_jobs(True, [1, 2, 3], group, reloads=1)
        self.assertEqual((groups, solos), ([[0]], []))  # 1, 2, 3 joined; the dropped one failed
        self.assertEqual(self.states, ["failed", "done", "done"])


class TracedPasses(Base):
    """With the trace on, every pass of a group is logged with its shape and memory."""

    def test_each_pass_is_logged_with_its_shape(self):
        import jobtrace
        import tempfile as tf
        import os as _os
        import json as _json

        with tf.TemporaryDirectory() as tmp:
            path = _os.path.join(tmp, "trace.jsonl")
            jobtrace.enable(path)
            try:
                self.group([make_job(s, batch_size=2, words=2) for s in range(4)])
            finally:
                jobtrace.enable(None)
            with open(path, encoding="utf-8") as f:
                passes = [r for r in map(_json.loads, f) if r["event"] == "pass"]
        self.assertTrue(passes)
        for p in passes:
            self.assertEqual(p["rows"], sum(p["rows_per_job"]))
            self.assertEqual(len(p["members"]), len(p["rows_per_job"]))
            self.assertEqual(p["padded_tokens"], p["rows"] * p["longest"])
            self.assertLessEqual(p["real_tokens"], p["padded_tokens"])
            self.assertIsNone(p["memory_before"])  # CPU: no device memory


if __name__ == "__main__":
    unittest.main()
