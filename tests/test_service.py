"""CPU tests with a tiny random model. From the repository root:

    python -m unittest discover -s tests -t . -v
"""
import io
import json
import math
import os
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import torch
from safetensors.torch import load

import check_single
import server
import trainer

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GOOD = {"instruction": "Hi", "output": "Hello"}
CUT = {"instruction": "word " * 400, "output": "x"}  # the answer lies beyond max_len=128
MALFORMED = {"output": "no instruction"}


def setUpModule():
    global TMP, MODEL_PATH, BASE, PRISTINE
    TMP = tempfile.TemporaryDirectory()
    MODEL_PATH = os.path.join(TMP.name, "tiny-model")
    check_single.make_tiny_model(MODEL_PATH)
    BASE = trainer.load_base(MODEL_PATH, device="cpu")
    PRISTINE = {name: value.clone() for name, value in BASE.model.state_dict().items()}


def tearDownModule():
    TMP.cleanup()


def job_body(examples=None, **train):
    body = check_single.demo_job()
    if examples is not None:
        body["examples"] = examples
    body["train"].update(train)
    return body


class CheckExamples(unittest.TestCase):
    def check(self, examples):
        trainer.check_examples(examples, BASE.tokenizer, 128)

    def test_valid_dataset_passes(self):
        self.check([GOOD] * 32)

    def test_malformed_row_is_named(self):
        for function in (trainer.check_examples, trainer.encode_examples):
            with self.assertRaisesRegex(ValueError, r"examples\[1\]: malformed row"):
                function([GOOD, MALFORMED], BASE.tokenizer, 128)

    def test_row_that_breaks_the_chat_template(self):
        with self.assertRaisesRegex(ValueError, r"examples\[1\]: cannot be encoded"):
            self.check([GOOD, dict(GOOD, system=123)])

    def test_one_cut_row_is_named(self):
        with self.assertRaisesRegex(ValueError, r"examples\[2\]: no answer token"):
            self.check([GOOD, GOOD, CUT, GOOD])

    def test_all_rows_cut(self):
        with self.assertRaisesRegex(ValueError, "no example has an answer token"):
            self.check([CUT] * 32)


class Api(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = server.make_server(BASE, port=0)  # 0: any free port
        cls.url = f"http://127.0.0.1:{cls.srv.server_address[1]}"
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def call(self, path, body=None, token=None):
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        request = urllib.request.Request(self.url + path, data=body, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, response.read()
        except urllib.error.HTTPError as error:
            with error:
                return error.code, error.read()

    def submit(self, body):
        code, data = self.call("/v1/jobs", body)
        return code, json.loads(data)

    def wait(self, job):
        for _ in range(600):
            state = json.loads(self.call(f"/v1/jobs/{job['job_id']}", token=job["token"])[1])
            if state["status"] in ("done", "failed"):
                return state
            time.sleep(0.1)
        self.fail("job did not finish")

    def raw(self, request_line, headers=(), body=b"", timeout=10):
        """Send exact bytes (urllib would not send these headers). Returns the status code."""
        head = "\r\n".join([request_line, "Host: test"]).encode()
        for header in headers:
            head += b"\r\n" + header
        with socket.create_connection(self.srv.server_address, timeout=timeout) as sock:
            sock.sendall(head + b"\r\n\r\n" + body)
            reply = b""
            while chunk := sock.recv(65536):  # the server closes after one response
                reply += chunk
        self.assertTrue(reply, "connection closed without a response")
        return int(reply.split()[1])

    def post_raw(self, content_length, body=b"", **kwargs):
        return self.raw("POST /v1/jobs HTTP/1.1", [b"Content-Length: " + content_length],
                        body, **kwargs)

    def test_non_ascii_token_is_404(self):
        job = self.submit(job_body())[1]
        self.assertEqual(self.wait(job)["status"], "done")
        real = job["token"].encode()
        # a lone latin-1 byte, UTF-8 text, and the real token with one such byte added
        for token in (b"\xe9", "токен".encode(), real + b"\xff"):
            for job_id in (job["job_id"], "missing"):
                for suffix in ("", "/adapter"):
                    line = f"GET /v1/jobs/{job_id}{suffix} HTTP/1.1"
                    code = self.raw(line, [b"Authorization: Bearer " + token])
                    self.assertEqual(code, 404, (line, token))
        ok = self.raw(f"GET /v1/jobs/{job['job_id']} HTTP/1.1", [b"Authorization: Bearer " + real])
        self.assertEqual(ok, 200)

    def test_negative_content_length_is_400_at_once(self):
        start = time.monotonic()
        self.assertEqual(self.post_raw(b"-1", timeout=2), 400)
        self.assertLess(time.monotonic() - start, 2)

    def test_content_length_not_a_plain_integer_is_400(self):
        for value in (b"abc", b"", b"+5", b"1.5", b"1_000", b"0x10", b"5, 5", b"\xb2"):
            self.assertEqual(self.post_raw(value, timeout=2), 400, value)

    def test_declared_body_over_limit_is_413(self):
        # No body is sent: a server that tried to read it would run into the timeout.
        for value in (str(server.MAX_BODY_BYTES + 1).encode(), b"9" * 5000):
            self.assertEqual(self.post_raw(value, timeout=2), 413, value[:20])

    def test_body_at_the_limit_is_read(self):
        body = b" " * server.MAX_BODY_BYTES  # read in full, then refused as invalid JSON
        self.assertEqual(self.post_raw(str(len(body)).encode(), body, timeout=60), 400)

    def test_deeply_nested_json_is_400(self):
        self.assert_rejected(b"[" * 100_000 + b"]" * 100_000, "recursion")

    def test_stalled_client_is_disconnected(self):
        """Takes about 30 s: it waits for the server's own timeout."""
        start = time.monotonic()
        with socket.create_connection(self.srv.server_address, timeout=40) as sock:
            sock.sendall(b"GET /v1/stats HTTP/1.1\r\nHost: te")  # the headers never end
            self.assertEqual(sock.recv(65536), b"")  # b"": closed by the server
        waited = time.monotonic() - start
        self.assertGreater(waited, 25)  # closed by the timeout, not at once
        self.assertLess(waited, 40)
        self.assertEqual(self.call("/v1/stats")[0], 200)

    def assert_rejected(self, body, message):
        before = json.loads(self.call("/v1/stats")[1])
        code, reply = self.submit(body)
        after = json.loads(self.call("/v1/stats")[1])
        self.assertEqual(code, 400)
        self.assertRegex(reply["error"], message)
        self.assertLess(len(reply["error"]), 100)
        self.assertEqual(after["rejected"], before["rejected"] + 1)
        self.assertEqual(after["accepted"], before["accepted"])
        self.assertEqual(after["failed"], before["failed"])

    def test_post_malformed_row(self):
        self.assert_rejected(job_body([GOOD] * 31 + [MALFORMED]), r"examples\[31\]")
        self.assert_rejected(job_body([GOOD] * 31 + [dict(GOOD, system=123)]),
                             r"examples\[31\]: cannot be encoded")

    def test_post_answers_cut_by_max_len(self):
        self.assert_rejected(job_body([CUT] * 32), "no example has an answer token")
        self.assert_rejected(job_body([GOOD] * 31 + [CUT]), r"examples\[31\]: no answer token")

    def test_post_other_bad_requests(self):
        for body in ({"tier": "x"}, b"not json", [1, 2], job_body([GOOD] * 31)):
            self.assertEqual(self.call("/v1/jobs", body)[0], 400)

    def with_targets(self, targets):
        body = job_body()
        body["lora"]["targets"] = targets
        return body

    def test_post_targets_nested_list(self):
        for targets in ([["q_proj", "v_proj"]], ["q_proj", ["v_proj"]], ["q_proj", {}]):
            self.assert_rejected(self.with_targets(targets), "lora.targets")

    def test_post_targets_with_a_number(self):
        self.assert_rejected(self.with_targets(["q_proj", 5]), "lora.targets")

    def test_post_targets_allowed_sets(self):
        for targets in sorted(server.ALLOWED_TARGETS):
            code, job = self.submit(self.with_targets(list(targets)))
            self.assertEqual(code, 200, targets)
            self.assertEqual(self.wait(job)["status"], "done", targets)

    def test_valid_job_delivers_adapter(self):
        code, job = self.submit(job_body())
        self.assertEqual(code, 200)
        self.assertEqual(set(job), {"job_id", "token", "tier", "deadline"})
        state = self.wait(job)
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["done_steps"], state["total_steps"])
        self.assertTrue(math.isfinite(state["loss"]))
        code, data = self.call(f"/v1/jobs/{job['job_id']}/adapter", token=job["token"])
        self.assertEqual(code, 200)
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            self.assertEqual(sorted(tar.getnames()), sorted(server.ADAPTER_FILES))

    def test_409_and_404(self):
        release = threading.Event()
        real_train = trainer.train_one_job

        def held_back(*args, **kwargs):  # keeps the job unfinished while we look at it
            release.wait(60)
            return real_train(*args, **kwargs)

        with mock.patch.object(trainer, "train_one_job", held_back):
            job = self.submit(job_body())[1]
            path = f"/v1/jobs/{job['job_id']}"
            try:
                self.assertEqual(self.call(path + "/adapter", token=job["token"])[0], 409)
                for url, token in ((path, "wrong"), (path, None), (path + "/adapter", "wrong"),
                                   (path + "/adapter", None), ("/v1/jobs/missing", job["token"]),
                                   ("/v1/other", job["token"])):
                    self.assertEqual(self.call(url, token=token)[0], 404, (url, token))
                # Sent without a body: the server answers this path without reading one, and
                # closing a socket with unread data can reset it before the reply arrives.
                self.assertEqual(self.raw("POST /v1/other HTTP/1.1"), 404)
            finally:
                release.set()
                self.assertEqual(self.wait(job)["status"], "done")

    def test_concurrent_submissions_during_training(self):
        """Request threads and the worker use the tokenizer at the same time."""
        with ThreadPoolExecutor(8) as pool:
            replies = list(pool.map(self.submit, [job_body(epochs=1)] * 16))
        self.assertEqual([code for code, _ in replies], [200] * 16)
        self.assertEqual({self.wait(job)["status"] for _, job in replies}, {"done"})


class Training(unittest.TestCase):
    def assert_base_unchanged(self):
        state = BASE.model.state_dict()
        self.assertEqual(state.keys(), PRISTINE.keys())
        for name, value in state.items():
            self.assertTrue(torch.equal(value, PRISTINE[name]), name)
        self.assertFalse(any(p.requires_grad for p in BASE.model.parameters()))

    def train(self, body):
        with tempfile.TemporaryDirectory() as out_dir:
            trainer.train_one_job(server.validate(body), out_dir, base=BASE)
            with open(os.path.join(out_dir, "adapter_model.safetensors"), "rb") as f:
                data = f.read()
        self.assert_base_unchanged()
        return load(data)

    def test_isolation_a_b_a(self):
        job_a = job_body()
        job_b = job_body([GOOD] * 40, seed=7, batch_size=5, epochs=1)
        job_b["lora"] = {"r": 16, "alpha": 32, "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]}
        first = self.train(job_a)
        self.train(job_b)
        second = self.train(job_a)
        self.assertEqual(first.keys(), second.keys())
        for name in first:
            self.assertTrue(torch.equal(first[name], second[name]), name)

    def test_empty_step_has_zero_gradient_and_still_moves_weights(self):
        weight = torch.nn.Parameter(torch.ones(3))
        model = torch.nn.Module()
        model.weight = weight
        cut = trainer.encode_examples([CUT], BASE.tokenizer, 128)
        loss, scale = trainer.backward_step(model, cut, 0, "cpu", 1024.0)
        self.assertIsNone(loss)
        self.assertEqual(scale, 1024.0)
        self.assertTrue(torch.equal(weight.grad, torch.zeros(3)))
        torch.optim.AdamW([weight], lr=0.1, weight_decay=0.01).step()
        self.assertTrue(torch.all(weight < 1))  # weight decay was applied

    def test_job_with_empty_steps_reaches_done(self):
        """POST rejects such data, so the job goes to the worker function directly."""
        # batch_size 1: each of the 8 cut rows is a step of its own without answer tokens.
        job = server.validate(job_body([GOOD] * 24 + [CUT] * 8, batch_size=1, epochs=2))
        order = trainer.step_batches(32, 1, 2, job["train"]["seed"])
        empty = [indices[0] >= 24 for indices in order]
        self.assertEqual(sum(empty), 16)

        reports, optimizer_steps = [], []
        real_train, real_step = trainer.train_one_job, torch.optim.AdamW.step

        def recording_train(*args, on_step, **kwargs):
            def record(done, loss):
                reports.append((done, loss))
                on_step(done, loss)
            return real_train(*args, on_step=record, **kwargs)

        def counting_step(self, *args, **kwargs):
            optimizer_steps.append(1)
            return real_step(self, *args, **kwargs)

        server.JOBS["empty-steps"] = {"status": "queued", "done_steps": 0, "loss": None,
                                      "total_steps": job["total_steps"]}
        self.addCleanup(server.JOBS.pop, "empty-steps")
        with mock.patch.object(trainer, "train_one_job", recording_train), \
                mock.patch.object(torch.optim.AdamW, "step", counting_step):
            server._run_job("empty-steps", job, BASE)

        state = server.JOBS["empty-steps"]
        self.assertEqual(state["status"], "done")
        self.assertEqual(state["done_steps"], state["total_steps"])
        self.assertEqual(len(optimizer_steps), job["total_steps"])
        self.assertEqual([done for done, _ in reports], list(range(1, job["total_steps"] + 1)))
        previous = None
        for is_empty, (_, loss) in zip(empty, reports):
            if is_empty:
                self.assertEqual(loss, previous)  # the last defined loss is repeated
            else:
                self.assertTrue(math.isfinite(loss))
            previous = loss
        self.assertTrue(math.isfinite(state["loss"]))
        with tarfile.open(fileobj=io.BytesIO(state["adapter"])) as tar:
            weights = tar.extractfile("adapter_model.safetensors").read()
        self.assertTrue(all(torch.isfinite(v).all() for v in load(weights).values()))
        self.assert_base_unchanged()

    def test_trainer_still_refuses_a_dataset_without_answers(self):
        with self.assertRaisesRegex(ValueError, "no example has an answer token"):
            self.train(job_body([CUT] * 32))
        self.assert_base_unchanged()


def full_logits_loss_sum(model, examples, pad_id, device):
    """The earlier answer_loss_sum, kept as the reference: logits for every position."""
    input_ids = trainer._pad([ex["input_ids"] for ex in examples], pad_id, device)
    attention_mask = trainer._pad([ex["attention_mask"] for ex in examples], 0, device)
    labels = trainer._pad([ex["labels"] for ex in examples], trainer.IGNORE_INDEX, device)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
    targets = labels[:, 1:]
    is_answer = targets != trainer.IGNORE_INDEX
    return torch.nn.functional.cross_entropy(
        logits[:, :-1][is_answer].float(), targets[is_answer], reduction="sum")


class AnswerLoss(unittest.TestCase):
    CHUNK = 7  # small, so that a micro-batch needs several chunks

    def setUp(self):
        base = trainer.load_base(MODEL_PATH, device="cpu")
        self.model = trainer.get_peft_model(base.model, trainer.LoraConfig(
            r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "down_proj"],
            lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
        self.model.train()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        with torch.no_grad():  # with the zero init of lora_B, the lora_A gradients are zero
            generator = torch.Generator().manual_seed(1)
            for p in self.params:
                p.add_(torch.randn(p.shape, generator=generator) * 0.02)
        self.head = self.model.get_base_model().get_output_embeddings()
        # Rows of different lengths (padding), and one row without an answer token.
        rows = [GOOD, {"instruction": "Count to three, please.", "output": "One, two, three."},
                CUT, {"instruction": "Why?", "output": "Because."}] * 2
        self.batch = trainer.encode_examples(rows, base.tokenizer, 128)
        self.pad_id = base.tokenizer.pad_token_id

    def step(self, loss_function):
        with mock.patch.object(trainer, "answer_loss_sum", loss_function), \
                mock.patch.object(trainer, "LOSS_CHUNK_SIZE", self.CHUNK):
            loss, scale = trainer.backward_step(self.model, self.batch, self.pad_id, "cpu", 1024.0)
        return loss, scale, [p.grad.clone() for p in self.params]

    def test_loss_and_gradients_equal_the_full_logits_version(self):
        old_loss, old_scale, old_grads = self.step(full_logits_loss_sum)
        new_loss, new_scale, new_grads = self.step(trainer.answer_loss_sum)
        self.assertEqual(new_scale, old_scale)
        self.assertAlmostEqual(new_loss, old_loss, delta=1e-5)
        self.assertTrue(all(g.abs().max() > 0 for g in old_grads))
        for new, old in zip(new_grads, old_grads):
            torch.testing.assert_close(new, old, rtol=1e-4, atol=1e-6)

    def test_lm_head_gets_only_answer_positions_in_chunks(self):
        micro = self.batch[:4]
        n_answers = trainer.count_answer_tokens(micro)
        self.assertGreater(n_answers, 2 * self.CHUNK)
        shapes = []
        hook = self.head.register_forward_pre_hook(
            lambda module, args: shapes.append(tuple(args[0].shape)))
        self.addCleanup(hook.remove)
        body = self.model.get_base_model().model
        body_calls = []
        body_hook = body.register_forward_pre_hook(lambda module, args: body_calls.append(1))
        self.addCleanup(body_hook.remove)

        with mock.patch.object(trainer, "LOSS_CHUNK_SIZE", self.CHUNK):
            loss = trainer.answer_loss_sum(self.model, micro, self.pad_id, "cpu")
        forward = list(shapes)
        self.assertEqual(sum(shape[0] for shape in forward), n_answers)
        loss.backward()

        for shape in shapes:  # also the recomputation during backward
            self.assertEqual(len(shape), 2, shape)  # never (batch, sequence, hidden)
            self.assertLessEqual(shape[0], self.CHUNK)
        self.assertEqual(sum(shape[0] for shape in shapes[len(forward):]), n_answers)
        self.assertEqual(len(body_calls), 1)

    def test_chunk_logits_are_not_kept_for_backward(self):
        saved = []

        def pack(tensor):
            saved.append(tuple(tensor.shape))
            return tensor

        vocab = self.head.out_features
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            trainer.answer_loss_sum(self.model, self.batch[:4], self.pad_id, "cpu")
        self.assertTrue(saved)
        self.assertEqual([s for s in saved if len(s) >= 2 and s[-1] == vocab], [])


class Workers(unittest.TestCase):
    """The queue and the worker threads. All but one test replace the trainer with a stub."""

    def make_server(self, bases):
        srv = server.make_server(bases, port=0)
        self.addCleanup(srv.server_close)
        return srv

    @staticmethod
    def stub_bases(count):
        # A stub trainer never touches the model, so a placeholder per worker is enough.
        return [trainer.Base(torch.nn.Module(), BASE.tokenizer, torch.device("cpu"))
                for _ in range(count)]

    def submit(self, srv, seed, tier="fast"):
        body = dict(job_body(seed=seed), tier=tier)
        return server.create_job(body, srv.tokenizer, srv.job_queue)["job_id"]

    def wait(self, *job_ids):
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            with server.LOCK:
                states = [server.JOBS[job_id]["status"] for job_id in job_ids]
            if all(state in ("done", "failed") for state in states):
                return states
            time.sleep(0.01)
        self.fail(f"jobs did not finish: {states}")

    @staticmethod
    def write_stub_adapter(out_dir):
        for name in server.ADAPTER_FILES:
            with open(os.path.join(out_dir, name), "wb") as f:
                f.write(b"stub")

    def assert_pristine(self, base):
        state = base.model.state_dict()
        self.assertEqual(state.keys(), PRISTINE.keys())
        for name, value in state.items():
            self.assertTrue(torch.equal(value, PRISTINE[name]), name)

    def test_two_workers_train_two_jobs_at_the_same_time(self):
        both_inside = threading.Barrier(2)
        used = []

        def stub(job, out_dir, base=None, on_step=None):
            both_inside.wait(10)  # breaks, and so fails the job, if the other never arrives
            used.append(base)
            self.write_stub_adapter(out_dir)

        bases = self.stub_bases(2)
        srv = self.make_server(bases)
        with mock.patch.object(trainer, "train_one_job", stub):
            states = self.wait(self.submit(srv, 1), self.submit(srv, 2, "batch"))
        self.assertEqual(states, ["done", "done"])
        self.assertEqual({id(base) for base in used}, {id(base) for base in bases})

    def test_fast_jobs_run_before_batch_jobs_that_arrived_earlier(self):
        started, release, order = threading.Event(), threading.Event(), []

        def stub(job, out_dir, base=None, on_step=None):
            order.append(job["train"]["seed"])
            started.set()
            release.wait(30)
            self.write_stub_adapter(out_dir)

        srv = self.make_server(self.stub_bases(1))
        with mock.patch.object(trainer, "train_one_job", stub):
            ids = [self.submit(srv, 0, "batch")]
            try:
                self.assertTrue(started.wait(10))  # the only worker is now busy
                for seed, tier in ((1, "batch"), (2, "batch"), (3, "fast"), (4, "batch"),
                                   (5, "fast")):
                    ids.append(self.submit(srv, seed, tier))
            finally:
                release.set()
                self.wait(*ids)
        self.assertEqual(order, [0, 3, 5, 1, 2, 4])  # the running batch job is not interrupted

    def test_failed_job_is_marked_failed_and_the_worker_continues(self):
        def stub(job, out_dir, base=None, on_step=None):
            if job["train"]["seed"] == 1:
                raise RuntimeError("stub failure")
            self.write_stub_adapter(out_dir)

        srv = self.make_server(self.stub_bases(1))
        failed_before = server.STATS["failed"]
        with mock.patch.object(trainer, "train_one_job", stub), \
                mock.patch("traceback.print_exc"):
            states = self.wait(self.submit(srv, 1), self.submit(srv, 2))
        self.assertEqual(states, ["failed", "done"])
        self.assertEqual(server.STATS["failed"], failed_before + 1)

    def test_concurrent_adapters_equal_those_trained_alone(self):
        """Real trainer on the CPU. The delay after seeding lets the other job reseed the
        global generator before the LoRA initialisation, if nothing prevents that."""
        seeds = (11, 22)

        def weights(tar_bytes):
            with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
                return load(tar.extractfile("adapter_model.safetensors").read())

        alone = []
        for seed in seeds:
            with tempfile.TemporaryDirectory() as out_dir:
                trainer.train_one_job(server.validate(job_body(seed=seed)), out_dir, base=BASE)
                alone.append(weights(server._tar_adapter(out_dir)))

        both_inside = threading.Barrier(2)
        real_train, real_seed = trainer.train_one_job, torch.manual_seed

        def together(*args, **kwargs):
            both_inside.wait(30)
            return real_train(*args, **kwargs)

        def slow_seed(seed):
            result = real_seed(seed)
            time.sleep(0.3)
            return result

        bases = [trainer.load_base(MODEL_PATH, device="cpu") for _ in seeds]
        srv = self.make_server(bases)
        with mock.patch.object(trainer, "train_one_job", together), \
                mock.patch.object(torch, "manual_seed", slow_seed):
            ids = [self.submit(srv, seed) for seed in seeds]
            self.assertEqual(self.wait(*ids), ["done", "done"])
        for job_id, expected in zip(ids, alone):
            got = weights(server.JOBS[job_id]["adapter"])
            self.assertEqual(got.keys(), expected.keys())
            for name in got:
                self.assertTrue(torch.equal(got[name], expected[name]), name)
        for base in bases:  # unload() left every worker's base clean
            self.assert_pristine(base)

    def test_workers_must_not_share_a_base_model(self):
        with self.assertRaisesRegex(ValueError, "own base model"):
            server.make_server([BASE, BASE], port=0)

    def test_training_devices(self):
        for count, expected in ((0, ["cpu"]), (1, ["cuda:0"]), (2, ["cuda:0", "cuda:1"])):
            with mock.patch.object(torch.cuda, "is_available", return_value=count > 0), \
                    mock.patch.object(torch.cuda, "device_count", return_value=count):
                self.assertEqual(trainer.training_devices(), expected)


class Recovery(unittest.TestCase):
    """What a worker does after a failed job."""

    make_server = Workers.make_server
    submit = Workers.submit
    wait = Workers.wait
    write_stub_adapter = staticmethod(Workers.write_stub_adapter)

    @staticmethod
    def lora_modules(model):
        return [name for name, _ in model.named_modules() if "lora" in name]

    @staticmethod
    def weights(tar_bytes):
        with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
            return load(tar.extractfile("adapter_model.safetensors").read())

    def wait_until(self, condition):
        deadline = time.monotonic() + 30
        while not condition():
            self.assertLess(time.monotonic(), deadline, "condition not reached")
            time.sleep(0.01)

    def test_failure_inside_get_peft_model_does_not_reach_the_next_job(self):
        """The real trainer and PEFT. The error is raised after the LoRA layers are in."""
        with tempfile.TemporaryDirectory() as out_dir:
            trainer.train_one_job(server.validate(job_body(seed=2)), out_dir, base=BASE)
            alone = self.weights(server._tar_adapter(out_dir))

        real_peft, real_train = trainer.get_peft_model, trainer.train_one_job
        left_behind, before_each_job, old_models, old_alive = [], [], [], []

        def failing_once(model, config):
            wrapped = real_peft(model, config)
            if not left_behind:
                left_behind.append(self.lora_modules(model))
                raise RuntimeError("stub: out of memory")
            return wrapped

        def watching_train(job, out_dir, base=None, on_step=None):
            before_each_job.append(self.lora_modules(base.model))
            if old_models:
                old_alive.append(old_models[0]() is not None)
            else:
                old_models.append(weakref.ref(base.model))
            return real_train(job, out_dir, base=base, on_step=on_step)

        # No reference to the base is kept here: only then can it be seen to be freed.
        srv = self.make_server(trainer.load_base(MODEL_PATH, device="cpu"))
        with mock.patch.object(trainer, "get_peft_model", failing_once), \
                mock.patch.object(trainer, "train_one_job", watching_train), \
                mock.patch("traceback.print_exc"):
            first, second = self.submit(srv, 1), self.submit(srv, 2)
            self.assertEqual(self.wait(first, second), ["failed", "done"])

        self.assertTrue(left_behind[0])  # the failure really left LoRA layers in the old base
        self.assertEqual(before_each_job, [[], []])
        self.assertEqual(old_alive, [False])  # discarded, not merely replaced
        self.assertIsNone(server.JOBS[first]["adapter"])
        got = self.weights(server.JOBS[second]["adapter"])
        self.assertEqual(got.keys(), alone.keys())
        for name in got:
            self.assertTrue(torch.equal(got[name], alone[name]), name)
        self.assertEqual(srv.healthy_workers, 1)

    def test_failure_in_the_training_loop_reloads_on_the_same_device_under_the_lock(self):
        real_load, real_step = trainer.load_base, torch.optim.AdamW.step
        reloads, steps = [], []

        def recording_load(path, device=None):
            reloads.append((path, device, trainer.LORA_INIT_LOCK.locked(),
                            threading.current_thread().name))
            return real_load(path, device=device)

        def failing_once(optimizer, *args, **kwargs):
            steps.append(1)
            if len(steps) == 1:
                raise RuntimeError("stub: out of memory")
            return real_step(optimizer, *args, **kwargs)

        srv = self.make_server(trainer.load_base(MODEL_PATH, device="cpu"))
        with mock.patch.object(trainer, "load_base", recording_load), \
                mock.patch.object(torch.optim.AdamW, "step", failing_once), \
                mock.patch("traceback.print_exc"):
            states = self.wait(self.submit(srv, 1), self.submit(srv, 2))
        self.assertEqual(states, ["failed", "done"])
        self.assertEqual(reloads, [(MODEL_PATH, torch.device("cpu"), True, "worker-cpu")])

    def loaded_stubs(self, count):
        """Stub bases with a model path, so that a worker tries to reload them."""
        return [trainer.Base(torch.nn.Module(), BASE.tokenizer, torch.device("cpu"), "stub")
                for _ in range(count)]

    def test_failed_reload_stops_one_worker_and_the_other_finishes(self):
        both_inside, release = threading.Barrier(2), threading.Event()
        used = {}

        def stub(job, out_dir, base=None, on_step=None):
            seed = job["train"]["seed"]
            used[seed] = base
            if seed in (1, 2):
                both_inside.wait(10)  # one job on each worker
            if seed == 1:
                raise RuntimeError("stub failure")
            if seed == 2:
                release.wait(30)  # holds the healthy worker while the other one gives up
            self.write_stub_adapter(out_dir)

        srv = self.make_server(self.loaded_stubs(2))
        with mock.patch.object(trainer, "train_one_job", stub), \
                mock.patch.object(trainer, "load_base", side_effect=OSError("stub")) as reload, \
                mock.patch("traceback.print_exc"), mock.patch("builtins.print") as log:
            ids = [self.submit(srv, seed) for seed in (1, 2, 3, 4, 5)]
            try:
                self.wait_until(lambda: srv.healthy_workers == 1)
                with server.LOCK:  # the unhealthy worker left the queued jobs alone
                    self.assertEqual([server.JOBS[i]["status"] for i in ids[2:]], ["queued"] * 3)
            finally:
                release.set()
            self.assertEqual(self.wait(*ids), ["failed"] + ["done"] * 4)
        self.assertEqual(reload.call_count, 1)
        for seed in (3, 4, 5):
            self.assertIs(used[seed], used[2])
        self.assertIsNot(used[1], used[2])
        self.assertIn("UNHEALTHY", " ".join(str(call) for call in log.call_args_list))

    def test_without_a_healthy_worker_queued_and_new_jobs_fail(self):
        started, release, trained = threading.Event(), threading.Event(), []

        def stub(job, out_dir, base=None, on_step=None):
            trained.append(job["train"]["seed"])
            started.set()
            release.wait(30)
            raise RuntimeError("stub failure")

        srv = self.make_server(self.loaded_stubs(1))
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.shutdown)  # runs before server_close
        failed_before = server.STATS["failed"]
        with mock.patch.object(trainer, "train_one_job", stub), \
                mock.patch.object(trainer, "load_base", side_effect=OSError("stub")), \
                mock.patch("traceback.print_exc"), mock.patch("builtins.print"):
            ids = [self.submit(srv, 1)]
            try:
                self.assertTrue(started.wait(10))
                ids.append(self.submit(srv, 2))  # already queued when the worker gives up
            finally:
                release.set()
            self.assertEqual(self.wait(*ids), ["failed"] * 2)
            ids.append(self.submit(srv, 3))  # submitted afterwards
            self.assertEqual(self.wait(*ids), ["failed"] * 3)
        self.assertEqual(trained, [1])
        self.assertEqual(srv.healthy_workers, 0)
        self.assertEqual(server.STATS["failed"], failed_before + 3)
        self.assertEqual([server.JOBS[i]["adapter"] for i in ids], [None] * 3)
        url = f"http://127.0.0.1:{srv.server_address[1]}/v1/stats"
        with urllib.request.urlopen(url, timeout=10) as response:  # the process still serves
            self.assertEqual(response.status, 200)


class SmokeScript(unittest.TestCase):
    def test_check_single_tiny(self):
        result = subprocess.run([sys.executable, os.path.join(REPO, "check_single.py"), "--tiny"],
                                capture_output=True, text=True, timeout=600)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("mean answer-token loss after training", result.stdout)


if __name__ == "__main__":
    unittest.main()
