"""Job API of the Soup backend (brief section 1.2).

Milestone 2a: one worker thread per CUDA device, each with its own copy of the frozen base
model, trains one job at a time (see trainer.py). A free worker takes the queued fast-tier job
that arrived first or, if no fast job waits, the batch job that arrived first.

With SOUP_BATCHED=1 (off by default) a worker also takes the next queued jobs of the same tier,
up to MAX_GROUP_SIZE, and trains them together in shared forward passes.
"""
import gc
import io
import itertools
import json
import os
import queue
import re
import secrets
import tarfile
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import jobtrace

ALLOWED_TARGETS = {
    ("q_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
MAX_BODY_BYTES = 16 * 1024 * 1024  # not set by the brief: protects the server's memory
# Batched mode only. One forward pass holds up to MAX_GROUP_SIZE * trainer.MICRO_BATCH_SIZE
# rows. Not yet measured on a GPU.
MAX_GROUP_SIZE = 4

LOCK = threading.Lock()
JOBS = {}  # job_id -> dict(token, status, done_steps, total_steps, loss, done_at, adapter, tier)
STATS = {"accepted": 0, "rejected": 0, "done": 0, "failed": 0}
TIER_PRIORITY = {"fast": 0, "batch": 1}  # lower is taken first
ARRIVALS = itertools.count()  # arrival order of the submissions; unique, so there are no ties


class BadJob(ValueError):
    pass


def _num(x, name, lo, hi, kind=float):
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise BadJob(f"{name} must be a number")
    if not (lo <= x <= hi):
        raise BadJob(f"{name} out of range [{lo}, {hi}]")
    if kind is int and int(x) != x:
        raise BadJob(f"{name} must be an integer")
    return kind(x)


def validate(body):
    """Return the normalised job or raise BadJob. Ranges are from brief section 1.3."""
    if not isinstance(body, dict):
        raise BadJob("body must be an object")
    tier = body.get("tier")
    if tier not in ("fast", "batch"):
        raise BadJob("tier must be fast or batch")
    lora = body.get("lora")
    if not isinstance(lora, dict):
        raise BadJob("lora missing")
    r = _num(lora.get("r"), "lora.r", 4, 64, int)
    alpha = _num(lora.get("alpha"), "lora.alpha", 0, 1e9, int)
    if alpha != 2 * r:
        raise BadJob("lora.alpha must be 2 * r")
    targets = lora.get("targets")
    # The string check comes first: the set lookup would raise TypeError on a nested list.
    if (not isinstance(targets, list) or not all(isinstance(t, str) for t in targets)
            or tuple(targets) not in ALLOWED_TARGETS):
        raise BadJob("lora.targets must be one of the allowed sets")
    train = body.get("train")
    if not isinstance(train, dict):
        raise BadJob("train missing")
    lr = _num(train.get("lr"), "train.lr", 1e-4, 2e-4)
    epochs = _num(train.get("epochs"), "train.epochs", 1, 2, int)
    batch_size = _num(train.get("batch_size"), "train.batch_size", 1, 16, int)
    max_len = _num(train.get("max_len"), "train.max_len", 128, 1024, int)
    seed = _num(train.get("seed"), "train.seed", -(2**63), 2**63 - 1, int)
    examples = body.get("examples")
    if not isinstance(examples, list) or not (32 <= len(examples) <= 320):
        raise BadJob("examples must be a list of 32..320 records")
    for i, ex in enumerate(examples):
        if not isinstance(ex, dict):
            raise BadJob(f"examples[{i}] must be an object")
        for key in ("instruction", "output"):
            if not isinstance(ex.get(key), str):
                raise BadJob(f"examples[{i}].{key} must be a string")
        if "input" in ex and not isinstance(ex["input"], str):
            raise BadJob(f"examples[{i}].input must be a string")
    total = -(-len(examples) // batch_size) * epochs  # ceil(n / bs) * epochs, brief 1.4
    return {
        "tier": tier, "lora": {"r": r, "alpha": alpha, "targets": list(targets)},
        "train": {"lr": lr, "epochs": epochs, "batch_size": batch_size, "max_len": max_len, "seed": seed},
        "examples": examples, "total_steps": total,
    }


def _tar_adapter(adapter_dir):
    """Tar with exactly the two adapter files (PEFT also writes a README.md: left out)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in ADAPTER_FILES:
            with open(os.path.join(adapter_dir, name), "rb") as f:
                data = f.read()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _mark_failed(job_id):
    with LOCK:
        JOBS[job_id]["status"] = "failed"
        STATS["failed"] += 1
    jobtrace.event("failed", job_id=job_id)


def _run_job(job_id, job, base):
    """Train one job and record the outcome. Returns False if the job failed."""
    from trainer import train_one_job  # imported here so the API does not need torch to load

    def on_step(done_steps, loss):
        if done_steps == 1:
            jobtrace.event("first_step", job_id=job_id)
        with LOCK:
            JOBS[job_id].update(done_steps=done_steps, loss=loss)

    with LOCK:
        JOBS[job_id]["status"] = "running"
    jobtrace.event("job_start", job_id=job_id, mode="single",
                   memory_before=jobtrace.device_memory(base.device))
    try:
        with tempfile.TemporaryDirectory() as out_dir:
            train_one_job(job, out_dir, base=base, on_step=on_step)
            adapter = _tar_adapter(out_dir)
    except BaseException as e:  # one bad job must not stop the worker, whatever it raises
        traceback.print_exc()
        if "out of memory" in str(e):
            jobtrace.event("oom", job_id=job_id, mode="single", error=str(e)[:200],
                           memory_before=None)
        _mark_failed(job_id)
        return False
    jobtrace.event("adapter_saved", job_id=job_id, bytes=len(adapter))
    with LOCK:
        JOBS[job_id].update(status="done", done_at=time.time(), adapter=adapter)
        STATS["done"] += 1
    jobtrace.event("done", job_id=job_id)
    return True


def _take_group(job_queue, first):
    """first plus the jobs that are next in the queue and may train with it. Never waits.

    Only jobs of one tier train together, so that a fast job is not slowed down by batch jobs.
    A job that has to run alone is not grouped.
    """
    group = [first]
    while not first[-1].get("solo") and len(group) < MAX_GROUP_SIZE:
        try:
            entry = job_queue.get_nowait()
        except queue.Empty:
            break
        if entry[0] != first[0] or entry[-1].get("solo"):
            job_queue.put(entry)  # its place is kept: the order is (priority, arrival)
            break
        group.append(entry)
    return group


def _pull_same_tier(job_queue, tier, room):
    """Up to room queue entries of this tier from the head of the queue, in queue order. Never
    waits. It stops at the first entry of another tier (a fast job waiting at the head keeps
    its priority over batch jobs behind it) or one that must run alone; that entry stays in
    its place."""
    pulled = []
    while len(pulled) < room:
        try:
            entry = job_queue.get_nowait()
        except queue.Empty:
            break
        if entry[0] != tier or entry[-1].get("solo"):
            job_queue.put(entry)  # its place is kept: the order is (priority, arrival)
            break
        pulled.append(entry)
    return pulled


def _run_group(group, base, job_queue):
    """Train the queue entries of one group together. Returns False if the base must be
    reloaded: a job failed, or the group as a whole did.

    After a group failure it is unknown which job caused it, so none of the unfinished ones is
    marked failed: they go back into the queue, each to be trained alone from the start.
    """
    from trainer import train_job_group

    ids = [entry[2] for entry in group]
    finished, failed = set(), set()

    def on_step(i, done_steps, loss):
        if done_steps == 1:
            jobtrace.event("first_step", job_id=ids[i])
        with LOCK:
            JOBS[ids[i]].update(done_steps=done_steps, loss=loss)

    def on_done(i, loss):
        adapter = _tar_adapter(out_dirs[i])
        jobtrace.event("adapter_saved", job_id=ids[i], bytes=len(adapter))
        with LOCK:
            JOBS[ids[i]].update(status="done", done_at=time.time(), adapter=adapter)
            STATS["done"] += 1
        jobtrace.event("done", job_id=ids[i])
        finished.add(i)

    def on_failed(i, error):
        print(f"job {ids[i]} failed: {error}", flush=True)
        _mark_failed(ids[i])
        failed.add(i)

    with LOCK:
        for job_id in ids:
            JOBS[job_id]["status"] = "running"
    # The index of a job in a pass is its position in ids.
    jobtrace.event("group_start", job_ids=ids, size=len(ids),
                   memory_before=jobtrace.device_memory(base.device))
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out_dirs = [os.path.join(tmp, str(i)) for i in range(len(group))]

            joining = {}  # out_dir of a job that is being joined -> its queue entry

            def take_more(n_active):
                """Queue entries of the same tier for the running group, before its next step.
                They are only taken from the queue here; on_joined or on_join_failed says what
                became of each one."""
                joined = []
                for entry in _pull_same_tier(job_queue, group[0][0],
                                             MAX_GROUP_SIZE - n_active):
                    out_dir = os.path.join(tmp, f"join-{entry[2]}")
                    joining[out_dir] = entry
                    joined.append((entry[-1], out_dir))
                return joined

            def on_joined(index, out_dir):
                entry = joining.pop(out_dir)
                assert index == len(ids), "trainer and server disagree on the indexes"
                ids.append(entry[2])
                group.append(entry)
                out_dirs.append(out_dir)
                with LOCK:
                    JOBS[entry[2]]["status"] = "running"
                jobtrace.event("group_join", job_id=entry[2], index=index)

            def on_join_failed(out_dir, error):
                """The job goes back into the queue to run alone; the group goes on."""
                entry = joining.pop(out_dir)
                job_id = entry[2]
                print(f"job {job_id} could not join the running group: {error}", flush=True)
                with LOCK:
                    JOBS[job_id].update(status="queued", done_steps=0, loss=None)
                jobtrace.event("requeued", job_id=job_id, reason="join")
                job_queue.put((entry[0], entry[1], job_id, dict(entry[-1], solo=True)))

            train_job_group([entry[-1] for entry in group], out_dirs, base,
                            on_step=on_step, on_done=on_done, on_failed=on_failed,
                            take_more=take_more, on_joined=on_joined,
                            on_join_failed=on_join_failed)
    except BaseException as e:  # as in _run_job: the worker must survive
        traceback.print_exc()
        if "out of memory" in str(e):
            jobtrace.event("oom", job_ids=ids, mode="group", error=str(e)[:200])
        for i, (priority, arrival, job_id, job) in enumerate(group):
            if i in finished or i in failed:
                continue
            with LOCK:
                JOBS[job_id].update(status="queued", done_steps=0, loss=None)
            jobtrace.event("requeued", job_id=job_id)
            job_queue.put((priority, arrival, job_id, dict(job, solo=True)))
        return False
    return not failed


def _load_clean_base(model_path, device):
    """Load a replacement for a base that the caller no longer references."""
    import trainer

    gc.collect()  # frees the old model if reference cycles still hold it
    if device.type == "cuda":
        import torch
        torch.cuda.empty_cache()
    # from_pretrained changes torch's default dtype and init functions for the whole process,
    # so it must not overlap the other worker's LoRA initialisation (or its reload).
    with trainer.LORA_INIT_LOCK:
        return trainer.load_base(model_path, device=device)


def _worker(srv, slot):
    name = threading.current_thread().name
    # pop(): Thread keeps its arguments while it runs, and they must not keep the model alive.
    base = slot.pop()
    while True:
        entry = srv.job_queue.get()
        if srv.batched and not entry[-1].get("solo"):
            # Every job of batched mode runs in a group, even alone, so that others can join it.
            # A job that must run alone (it failed in a group) takes the single-adapter path.
            group = _take_group(srv.job_queue, entry)
            job_id = ", ".join(item[2] for item in group)
            ok = _run_group(group, base, srv.job_queue)
        else:
            *_, job_id, job = entry
            ok = _run_job(job_id, job, base)
        if ok:
            continue
        # A failed job may have left LoRA layers or other damage in the base: replace it.
        model_path, device = base.model_path, base.device
        if model_path is None:  # built by hand (test stubs): there is nothing to load it from
            continue
        print(f"{name}: job {job_id} failed, reloading the base model", flush=True)
        base = None  # discarded before the load, so that two copies never occupy the device
        try:
            base = _load_clean_base(model_path, device)
        except BaseException:
            traceback.print_exc()
            break
        print(f"{name}: clean base model loaded", flush=True)

    with LOCK:
        srv.healthy_workers -= 1
        remaining = srv.healthy_workers
    print(f"{name}: UNHEALTHY, the base model reload failed; this worker takes no more jobs "
          f"({remaining} healthy worker(s) left)", flush=True)
    if remaining:
        return  # the other workers take the queued jobs from the shared queue
    # The last worker stays only to fail the queued and all later jobs: none may wait forever.
    print("no healthy worker is left: queued and new jobs are marked failed", flush=True)
    while True:
        *_, job_id, _ = srv.job_queue.get()
        _mark_failed(job_id)


def create_job(body, tokenizer, jobs):
    from trainer import check_examples

    arrival = next(ARRIVALS)  # taken before the checks, whose duration depends on the data
    jobtrace.event("received", arrival=arrival)
    job = validate(body)
    # Rejected here (400), not accepted and failed later: data that cannot be trained on.
    check_examples(job["examples"], tokenizer, job["train"]["max_len"])
    job_id = uuid.uuid4().hex[:12]  # server-assigned, may differ from the sent job_id
    token = secrets.token_hex(16)
    with LOCK:
        JOBS[job_id] = {"token": token, "status": "queued", "done_steps": 0,
                        "total_steps": job["total_steps"], "loss": None, "done_at": None,
                        "adapter": None, "tier": job["tier"]}
        STATS["accepted"] += 1
    jobs.put((TIER_PRIORITY[job["tier"]], arrival, job_id, job))
    jobtrace.event("queued", job_id=job_id, arrival=arrival, tier=job["tier"],
                   total_steps=job["total_steps"])
    return {"job_id": job_id, "token": token, "tier": job["tier"], "deadline": int(time.time()) + 60}


def _same_token(sent, expected):
    """Constant-time comparison. On bytes: compare_digest rejects non-ASCII strings."""
    try:
        return secrets.compare_digest(sent.encode("utf-8"), expected.encode("utf-8"))
    except UnicodeError:
        return False


def _lookup(job_id, auth):
    """Same 404 for a missing job, a wrong token and no token (brief 1.2)."""
    with LOCK:
        j = JOBS.get(job_id)
        if j is None or not auth or not _same_token(auth, j["token"]):
            return None
        return dict(j)


class Handler(BaseHTTPRequestHandler):
    server_version = "soup-backend/0.1"
    timeout = 30  # seconds: a client that is silent or stalls for this long is disconnected

    def _send(self, code, body=b"", ctype="application/json"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _bearer(self):
        h = self.headers.get("Authorization", "")
        return h[7:] if h.startswith("Bearer ") else None

    def _reject(self, code, message):
        with LOCK:
            STATS["rejected"] += 1
        self._send(code, {"error": message})

    def do_POST(self):
        if self.path != "/v1/jobs":
            return self._send(404, {"error": "not found"})
        # The length is checked before anything is read: read(-1) would wait for the client
        # to close the connection.
        length = self.headers.get("Content-Length", "0").strip(" \t")
        if not re.fullmatch(r"[0-9]+", length):
            return self._reject(400, "invalid Content-Length")
        digits = length.lstrip("0") or "0"
        # Digits are counted first: int() refuses strings of more than 4300 digits.
        if len(digits) > len(str(MAX_BODY_BYTES)) or int(digits) > MAX_BODY_BYTES:
            return self._reject(413, "request body too large")
        try:
            body = json.loads(self.rfile.read(int(digits)) or b"{}")
            resp = create_job(body, self.server.tokenizer, self.server.job_queue)
        except (BadJob, ValueError, RecursionError) as e:  # RecursionError: very deep JSON
            return self._reject(400, str(e))
        self._send(200, resp)

    def do_GET(self):
        m = re.fullmatch(r"/v1/jobs/([A-Za-z0-9_-]{1,64})(/adapter)?", self.path)
        if self.path == "/v1/stats":
            with LOCK:
                return self._send(200, {**STATS, "jobs": len(JOBS)})
        if not m:
            return self._send(404, {"error": "not found"})
        j = _lookup(m.group(1), self._bearer())
        if j is None:
            return self._send(404, {"error": "not found"})
        if m.group(2) is None:
            return self._send(200, {"status": j["status"], "done_steps": j["done_steps"],
                                    "total_steps": j["total_steps"], "loss": j["loss"], "done_at": j["done_at"]})
        if j["status"] != "done":
            return self._send(409, {"error": "adapter not ready"})
        jobtrace.event("downloaded", job_id=m.group(1), bytes=len(j["adapter"]))
        return self._send(200, j["adapter"], ctype="application/x-tar")

    def log_message(self, *args):
        pass


def make_server(bases, port=8000, batched=False):
    """Start one training worker per base and return the HTTP server (not yet serving).

    bases is one trainer.Base or a list of them. A job adds LoRA layers to its worker's base,
    so no two workers may have the same model. batched=True lets a worker train several queued
    jobs together.
    """
    bases = bases if isinstance(bases, list) else [bases]
    if len({id(base.model) for base in bases}) != len(bases):
        raise ValueError("every worker needs its own base model")
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    srv.tokenizer = bases[0].tokenizer  # used to check the examples of a submitted job
    srv.job_queue = queue.PriorityQueue()  # shared: a job goes to whichever worker is free
    srv.healthy_workers = len(bases)
    srv.batched = batched
    for base in bases:
        threading.Thread(target=_worker, args=(srv, [base]),
                         name=f"worker-{base.device}", daemon=True).start()
    return srv


def select_devices(devices, setting):
    """The devices to train on: the first SOUP_WORKERS of them. setting is "1" or "2" (default
    "2"); with fewer devices than that, every device is used."""
    if setting is None or setting == "":
        setting = "2"
    if setting not in ("1", "2"):
        raise ValueError(f"SOUP_WORKERS must be 1 or 2, not {setting!r}")
    return devices[:int(setting)]


def load_bases(model_path, setting=None):
    """Load one frozen base per selected training device, one after another, and log the memory.
    setting is SOUP_WORKERS (read from the environment when not given)."""
    import torch
    import trainer

    if setting is None:
        setting = os.environ.get("SOUP_WORKERS")
    devices = select_devices(trainer.training_devices(), setting)
    print(f"training devices: {', '.join(devices)} (one worker each)", flush=True)
    if devices == ["cpu"]:
        print("no CUDA device is visible: running one worker on the CPU", flush=True)
    elif len(devices) == 1:
        print("only one CUDA device is visible: running one worker", flush=True)
    bases = [trainer.load_base(model_path, device=device) for device in devices]
    for base in bases:
        if base.device.type != "cuda":
            continue
        free, total = torch.cuda.mem_get_info(base.device)
        print(f"{base.device} after base load: "
              f"{torch.cuda.memory_allocated(base.device) / 2**20:.0f} MiB in tensors, "
              f"{(total - free) / 2**20:.0f} of {total / 2**20:.0f} MiB used on the device",
              flush=True)
    return bases


if __name__ == "__main__":
    import trainer

    # The base models are loaded before the port opens, so "ready" means ready to train.
    batched = os.environ.get("SOUP_BATCHED") == "1"
    if batched:
        print(f"batched training is ON: up to {MAX_GROUP_SIZE} jobs per worker", flush=True)
    jobtrace.enable_from_env()
    if jobtrace.enabled():  # the sampler runs nvidia-smi every second: only for a traced run
        jobtrace.start_gpu_sampler()
    jobtrace.event("server_start", batched=batched)
    make_server(load_bases(os.environ.get("SOUP_MODEL", trainer.MODEL_ID)),
                batched=batched).serve_forever()
