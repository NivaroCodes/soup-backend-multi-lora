"""Job API of the Soup backend (brief section 1.2). Training is NOT implemented yet.

Milestone 1: request validation, job lifecycle, token isolation, adapter tar format.
The worker below fakes training (sleep + placeholder files) so the API contract can be checked.
It is replaced by the real shared trainer in the next milestone.
"""
import io
import json
import re
import secrets
import tarfile
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ALLOWED_TARGETS = {
    ("q_proj", "v_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj"),
    ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")

LOCK = threading.Lock()
JOBS = {}  # job_id -> dict(token, status, done_steps, total_steps, loss, done_at, adapter, tier)
STATS = {"accepted": 0, "rejected": 0, "done": 0, "failed": 0}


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
    if not isinstance(targets, list) or tuple(targets) not in ALLOWED_TARGETS:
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


def _placeholder_adapter():
    """Two files in a tar. Not a real PEFT adapter: only the layout is right."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name in ADAPTER_FILES:
            data = json.dumps({"stub": name}).encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _worker(job_id, job):
    with LOCK:
        JOBS[job_id]["status"] = "running"
    for step in range(job["total_steps"]):
        time.sleep(0.01)  # stands in for one optimizer step
        with LOCK:
            JOBS[job_id]["done_steps"] = step + 1
    adapter = _placeholder_adapter()
    with LOCK:
        JOBS[job_id].update(status="done", loss=None, done_at=time.time(), adapter=adapter)
        STATS["done"] += 1


def create_job(body):
    job = validate(body)
    job_id = uuid.uuid4().hex[:12]  # server-assigned, may differ from the sent job_id
    token = secrets.token_hex(16)
    with LOCK:
        JOBS[job_id] = {"token": token, "status": "queued", "done_steps": 0,
                        "total_steps": job["total_steps"], "loss": None, "done_at": None,
                        "adapter": None, "tier": job["tier"]}
        STATS["accepted"] += 1
    threading.Thread(target=_worker, args=(job_id, job), daemon=True).start()
    return {"job_id": job_id, "token": token, "tier": job["tier"], "deadline": int(time.time()) + 60}


def _lookup(job_id, auth):
    """Same 404 for a missing job, a wrong token and no token (brief 1.2)."""
    with LOCK:
        j = JOBS.get(job_id)
        if j is None or not auth or not secrets.compare_digest(auth, j["token"]):
            return None
        return dict(j)


class Handler(BaseHTTPRequestHandler):
    server_version = "soup-backend/0.1"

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

    def do_POST(self):
        if self.path != "/v1/jobs":
            return self._send(404, {"error": "not found"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
            resp = create_job(body)
        except (BadJob, ValueError) as e:
            with LOCK:
                STATS["rejected"] += 1
            return self._send(400, {"error": str(e)})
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
        return self._send(200, j["adapter"], ctype="application/x-tar")

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    srv = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    srv.serve_forever()
