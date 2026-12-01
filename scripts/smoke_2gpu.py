"""Two-GPU smoke run against a server that is already running on 127.0.0.1:8000.

    python scripts/smoke_2gpu.py --server-log server.log

Submits two fast jobs at the same time and then one batch job, follows them until they end,
samples nvidia-smi meanwhile and downloads the adapters. Standard library only.
It does not start the server. Exit code 0: every job is done and its adapter was downloaded.
"""
import argparse
import ast
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import threading
import time
import types
import urllib.error
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLL_S = 0.25
N_EXAMPLES, BATCH_SIZE, MAX_LEN = 320, 16, 1024
NVIDIA_CSV = os.path.join("stand-out-smoke", "nvidia.csv")
NVIDIA_CMD = ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv",
              "-l", "2"]
STARTUP_LINES = ("training devices:", "CUDA device is visible", "after base load:")
FILLER = "The quick brown fox jumps over the lazy dog. "
# No proxy: the server is local, and the job tokens must not pass through anything else.
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def load_function(path, name, namespace):
    """Compile one function from a source file without importing the file: the test module
    and check_single.py import torch."""
    with open(os.path.join(REPO, path), encoding="utf-8") as f:
        tree = ast.parse(f.read(), path)
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    if len(nodes) != 1:
        raise RuntimeError(f"{path}: expected one function named {name}")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


def payload_builder():
    """job_body() of tests/test_service.py, on top of demo_job() of check_single.py."""
    demo_job = load_function("check_single.py", "demo_job", {})
    namespace = {"check_single": types.SimpleNamespace(demo_job=demo_job)}
    return load_function(os.path.join("tests", "test_service.py"), "job_body", namespace)


def build_jobs(repeat):
    """The builder sets the format. Its record fields are kept; only the texts are longer."""
    job_body = payload_builder()
    jobs = []
    for tier, seed in (("fast", 101), ("fast", 202), ("batch", 303)):
        examples = [{"instruction": f"Item {seed}-{i}. " + FILLER * repeat + "What is next?",
                     "output": f"The answer is {2 * i}. " + FILLER * min(repeat, 5)}
                    for i in range(N_EXAMPLES)]
        body = job_body(examples, batch_size=BATCH_SIZE, max_len=MAX_LEN, seed=seed)
        jobs.append(dict(body, tier=tier))  # the tests set the tier the same way
    return jobs


def request(url, body=None, token=None, timeout=300):
    """Returns (status code, bytes). Code 0: no HTTP reply."""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    data = None if body is None else json.dumps(body).encode()
    try:
        with HTTP.open(urllib.request.Request(url, data=data, headers=headers),
                       timeout=timeout) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        with error:
            return error.code, error.read()
    except OSError as error:  # URLError, timeouts and resets
        return 0, str(error).encode()


def read_log(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read().splitlines()
    except OSError:
        return []


def device_of(record, log_lines):
    """From the job status if it has a device, else from a log line that names the job."""
    if record.get("device"):
        return record["device"]
    for line in log_lines:
        if record.get("job_id") and record["job_id"] in line:
            found = re.search(r"worker-(cuda:\d+|cpu)", line)
            if found:
                return found.group(1)
    return "unknown"


def submit(url, record, body, start, t0):
    start.wait()
    record["arrival_s"] = time.monotonic() - t0  # when the request is sent
    code, data = request(url + "/v1/jobs", body)
    record["post_s"] = time.monotonic() - t0 - record["arrival_s"]
    if code == 200:
        reply = json.loads(data)
        record.update(job_id=reply["job_id"], token=reply["token"], status="queued")
    else:
        record["status"] = f"rejected {code}"
        print(f"POST failed ({code}): {data[:300].decode(errors='replace')}", flush=True)


def submit_all(url, bodies, records, t0):
    """The two fast jobs at the same time, then the batch job once both are accepted."""
    for group in ((0, 1), (2,)):
        start = threading.Barrier(len(group))
        threads = [threading.Thread(target=submit, args=(url, records[i], bodies[i], start, t0),
                                    daemon=True) for i in group]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()


def poll(url, records, submitter, t0, timeout_s):
    """Poll while the jobs are being submitted, so that no first "running" is missed."""
    while time.monotonic() - t0 < timeout_s:
        tick = time.monotonic()
        submitting = submitter.is_alive()  # read first: then no late job can be overlooked
        open_jobs = [r for r in records if "token" in r and "done_s" not in r]
        for record in open_jobs:
            code, data = request(f"{url}/v1/jobs/{record['job_id']}", token=record["token"],
                                 timeout=30)
            if code != 200:
                continue
            state = json.loads(data)
            now = time.monotonic() - t0
            if state["status"] != record["status"]:
                print(f"{now:8.2f}s  {record['job_id']}  {state['status']}", flush=True)
            record.update(status=state["status"], done_steps=state["done_steps"],
                          total_steps=state["total_steps"], loss=state["loss"])
            if state.get("device"):
                record["device"] = state["device"]
            if state["status"] == "running":
                record.setdefault("running_s", now)
            if state["status"] in ("done", "failed"):
                record["done_s"] = now
        if not submitting and all("done_s" in r for r in records if "token" in r):
            return True
        time.sleep(max(0.0, POLL_S - (time.monotonic() - tick)))
    return False


def start_nvidia_smi():
    os.makedirs(os.path.dirname(NVIDIA_CSV), exist_ok=True)
    out = open(NVIDIA_CSV, "w", encoding="utf-8")
    try:
        return subprocess.Popen(NVIDIA_CMD, stdout=out, stderr=subprocess.STDOUT), out
    except OSError as error:
        print(f"WARNING: nvidia-smi did not start ({error}); no GPU samples", flush=True)
        out.write(f"nvidia-smi did not start: {error}\n")
        out.close()
        return None, None


def stop_nvidia_smi(process, out):
    if process is None:
        return
    if process.poll() is not None:
        print(f"WARNING: nvidia-smi had already exited with code {process.returncode}")
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    out.close()
    print(f"GPU samples: {os.path.abspath(NVIDIA_CSV)}")


def download(url, record, out_dir):
    """Save the adapter tar and print the files in it."""
    code, data = request(f"{url}/v1/jobs/{record['job_id']}/adapter", token=record["token"])
    if code != 200:
        print(f"{record['job_id']}: adapter download failed ({code})")
        return
    path = os.path.join(out_dir, f"{record['job_id']}.tar")
    with open(path, "wb") as f:
        f.write(data)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        files = {member.name: member.size for member in tar.getmembers()}
    record["adapter_files"] = files
    print(f"{record['job_id']}: {path} ({len(data)} bytes)")
    for name, size in files.items():
        print(f"    {name}  {size} bytes")


def seconds(value):
    return "-" if value is None else f"{value:.2f}"


def print_summary(records):
    row = "{:<14}{:<7}{:<14}{:>9}{:>10}{:>9}{:>9}  {}"
    print("\n" + row.format("job id", "tier", "status", "arrival", "running", "done",
                            "wall s", "device"))
    for r in records:
        wall = r["done_s"] - r["arrival_s"] if "done_s" in r else None
        r["wall_s"] = wall
        print(row.format(r.get("job_id", "-"), r["tier"], r["status"], seconds(r.get("arrival_s")),
                         seconds(r.get("running_s")), seconds(r.get("done_s")), seconds(wall),
                         r["device"]))
    print("Times are seconds from the start, seen by polling; wall s = done - arrival.")
    if any(r["device"] == "unknown" for r in records):
        print("device unknown: the API has no device field, and the server logs a job id next "
              "to a worker only when that job fails.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--server-log", default=os.environ.get("SERVER_LOG", "server.log"),
                        help="file with the server's output (default: $SERVER_LOG or server.log)")
    parser.add_argument("--repeat", type=int, default=80,
                        help="filler sentences per instruction (sets the sequence length)")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds for all jobs")
    args = parser.parse_args()

    code, data = request(args.url + "/v1/stats", timeout=10)
    if code != 200:
        print(f"ERROR: {args.url}/v1/stats is not reachable (code {code}: "
              f"{data[:200].decode(errors='replace')}). Start the server first.", file=sys.stderr)
        return 2

    startup = [line for line in read_log(args.server_log)
               if any(text in line for text in STARTUP_LINES)]
    if startup:
        print(f"server log {args.server_log}:")
        print("\n".join("    " + line for line in startup))
    else:
        print(f"no device lines in {args.server_log!r}; /v1/stats (it has no device data): "
              f"{data.decode()}")

    out_dir = ("/kaggle/working/smoke-out" if os.environ.get("SMOKE_OUT")
               else os.path.abspath("smoke-out"))
    os.makedirs(out_dir, exist_ok=True)
    bodies = build_jobs(args.repeat)
    records = [{"tier": body["tier"], "seed": body["train"]["seed"], "status": "not sent"}
               for body in bodies]

    nvidia, nvidia_out = start_nvidia_smi()
    try:
        t0 = time.monotonic()
        submitter = threading.Thread(target=submit_all, args=(args.url, bodies, records, t0),
                                     daemon=True)
        submitter.start()
        if not poll(args.url, records, submitter, t0, args.timeout):
            print(f"ERROR: not all jobs ended within {args.timeout:.0f} s", flush=True)
    finally:
        stop_nvidia_smi(nvidia, nvidia_out)

    print()
    for record in records:
        if record["status"] == "done":
            download(args.url, record, out_dir)

    log_lines = read_log(args.server_log)
    for record in records:
        record["device"] = device_of(record, log_lines)
    print_summary(records)

    summary = os.path.join(out_dir, "summary.json")
    with open(summary, "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "token"} for r in records], f, indent=1)
    print(f"summary: {summary}")
    return 0 if all("adapter_files" in r for r in records) else 1


if __name__ == "__main__":
    sys.exit(main())
