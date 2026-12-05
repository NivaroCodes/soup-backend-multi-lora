"""Two-GPU smoke run against a server that is already running on 127.0.0.1:8000.

    python scripts/smoke_2gpu.py --server-log server.log

Submits two fast jobs and one worst-case batch job (the largest LoRA the API allows) at the
same time and then one more batch job, follows them until they end, samples nvidia-smi
meanwhile and downloads the adapters. Standard library only.
It does not start the server. Exit code 0: every job is done and its adapter was downloaded.

    python scripts/smoke_2gpu.py --group-worst --server-log server.log

--group-worst tests a group of four worst-case batch jobs (r=64, all seven targets,
batch_size 2, max_len 1024, 320 examples) and prints the peak GPU memory. It needs a server
with exactly two workers (two GPUs), started with SOUP_BATCHED=1 and with no other jobs. An
idle worker takes the first job that arrives, so two long "keeper" batch jobs first occupy
both workers: the second is sent once the first runs, so that they cannot be grouped. Then
the four are sent and must all be seen queued while both keepers still run; otherwise the
script stops with exit code 1. The second keeper is longer, so one worker becomes free
alone and finds all four in the queue. Exit code 0: all six jobs are done and their adapters
downloaded, the four were seen running together while a keeper still ran (so on one worker),
and no sign of a failed group was seen. The API does not report groups.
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
N_EXAMPLES = 320
LARGE = {"batch_size": 2, "max_len": 1024}
SHORT = {"batch_size": 16, "max_len": 128}
SHORT_REPEAT = 3  # at most this many filler sentences, so that the answers fit in 128 tokens
WORST_SEED, WORST_R = 404, 64  # r = 64 is the largest the API accepts
GROUP_SEEDS = (601, 602, 603, 604)
# --group-worst: with the default --repeat, instruction plus answer should be longer than 1024
# tokens, so that every row is cut to exactly max_len, with part of the answer still inside.
GROUP_ANSWER_REPEAT = 40
RELOAD_LINE = "reloading the base model"  # the server prints it after a failed job or group
# (seed, number of examples) of the two jobs that keep both workers busy. With batch_size 1 and
# 2 epochs they take 512 and 640 steps. How long that is on a T4 has not been measured.
KEEPERS = ((701, 256), (702, 320))
KEEPER_SIZE = {"batch_size": 1, "max_len": 1024}
KEEPER_START_S = 60  # an idle worker takes a job at once; the margin covers a busy machine
START_TOGETHER_S = 1.0  # first seen running at most this far apart: "started together"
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


def largest_targets():
    """The longest set in server.ALLOWED_TARGETS, in the order the server expects."""
    with open(os.path.join(REPO, "server.py"), encoding="utf-8") as f:
        tree = ast.parse(f.read(), "server.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                getattr(target, "id", None) == "ALLOWED_TARGETS" for target in node.targets):
            return list(max(ast.literal_eval(node.value), key=len))
    raise RuntimeError("server.py: ALLOWED_TARGETS not found")


def make_worst(body):
    """The largest LoRA the API accepts."""
    body["lora"] = dict(body["lora"], r=WORST_R, alpha=2 * WORST_R, targets=largest_targets())


def full_length_examples(seed, count, repeat):
    return [{"instruction": f"Item {seed}-{i}. " + FILLER * repeat + "What is next?",
             "output": f"The answer is {2 * i}. " + FILLER * GROUP_ANSWER_REPEAT}
            for i in range(count)]


def build_group_jobs(repeat):
    job_body = payload_builder()
    jobs = []
    for seed in GROUP_SEEDS:
        body = job_body(full_length_examples(seed, N_EXAMPLES, repeat), seed=seed, **LARGE)
        make_worst(body)
        jobs.append(dict(body, tier="batch"))
    return jobs


def build_keeper_jobs(repeat):
    """Long jobs with the builder's small LoRA: they only keep the workers busy."""
    job_body = payload_builder()
    return [dict(job_body(full_length_examples(seed, count, repeat), seed=seed, **KEEPER_SIZE),
                 tier="batch")
            for seed, count in KEEPERS]


def build_jobs(repeat):
    """The builder sets the format. Its record fields are kept; only the texts are longer."""
    job_body = payload_builder()
    jobs = []
    for tier, seed, size in (("fast", 101, LARGE), ("fast", 202, LARGE),
                             ("batch", WORST_SEED, LARGE), ("batch", 505, SHORT)):
        n = min(repeat, SHORT_REPEAT) if size is SHORT else repeat
        examples = [{"instruction": f"Item {seed}-{i}. " + FILLER * n + "What is next?",
                     "output": f"The answer is {2 * i}. " + FILLER * min(n, 5)}
                    for i in range(N_EXAMPLES)]
        body = job_body(examples, seed=seed, **size)
        if seed == WORST_SEED:
            make_worst(body)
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


def submit_all(url, bodies, records, t0, waves):
    """The jobs of one wave are sent at the same time, the next wave once all of them have had
    their reply."""
    for group in waves:
        start = threading.Barrier(len(group))
        threads = [threading.Thread(target=submit, args=(url, records[i], bodies[i], start, t0),
                                    daemon=True) for i in group]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()


def refresh(url, record, t0):
    """Read one job's status into its record. False if it could not be read."""
    code, data = request(f"{url}/v1/jobs/{record['job_id']}", token=record["token"],
                         timeout=30)
    if code != 200:
        return False
    state = json.loads(data)
    now = time.monotonic() - t0
    if state["status"] == "queued" and record["status"] == "running":
        record["requeued"] = True
    if state["status"] != record["status"]:
        print(f"{now:8.2f}s  {record['job_id']}  {state['status']}", flush=True)
    record.update(status=state["status"], done_steps=state["done_steps"],
                  total_steps=state["total_steps"], loss=state["loss"])
    if state.get("device"):
        record["device"] = state["device"]
    if state["status"] == "running":
        record.setdefault("running_s", now)
    if state["status"] in ("done", "failed"):
        record.setdefault("done_s", now)
    return True


def poll(url, records, submitter, t0, timeout_s, after_sweep=None):
    """Poll while the jobs are being submitted, so that no first "running" is missed."""
    while time.monotonic() - t0 < timeout_s:
        tick = time.monotonic()
        submitting = submitter.is_alive()  # read first: then no late job can be overlooked
        open_jobs = [r for r in records if "token" in r and "done_s" not in r]
        for record in open_jobs:
            refresh(url, record, t0)
        if after_sweep:
            after_sweep()
        if not submitting and all("done_s" in r for r in records if "token" in r):
            return True
        time.sleep(max(0.0, POLL_S - (time.monotonic() - tick)))
    return False


def is_now(url, record, status, t0):
    """A fresh read says that the job has this status."""
    return refresh(url, record, t0) and record["status"] == status


def force_group(url, bodies, records, t0):
    """Occupy both workers with the keepers, then queue the four worst-case jobs behind them.

    records holds the four first and then the two keepers. Returns None if the four were all
    seen queued while both keepers were running, else what went wrong.
    """
    four, keepers = records[:len(GROUP_SEEDS)], records[len(GROUP_SEEDS):]
    for position, keeper in enumerate(keepers):
        # One keeper at a time: sent together, one worker could take both as a group.
        submit_all(url, bodies, records, t0, ((len(four) + position,),))
        if "token" not in keeper:
            return f"keeper seed {keeper['seed']} was not accepted ({keeper['status']})"
        deadline = time.monotonic() + KEEPER_START_S
        while True:
            sent = keepers[:position + 1]
            if all([is_now(url, k, "running", t0) for k in sent]):
                break
            seen = ", ".join(f"seed {k['seed']} {k['status']}" for k in sent)
            if any(k["status"] in ("done", "failed") for k in sent):
                return f"a keeper ended before both were running ({seen})"
            if time.monotonic() > deadline:
                return (f"the keepers were not all running within {KEEPER_START_S} s ({seen}); "
                        "the server needs two free workers")
            time.sleep(POLL_S)
    submit_all(url, bodies, records, t0, (tuple(range(len(four))),))
    if not all("token" in r for r in four):
        return "not all four worst-case jobs were accepted"
    # The four are read first and the keepers after them. A keeper that is still running then
    # has kept its worker busy all the time in which the four arrived.
    queued = [is_now(url, r, "queued", t0) for r in four]
    busy = [is_now(url, k, "running", t0) for k in keepers]
    if not all(queued) or not all(busy):
        return ("the four jobs were not all seen queued while both keepers were running: "
                + ", ".join(f"seed {r['seed']} {r['status']}" for r in records))
    print("confirmed: all four worst-case jobs queued while both keepers were running",
          flush=True)
    return None


def seen_as_one_group(url, records, t0):
    """True if the four run at the same time while a keeper still runs. With two workers the
    four are then all on the other one, and a worker runs only one group at a time."""
    four, keepers = records[:len(GROUP_SEEDS)], records[len(GROUP_SEEDS):]
    if not all(r["status"] == "running" for r in four):
        return False
    if not all([is_now(url, r, "running", t0) for r in four]):
        return False
    return any([is_now(url, k, "running", t0) for k in keepers])  # read after the four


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


def sample_rows():
    """Data rows that are in the file so far (they start with the GPU index)."""
    return sum(line[:1].isdigit() for line in read_log(NVIDIA_CSV))


def wait_for_sample(process, timeout_s=15):
    """Wait for a new row in the file. Called before the first job and after the last one, so
    that the samples enclose every job's whole run."""
    if process is None:
        return False
    before, deadline = sample_rows(), time.monotonic() + timeout_s
    while time.monotonic() < deadline and process.poll() is None:
        if sample_rows() > before:
            return True
        time.sleep(POLL_S)
    return False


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


def report_worst_case(records):
    """Peak memory and the overlap that really happened: the server decides which of the
    jobs sent together start first, so an overlap with a fast job is not guaranteed."""
    worst = next(r for r in records if r["seed"] == WORST_SEED)
    print(f"\nworst-case job (seed {WORST_SEED}, r={WORST_R}): {worst.get('job_id', '-')}")
    # The server logs memory only after the base load, never the peak of a job.
    print("peak memory: see nvidia.csv")
    overlaps, with_fast = [], False
    for other in records:
        if other is worst or not all(k in r for r in (worst, other)
                                     for k in ("running_s", "done_s")):
            continue
        shared = (min(worst["done_s"], other["done_s"])
                  - max(worst["running_s"], other["running_s"]))
        if shared > 0:
            overlaps.append(f"{other['job_id']} ({other['tier']}) {shared:.2f} s")
            with_fast = with_fast or other["tier"] == "fast"
    print("ran at the same time as (seen by polling): " + (", ".join(overlaps) or "no job"))
    if not with_fast:
        print("WARNING: no overlap with a fast job was seen in this run")


def report_starts(four):
    """Start times of the worst-case jobs, and which of them started together."""
    print("\nworst-case jobs, first seen running (seconds from the start):")
    for r in four:
        print(f"    seed {r['seed']}  {r.get('job_id', '-')}  {seconds(r.get('running_s'))}")
    batches = []
    for r in sorted((r for r in four if "running_s" in r), key=lambda r: r["running_s"]):
        if batches and r["running_s"] - batches[-1][-1]["running_s"] <= START_TOGETHER_S:
            batches[-1].append(r)
        else:
            batches.append([r])
    for batch in batches:
        names = ", ".join(str(r["seed"]) for r in sorted(batch, key=lambda r: r["seed"]))
        print(f"    started {'together' if len(batch) > 1 else 'alone'}: {names}")
    print(f"    (together: first seen running at most {START_TOGETHER_S} s apart)")


def group_failure_signs(records, new_log_lines):
    """A job of a failed group is trained again alone and can still end as done."""
    signs = []
    requeued = [r["job_id"] for r in records if r.get("requeued")]
    if requeued:
        signs.append("went from running back to queued: " + ", ".join(requeued))
    signs += ["server log: " + line for line in new_log_lines if RELOAD_LINE in line]
    return signs


def report_group(records):
    """Which jobs ran at the same time and for how long."""
    print("\nran at the same time (seen by polling; this is not proof of a shared pass):")
    timed = [r for r in records if "running_s" in r and "done_s" in r]
    shared_any = False
    for i, first in enumerate(timed):
        for second in timed[i + 1:]:
            shared = (min(first["done_s"], second["done_s"])
                      - max(first["running_s"], second["running_s"]))
            if shared > 0:
                shared_any = True
                print(f"    {first['job_id']} (seed {first['seed']}) + {second['job_id']} "
                      f"(seed {second['seed']}): {shared:.2f} s, first seen running "
                      f"{abs(first['running_s'] - second['running_s']):.2f} s apart")
    if not shared_any:
        print("    no two jobs")
    for r in timed:
        print(f"    {r['job_id']} (seed {r['seed']}): {r['done_s'] - r['running_s']:.2f} s "
              "from first seen running to the end")


def peak_memory(lines):
    """{GPU index: (peak memory.used in MiB, number of samples)} from the nvidia-smi CSV."""
    peaks = {}
    for line in lines:
        found = re.match(r"(\d+),\s*(\d+)\s*MiB", line)
        if found:
            gpu, used = int(found.group(1)), int(found.group(2))
            peak, samples = peaks.get(gpu, (0, 0))
            peaks[gpu] = (max(peak, used), samples + 1)
    return peaks


def report_peak_memory():
    peaks = peak_memory(read_log(NVIDIA_CSV))
    if not peaks:
        print("peak GPU memory: no samples in nvidia.csv")
        return
    print(f"peak GPU memory over the whole run, keepers included (memory.used of the whole "
          f"device, sampled every {NVIDIA_CMD[-1]} s, so a shorter spike can be missed):")
    for gpu, (peak, samples) in sorted(peaks.items()):
        print(f"    GPU {gpu}: {peak} MiB ({samples} samples)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--server-log", default=os.environ.get("SERVER_LOG", "server.log"),
                        help="file with the server's output (default: $SERVER_LOG or server.log)")
    parser.add_argument("--repeat", type=int, default=80,
                        help="filler sentences per instruction in the max_len 1024 jobs")
    parser.add_argument("--timeout", type=float,
                        help="seconds for all jobs (default: 1800; 3600 with --group-worst)")
    parser.add_argument("--group-worst", action="store_true",
                        help="train four worst-case batch jobs as one group (needs two workers "
                             "and SOUP_BATCHED=1) and print the peak GPU memory")
    args = parser.parse_args()
    if args.timeout is None:
        args.timeout = 3600 if args.group_worst else 1800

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
    if args.group_worst:  # the four, then the keepers; force_group sends them in its own order
        bodies, waves = build_group_jobs(args.repeat) + build_keeper_jobs(args.repeat), ()
    else:
        bodies, waves = build_jobs(args.repeat), ((0, 1, 2), (3,))
    log_start = len(read_log(args.server_log))  # later lines belong to this run
    records = [{"tier": body["tier"], "seed": body["train"]["seed"], "status": "not sent"}
               for body in bodies]

    nvidia, nvidia_out = start_nvidia_smi()
    try:
        if not wait_for_sample(nvidia):
            print("WARNING: no nvidia-smi sample before the first job", flush=True)
        t0 = time.monotonic()
        together, watch = [], None
        if args.group_worst:
            problem = force_group(args.url, bodies, records, t0)
            if problem:
                print(f"WARNING: {problem}.\nGROUP TEST FAILED: this run is not a group test. "
                      "Jobs already sent stay on the server: restart it before the next run.",
                      flush=True)
                return 1

            def watch():
                if not together and seen_as_one_group(args.url, records, t0):
                    together.append(True)
                    print("confirmed: the four run together while a keeper still runs",
                          flush=True)

            submitter = threading.Thread()  # never started: everything has been sent
        else:
            submitter = threading.Thread(target=submit_all,
                                         args=(args.url, bodies, records, t0, waves),
                                         daemon=True)
            submitter.start()
        if not poll(args.url, records, submitter, t0, args.timeout, after_sweep=watch):
            print(f"ERROR: not all jobs ended within {args.timeout:.0f} s", flush=True)
        if not wait_for_sample(nvidia):
            print("WARNING: no nvidia-smi sample after the last poll; nvidia.csv may not "
                  "cover the end of the run", flush=True)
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
    if args.group_worst:
        report_group(records)
        report_starts(records[:len(GROUP_SEEDS)])
        report_peak_memory()
    else:
        report_worst_case(records)

    summary = os.path.join(out_dir, "summary.json")
    with open(summary, "w", encoding="utf-8") as f:
        json.dump([{k: v for k, v in r.items() if k != "token"} for r in records], f, indent=1)
    print(f"summary: {summary}")
    all_delivered = all("adapter_files" in r for r in records)
    if not args.group_worst:
        return 0 if all_delivered else 1
    failures = group_failure_signs(records, log_lines[log_start:])
    if not together:
        failures.append("the four were never seen running together while a keeper still ran")
    if not all_delivered:
        failures.append("not every job is done with a downloaded adapter")
    for failure in failures:
        print(f"WARNING: {failure}")
    print("GROUP TEST " + ("FAILED" if failures else "PASSED"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
