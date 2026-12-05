"""Trace log for diagnosing a run: one JSON object per line.

Logging only. Nothing here changes what the service computes. Writing is off until enable() is
called (server.py does that at start-up, from SOUP_TRACE_LOG or soup_trace.jsonl). A write that
fails is ignored, so the trace can never stop a job.
"""
import json
import os
import subprocess
import threading
import time

_LOCK = threading.Lock()
_PATH = None
_FILE = None
_BROKEN = False


def enable(path):
    """Write events to path (appended). enable(None) turns the trace off."""
    global _PATH, _FILE, _BROKEN
    with _LOCK:
        if _FILE is not None:
            _FILE.close()
        _PATH, _FILE, _BROKEN = path, None, False


def enable_from_env():
    """Trace only when SOUP_TRACE_LOG names the file; without it nothing is traced."""
    enable(os.environ.get("SOUP_TRACE_LOG") or None)


def enabled():
    """True while events are written. Timers test this first, so they cost nothing when it is off."""
    return _PATH is not None and not _BROKEN


def event(name, **fields):
    """Append {"t": unix time, "event": name, ...fields} as one line."""
    global _FILE, _BROKEN
    if _PATH is None or _BROKEN:
        return
    try:
        line = json.dumps({"t": round(time.time(), 3), "event": name, **fields}, default=str)
        with _LOCK:
            if _FILE is None:
                folder = os.path.dirname(os.path.abspath(_PATH))
                os.makedirs(folder, exist_ok=True)  # the first event creates the folder
                _FILE = open(_PATH, "a", encoding="utf-8", buffering=1)
            _FILE.write(line + "\n")
    except Exception as e:  # the trace must never stop training or the API
        _BROKEN = True
        print(f"trace log disabled: {e}", flush=True)


def pass_stats(lengths):
    """Shape of one forward pass: rows, the longest row, padded and real tokens, padding share."""
    rows = len(lengths)
    longest = max(lengths)
    padded = rows * longest
    real = sum(lengths)
    return {"rows": rows, "longest": longest, "padded_tokens": padded, "real_tokens": real,
            "padding_share": round(1 - real / padded, 4)}


def device_memory(device):
    """Allocated, reserved and peak memory of a CUDA device, in MiB. None on other devices."""
    try:
        import torch

        if device.type != "cuda":
            return None
        mib = 2 ** 20
        return {"device": str(device),
                "allocated_mib": round(torch.cuda.memory_allocated(device) / mib, 1),
                "reserved_mib": round(torch.cuda.memory_reserved(device) / mib, 1),
                "peak_mib": round(torch.cuda.max_memory_allocated(device) / mib, 1)}
    except Exception:
        return None


def start_gpu_sampler(interval=1.0):
    """One 'gpu' event per interval with utilisation and memory of every GPU (nvidia-smi).
    Stops, with one event, if nvidia-smi is missing or fails."""
    query = ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"]

    def run():
        while True:
            try:
                out = subprocess.run(query, capture_output=True, text=True, timeout=10,
                                     check=True).stdout
                gpus = []
                for line in out.strip().splitlines():
                    index, util, used, total = (x.strip() for x in line.split(","))
                    gpus.append({"index": int(index), "util_pct": int(util),
                                 "mem_used_mib": int(used), "mem_total_mib": int(total)})
                event("gpu", gpus=gpus)
            except Exception as e:
                event("gpu_sampler_stopped", error=str(e)[:300])
                return
            time.sleep(interval)

    threading.Thread(target=run, daemon=True, name="gpu-sampler").start()
