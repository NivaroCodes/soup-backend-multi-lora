# Soup Backend: multi-LoRA

Service that trains LoRA adapters for many users on one frozen Qwen/Qwen3-0.6B, sharing the base model on 2×T4 (Kaggle).

Competition: https://www.kaggle.com/competitions/soup-backend-multi-lora

## Status

Milestone 2a: the job API works and trains real LoRA adapters. One worker per visible GPU, each with its own copy of the frozen base, trains one job at a time. Queued fast-tier jobs are taken before batch jobs, each tier in arrival order; a running job is never interrupted. After a failed job the worker reloads its base; if the reload fails, the worker stops taking jobs, and once no worker is left, jobs are marked failed. The two-GPU path is not yet confirmed by a run on Kaggle. Sharing the base model between jobs on one GPU is not implemented yet.

## Batched training (milestone 2b, off by default)

With `SOUP_BATCHED=1` a worker takes up to 4 queued jobs of the same tier and trains their adapters in shared forward passes: each row of a batch uses its own job's LoRA matrices. Each job keeps its own loss normalisation, loss scale, AdamW, clipping, fp32 LoRA weights and seed. It never waits for more jobs, and a job that arrives while a group is running does not join it. If the group as a whole fails, its unfinished jobs go back to the queue (status `queued`, `done_steps` 0 again) and each is trained alone.

Results equal the single-adapter path only within rounding, not bit for bit. Tested on the CPU only: GPU memory use, speed and fp16 differences on a GPU are not measured.

## Layout

- `run.sh`: entry point. Installs pinned dependencies, records the environment to `logs/env.txt`, downloads the base model, starts the server on `127.0.0.1:8000`.
- `requirements.txt`: pinned libraries (reference versions from soup-cli 0.78.0). torch comes from the Kaggle image.
- `server.py`: job API, the job queue and the worker threads.
- `trainer.py`: trains one LoRA adapter; labels come from soup-cli.
- `batched_lora.py`: LoRA layers that hold several adapters, for batched training.
- `check_single.py`: trains one job and prints the mean answer-token loss.
- `tests/`: CPU tests with a tiny random model (standard library `unittest`).

## Run

    bash run.sh

Smoke test on CPU with a tiny random model (needs torch and `requirements.txt`; nothing is downloaded):

    python check_single.py --tiny

Without `--tiny` it uses Qwen3-0.6B if the model is in the local Hugging Face cache.

Tests (CPU, offline):

    python -m unittest discover -s tests -t . -v

To start the server without installing or downloading, set `SOUP_MODEL` to a local model directory if Qwen3-0.6B is not cached:

    SKIP_INSTALL=1 SKIP_MODEL=1 LOG_DIR=/tmp/logs SOUP_MODEL=<model dir> bash run.sh

Scoring harness: `bash run_stand.sh <solution dir> <results dir>` from the harness kit (not included here).

## Training data

A job is rejected with 400 when it is submitted if a record is malformed, or if truncation to `max_len` leaves any record without an answer token (soup-cli's SFT data path refuses such a dataset too).

## Limits

A request body larger than 16 MB may get a dropped connection instead of 413: the server does not read the body.

## Licence

Apache-2.0 (see LICENSE). Third-party code: to be listed in the writeup.
