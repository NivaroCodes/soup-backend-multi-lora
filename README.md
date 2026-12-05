# Soup Backend: multi-LoRA

A service that trains LoRA adapters for many users on one frozen Qwen/Qwen3-0.6B, sharing the base model on 2×T4 (Kaggle). Competition: https://www.kaggle.com/competitions/soup-backend-multi-lora

## Status

Last full run of the harness on the open seed (commit `3e03adb3809948b6ab906249c1053f79e1ef81de`, `SOUP_BATCHED=1`, `SOUP_SORT_ROWS=1`): **score 0.773**, threshold 1.2 not reached. All gates passed (api, quality, isolation, all four scenarios), 186/186 adapters delivered, no CUDA out-of-memory. Details and the hypothesis table are in [writeup.md](writeup.md).

Batched training is **off by default in the code**. The scored run enabled it with environment variables. `run.sh` does not set them, so a plain `bash run.sh` uses the one-job-per-worker path, which was not measured on the final commit.

## How it works

- One worker per visible GPU, each with its own frozen fp16 copy of the base model. Queued fast-tier jobs are taken before batch jobs; a running job is never interrupted. A failed job makes the worker reload its base.
- With `SOUP_BATCHED=1` a worker takes several queued jobs of the same tier and trains their adapters in shared forward passes: each row of a batch uses the LoRA matrices of its own job (`batched_lora.py`). Each job keeps its own seed, fp32 LoRA weights, AdamW state, gradient clipping and loss normalisation over all its answer tokens.
- Forward passes are capped by tokens (`SOUP_MAX_GROUP_TOKENS`, default 8192) with gradient checkpointing. `SOUP_SORT_ROWS=1` sorts the rows of a group by length to reduce padding.
- A job that arrives while a group of its tier is running can join it between steps. If joining fails, the job is requeued and trained alone. If a whole group fails, its unfinished jobs are requeued and trained alone.
- LoRA initialisation and adapter files are written without PEFT. CPU tests show they match PEFT's output.
- Tracing (`jobtrace.py`) is opt-in through `SOUP_TRACE_LOG`.

## Layout

- `run.sh`: entry point. Installs pinned dependencies, records the environment to `logs/env.txt`, downloads the base model, starts the server on `127.0.0.1:8000`.
- `requirements.txt`: pinned libraries (reference versions from soup-cli 0.78.0). torch comes from the Kaggle image.
- `server.py`: job API, job queue, worker threads, joining of running groups.
- `trainer.py`: training of one group of jobs; LoRA init and adapter saving.
- `batched_lora.py`: LoRA layers that hold several adapters, routed per row.
- `jobtrace.py`: opt-in JSON-lines trace of jobs and passes.
- `check_single.py`: trains one job and prints the mean answer-token loss.
- `tests/`: CPU tests with a tiny random model (standard library `unittest`).

## Run

    bash run.sh

Batched mode (as in the scored run):

    SOUP_BATCHED=1 SOUP_SORT_ROWS=1 bash run.sh

Smoke test on CPU with a tiny random model (needs torch and `requirements.txt`; nothing is downloaded):

    python check_single.py --tiny

Without `--tiny` it uses Qwen3-0.6B if the model is in the local Hugging Face cache.

Tests (CPU, offline):

    python -m unittest discover -s tests -t . -v

To start the server without installing or downloading, set `SOUP_MODEL` to a local model directory if Qwen3-0.6B is not cached:

    SKIP_INSTALL=1 SKIP_MODEL=1 LOG_DIR=/tmp/logs SOUP_MODEL=<model dir> bash run.sh

Scoring harness: `bash run_stand.sh <solution dir> <results dir>` from the harness kit (not included here).

## Not measured yet

- The unbatched default path on the final commit.
- GPU memory use, speed and fp16 numerical differences of each change on their own. The CPU tests check correctness only.
- Any seed other than the open seed.

## Training data

A job is rejected with 400 when it is submitted if a record is malformed, or if truncation to `max_len` leaves any record without an answer token (soup-cli's SFT data path refuses such a dataset too).

## Limits

A request body larger than 16 MB may get a dropped connection instead of 413: the server does not read the body.

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). Third-party code and its licences are listed in [writeup.md](writeup.md).
