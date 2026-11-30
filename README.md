# Soup Backend: multi-LoRA

Service that trains LoRA adapters for many users on one frozen Qwen/Qwen3-0.6B, sharing the base model on 2×T4 (Kaggle).

Competition: https://www.kaggle.com/competitions/soup-backend-multi-lora

## Status

Foundation only. `server.py` is a stub that answers `GET /v1/stats`. The job API and training are not implemented yet.

## Layout

- `run.sh`: entry point. Installs pinned dependencies, records the environment to `logs/env.txt`, downloads the base model, starts the server on `127.0.0.1:8000`.
- `requirements.txt`: pinned libraries (reference versions from soup-cli 0.78.0). torch comes from the Kaggle image.
- `server.py`: service (stub for now).

## Run

    bash run.sh

Local smoke test without installing or downloading (no GPU needed):

    SKIP_INSTALL=1 SKIP_MODEL=1 LOG_DIR=/tmp/logs bash run.sh

Scoring harness: `bash run_stand.sh <solution dir> <results dir>` from the harness kit (not included here).

## Licence

Apache-2.0 (see LICENSE). Third-party code: to be listed in the writeup.
