#!/usr/bin/env bash
# Backend solution entry point. Starts the service on 127.0.0.1:8000.
# Everything that needs the network happens here, before the service answers /v1/stats.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
LOG_DIR="${LOG_DIR:-$HERE/logs}"
mkdir -p "$LOG_DIR"

if [ "${SKIP_INSTALL:-0}" != "1" ]; then
  # 1. torchao 0.10 in the Kaggle image makes PEFT fail to build LoRA; remove it.
  $PY -m pip uninstall -y torchao >/dev/null 2>&1 || true
  # 2. Pinned libraries. --upgrade-strategy only-if-needed keeps the image's torch.
  $PY -m pip install -q --no-cache-dir --upgrade-strategy only-if-needed -r "$HERE/requirements.txt"
fi

# 3. Record the environment for the writeup.
{
  echo "date: $(date -u +%FT%TZ)"
  $PY -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpus', torch.cuda.device_count())" || echo "torch check failed"
  $PY -m pip freeze || true
} > "$LOG_DIR/env.txt" 2>&1 || true

# 4. Base model (weights are not quantised; fp16 is used at load time).
if [ "${SKIP_MODEL:-0}" != "1" ]; then
  $PY -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-0.6B')"
fi

# 5. No network from here on: the libraries may only read the local cache.
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# 6. Start the service. exec keeps this PID so the harness can stop the whole process group.
exec $PY -u "$HERE/server.py"
