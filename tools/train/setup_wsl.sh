#!/bin/bash
# One-time setup of a training machine: Ubuntu (native or WSL2) with an NVIDIA GPU.
#   bash tools/train/setup_wsl.sh
# Installs build tools, builds the C++ core, creates .venv with PyTorch (CUDA 12.8) and runs the tests.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

echo "== 1/5 GPU visible?"
if ! nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; then
  echo "nvidia-smi failed: update the NVIDIA driver on Windows (WSL gets CUDA from it), then 'wsl --shutdown'." >&2
  exit 1
fi

echo "== 2/5 system packages (sudo password may be asked)"
sudo apt-get update -qq
sudo apt-get install -y -qq build-essential cmake ninja-build git python3 python3-venv python3-dev libgtest-dev > /dev/null

echo "== 3/5 C++ build + tests"
cmake -S . -B build -G Ninja > /dev/null
cmake --build build
ctest --test-dir build --output-on-failure -j"$(nproc)" | tail -3

echo "== 4/5 Python environment"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q numpy gymnasium pettingzoo pytest jsonschema xxhash
.venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cu128
.venv/bin/python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

echo "== 5/5 Python tests"
(cd train && ../.venv/bin/python -m pytest -q tests | tail -1)
echo "Setup finished."
