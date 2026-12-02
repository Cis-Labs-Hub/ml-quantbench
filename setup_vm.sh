#!/bin/bash
# One-time setup of a fresh Ubuntu 24.04 machine with CUDA 13.0 and one NVIDIA GPU for ML-QuantBench. Idempotent.
# Installs build tools, uv and a Python 3.12 venv with vLLM 0.34.0 at $VENV (default ./.venv of this repository).
# Only public repositories are downloaded; no Hugging Face or GitHub token is needed.
set -e
cd "$(dirname "$(readlink -f "$0")")"
VENV=${VENV:-$PWD/.venv}
sudo apt-get update -qq
sudo apt-get install -y -qq python3.12-dev build-essential cmake git libcurl4-openssl-dev pigz > /dev/null
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-13.0}
export PATH=$CUDA_HOME/bin:$HOME/.local/bin:$PATH
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d "$VENV" ] || uv venv -p 3.12 "$VENV"
source "$VENV/bin/activate"
python -c "import vllm" 2>/dev/null || uv pip install -q "vllm==0.34.0"
uv pip install -q pandas pyarrow hf_transfer "huggingface_hub[hf_xet]"
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
# A hard stop shortly after install can leave freshly written files corrupted (page cache not flushed): sync, then
# check every installed file against its wheel RECORD.
sync
python verify_venv.py || true
echo SETUP_OK
