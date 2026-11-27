#!/usr/bin/env bash
# Shared environment for this experiment. Source from Bash.
SPECDECODE_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ $(findmnt -n -o SOURCE -T "$SPECDECODE_ROOT") != 'E:\' ]]; then
  printf 'Expected a Windows E: mount for %s\n' "$SPECDECODE_ROOT" >&2
  return 1
fi

export SPECDECODE_ROOT
export SPECDECODE_VENV="$HOME/.venvs/inferlab-specdecode"
export SPECDECODE_PYTHON="$SPECDECODE_VENV/bin/python"
export SPECDECODE_LEGACY_PYTHON="/home/aiinfra/AIInfra/.venv/bin/python"
export SPECDECODE_DRAFT="/home/aiinfra/AIInfra/models/Qwen3-0.6B"
export SPECDECODE_TARGET="$SPECDECODE_ROOT/models/Qwen3-8B-AWQ"

export XDG_CACHE_HOME="$SPECDECODE_ROOT/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HUGGINGFACE_HUB_CACHE="$HF_HUB_CACHE"
export HF_XET_CACHE="$HF_HOME/xet"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HF_ASSETS_CACHE="$HF_HOME/assets"
export PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
export TMPDIR="$SPECDECODE_ROOT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch-extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"

export PIP_CONFIG_FILE=/dev/null PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30
unset PYTHONPATH PYTHONHOME

specdecode_cache_vars=(
  HF_HOME HF_HUB_CACHE HF_XET_CACHE HF_DATASETS_CACHE HF_ASSETS_CACHE
  XDG_CACHE_HOME PIP_CACHE_DIR UV_CACHE_DIR TMPDIR TMP TEMP TORCH_HOME
  TORCH_EXTENSIONS_DIR TORCHINDUCTOR_CACHE_DIR TRITON_CACHE_DIR CUDA_CACHE_PATH
)
for name in "${specdecode_cache_vars[@]}"; do
  mkdir -p -- "${!name}"
done
unset name
