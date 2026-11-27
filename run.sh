#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source scripts/env.sh

check_paths() {
  local python="$1" name actual_pip_cache
  for name in "${specdecode_cache_vars[@]}"; do
    printf '%s=%s\n' "$name" "${!name}"
  done
  "$python" - <<'PY'
import os
import tempfile
from pathlib import Path

actual = Path(tempfile.gettempdir()).resolve()
print(f"tempfile.gettempdir()={actual}", flush=True)
if actual != Path(os.environ["TMPDIR"]).resolve():
    raise SystemExit("Python temporary directory is outside the configured project path")
PY
  actual_pip_cache=$("$python" -m pip cache dir)
  printf 'pip cache dir=%s\n' "$actual_pip_cache"
  [[ "$actual_pip_cache" == "$PIP_CACHE_DIR" ]]
}

command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
  preflight)
    check_paths "${SPECDECODE_PYTHON}"
    "$SPECDECODE_PYTHON" scripts/download_model.py --check-cache
    ;;
  bootstrap)
    check_paths /usr/bin/python3
    if [[ ! -x "$SPECDECODE_PYTHON" ]]; then
      /usr/bin/python3 -m venv "$SPECDECODE_VENV"
    fi
    check_paths "$SPECDECODE_PYTHON"
    if ! "$SPECDECODE_PYTHON" -c 'import huggingface_hub, torch; print("torch=" + torch.__version__)'; then
      site=$("$SPECDECODE_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
      "$SPECDECODE_LEGACY_PYTHON" scripts/seed_runtime.py "$site"
    fi
    "$SPECDECODE_PYTHON" -m pip check
    "$SPECDECODE_PYTHON" scripts/download_model.py --check-cache
    ;;
  download)
    export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0
    exec "$SPECDECODE_PYTHON" -u scripts/download_model.py "$@"
    ;;
  install)
    "$SPECDECODE_PYTHON" -m pip install \
      --index-url "${SPECDECODE_PYPI_INDEX:-https://pypi.org/simple}" \
      --timeout 120 --no-build-isolation \
      'transformers==4.51.3' 'autoawq==0.2.9' 'accelerate==1.6.0'
    "$SPECDECODE_PYTHON" -m pip check
    "$SPECDECODE_PYTHON" -m pip freeze --all > results/python-packages.txt
    ;;
  smoke)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$SPECDECODE_PYTHON" -u scripts/smoke.py "$@"
    ;;
  spec)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$SPECDECODE_PYTHON" -u -m scripts.phase2 "$@"
    ;;
  perf)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$SPECDECODE_PYTHON" -u -m scripts.phase3 "$@"
    ;;
  opt)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$SPECDECODE_PYTHON" -u -m scripts.phase4 "$@"
    ;;
  online-serve|online-bench|online-suite|backend)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    case "$command" in
      online-serve) module=scripts.serve8 ;;
      online-bench) module=scripts.online_bench ;;
      online-suite) module=scripts.online_suite ;;
      backend) module=scripts.backend_bench ;;
    esac
    exec "$SPECDECODE_PYTHON" -u -m "$module" "$@"
    ;;
  marlin-init)
    exec "$SPECDECODE_PYTHON" -u -m scripts.prepare_marlin "$@"
    ;;
  quant)
    export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    exec "$SPECDECODE_PYTHON" -u -m scripts.quantize_draft "$@"
    ;;
  *)
    printf 'Usage: bash run.sh {bootstrap|preflight|download [--config-only]|install|smoke|spec|perf|quant|opt|online-serve|online-bench|online-suite|marlin-init|backend}\n' >&2
    exit 2
    ;;
esac
