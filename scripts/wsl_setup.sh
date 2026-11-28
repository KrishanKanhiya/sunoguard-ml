#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENV_DIR="${HOME}/.venvs/sunoguard"
PIP_TMP="${HOME}/.tmp_pip"

mkdir -p "${PIP_TMP}"
trap 'rm -rf "${PIP_TMP}"' EXIT
export TMPDIR="${PIP_TMP}"

python3 -m venv "${VENV_DIR}"
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

python -m pip install --no-cache-dir --upgrade pip
pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu130
pip install --no-cache-dir -e "${PROJECT_DIR}[dev]"

python -c "import torch, soundfile, librosa; print('TORCH:', torch.__version__, 'CUDA_BUILD:', torch.version.cuda, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
