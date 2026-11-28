#!/usr/bin/env bash
set -euo pipefail

CONFIG="${1:-configs/fan_slider_6db.yaml}"
SEED="${2:-42}"

echo "=== SunoGuard Training Pipeline ==="
echo "Config: ${CONFIG} | Seed: ${SEED}"

sunoguard train --config "${CONFIG}" --seed "${SEED}"
sunoguard evaluate --config "${CONFIG}" --seed "${SEED}"
sunoguard export --config "${CONFIG}" --seed "${SEED}"
sunoguard report --config "${CONFIG}" --seed "${SEED}"

echo "=== Complete! Check reports/ and artifacts/exported/ ==="
