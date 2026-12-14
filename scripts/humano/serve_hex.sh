#!/bin/bash
set -euo pipefail

hex_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$hex_root"
source "$hex_root/scripts/humano/env.sh"
humano_root="$HUMANO_ROOT"
python_bin="$HEX_PYTHON"
checkpoint_path="$CHECKPOINT_PATH"
host="${HOST:-127.0.0.1}"
port="${PORT:-22085}"

export PYTHONPATH="$PWD:${humano_root}/src:${hex_root}/examples/HUMANO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export NO_ALBUMENTATIONS_UPDATE=1
export HEX_ATTN_IMPLEMENTATION="${HEX_ATTN_IMPLEMENTATION:-sdpa}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "$python_bin" -m humano.policy.server \
  --adapter policy_adapter:load_policy \
  --checkpoint "${checkpoint_path}" \
  --host "${host}" \
  --port "${port}" \
  "$@"
