#!/bin/bash

# cd /nas-space01/wdk2025/bsh/code/HEX && bash scripts/humano/eval_suite.sh
set -euo pipefail

hex_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$hex_root/scripts/humano/env.sh"
cd "$HUMANO_ROOT"

source "$hex_root/scripts/humano/eval_runtime.sh" "$PWD"
suite="${SUITE:-basic}"
condition="${CONDITION:-id}"
host="${HOST:-127.0.0.1}"
port="${PORT:-22085}"
num_episodes="${NUM_EPISODES:-25}"
eval_dir="${EVAL_DIR:-${hex_root}/results/humano/${condition}/${suite}}"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export HUMANO_SONIC_MODE=native
export HUMANO_SONIC_PROVIDER="${HUMANO_SONIC_PROVIDER:-cpu}"
export HUMANO_SONIC_CPU_THREADS="${HUMANO_SONIC_CPU_THREADS:-1}"
export PYTHONUNBUFFERED=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ -z "${VK_ICD_FILENAMES:-}" && -f "$PWD/downloads/nvidia_vulkan_icd.json" ]]; then
  export VK_ICD_FILENAMES="$PWD/downloads/nvidia_vulkan_icd.json"
fi

"$python_bin" "$hex_root/examples/HUMANO/eval_preflight.py" "$host" "$port" "$@"

exec "$python_bin" -m humano.cli.eval_suite \
  --policy remote --host "${host}" --port "${port}" \
  --suite-config "configs/suites/${suite}.json" \
  --data-root "data/eval/${condition}" \
  --num-episodes "${num_episodes}" --episode-start 0 --num-workers 1 \
  --sim-mode mujoco_isaac --wbc-controller sonic --hand-type dex3 \
  --success-criteria 0.9 --headless --save-video --fast \
  --eval-dir "${eval_dir}" \
  "$@"
