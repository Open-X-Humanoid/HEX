#!/bin/bash
set -e

cd /wgi/tina_lv/bsh/code/HUMANO

python_bin="${HUMANO_PYTHON:-$PWD/.venv/bin/python}"
suite="${SUITE:-basic}"
condition="${CONDITION:-id}"
host="${HOST:-127.0.0.1}"
port="${PORT:-22085}"
num_episodes="${NUM_EPISODES:-25}"
eval_dir="${EVAL_DIR:-/wgi/tina_lv/bsh/HEX/results/humano/${condition}/${suite}}"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export HUMANO_SONIC_MODE=native
export HUMANO_SONIC_PROVIDER="${HUMANO_SONIC_PROVIDER:-cpu}"

exec "$python_bin" -m humano.cli.eval_suite \
  --policy remote --host "${host}" --port "${port}" \
  --suite-config "configs/suites/${suite}.json" \
  --data-root "data/eval/${condition}" \
  --num-episodes "${num_episodes}" --episode-start 0 --num-workers 1 \
  --sim-mode mujoco_isaac --wbc-controller sonic --hand-type dex3 \
  --success-criteria 0.9 --headless --save-video \
  --eval-dir "${eval_dir}" \
  "$@"
