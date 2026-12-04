#!/bin/bash
set -e

cd /wgi/tina_lv/bsh/code/HUMANO

python_bin="${HUMANO_PYTHON:-$PWD/.venv/bin/python}"
suite="${SUITE:-basic}"
task="${TASK:-G1WholebodyGroundBoxPickTeleop}"
condition="${CONDITION:-id}"
host="${HOST:-127.0.0.1}"
port="${PORT:-22085}"
num_episodes="${NUM_EPISODES:-1}"
eval_dir="${EVAL_DIR:-/wgi/tina_lv/bsh/HEX/results/humano/${condition}/${suite}/${task}}"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export HUMANO_EVAL_INSTRUCTION_SOURCE=data
export HUMANO_SONIC_MODE=native
export HUMANO_SONIC_PROVIDER="${HUMANO_SONIC_PROVIDER:-cpu}"

exec "$python_bin" -m humano.cli.eval_task \
  "humano/${task}-v0" remote --host "${host}" --port "${port}" \
  --data-format lerobot --sim-mode mujoco_isaac \
  --data-dir "data/eval/${condition}/${suite}/${task}" \
  --num-episodes "${num_episodes}" --episode-start 0 --num-workers 1 \
  --wbc-controller sonic --hand-type dex3 --success-criteria 0.9 \
  --headless --save-video --eval-dir "${eval_dir}" \
  "$@"
