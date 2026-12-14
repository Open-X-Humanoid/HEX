#!/usr/bin/env bash
# Run HUMANO suites sequentially, splitting each suite across parallel GPU jobs.
set -euo pipefail

hex_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
source "$hex_root/scripts/humano/env.sh"
source "$HEX_ROOT/scripts/humano/eval_runtime.sh" "$HUMANO_ROOT"

export NUM_EPISODES="${NUM_EPISODES:-25}"
export SUITES="${SUITES:-basic advanced object spatial goal condition long movement}"
export CONDITIONS="${CONDITIONS:-id}"
export GPU_IDS="${GPU_IDS:-}"
if [[ -n "$GPU_IDS" ]]; then
  gpu_count="$(awk -F, '{print NF}' <<<"$GPU_IDS")"
else
  gpu_count=0
fi
export PARALLEL_JOBS="${PARALLEL_JOBS:-$gpu_count}"

run_dir_was_set=0
[[ -n "${RUN_DIR:-}" ]] && run_dir_was_set=1
export RUN_DIR="${RUN_DIR:-$HEX_ROOT/results/humano/parallel_suites_$(date +%Y%m%d_%H%M%S)_$$}"
resume=0
while (($#)); do
  case "$1" in
    --all-conditions)
      export CONDITIONS="id ood/background ood/camera ood/distractor ood/language ood/lighting ood/robot_initial ood/sensor_noise"
      ;;
    --resume) resume=1 ;;
    -h|--help)
      cat <<'HELP'
Usage: GPU_IDS=0,1 bash scripts/humano/eval_parallel_suites.sh [--all-conditions] [--resume]

Defaults: all 8 suites, ID data, 25 episodes/task, default HUMANO fine-tuned 100k checkpoint.
Set GPU_IDS to one host GPU index per parallel job. PARALLEL_JOBS defaults to the number of IDs.
--all-conditions includes ID and all 7 OOD conditions.
--resume requires RUN_DIR to point to the original parallel run.

Environment overrides: HEX_ROOT, HUMANO_ROOT, HEX_PYTHON, HUMANO_PYTHON,
CHECKPOINT_PATH, HEX_BASE_VLM, NUM_EPISODES, SUITES, CONDITIONS, GPU_IDS,
PARALLEL_JOBS, RUN_DIR.
HELP
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if ((PARALLEL_JOBS < 1 || gpu_count < 1 || PARALLEL_JOBS != gpu_count)); then
  echo "Set GPU_IDS to one comma-separated host GPU index per parallel job; PARALLEL_JOBS must match." >&2
  exit 2
fi
if ((resume && !run_dir_was_set)); then
  echo "--resume requires RUN_DIR to point to an existing parallel run directory." >&2
  exit 2
fi
if ((resume)) && [[ ! -d "$RUN_DIR" ]]; then
  echo "Cannot resume: RUN_DIR does not exist: $RUN_DIR" >&2
  exit 2
fi

[[ -x "$HEX_PYTHON" ]] || { echo "Missing HEX Python: $HEX_PYTHON" >&2; exit 1; }
[[ -x "$HUMANO_PYTHON" ]] || { echo "Missing HUMANO Python: $HUMANO_PYTHON" >&2; exit 1; }
[[ -f "$CHECKPOINT_PATH" ]] || { echo "Missing checkpoint: $CHECKPOINT_PATH" >&2; exit 1; }
[[ -d "$HEX_BASE_VLM" ]] || { echo "Missing base VLM directory: $HEX_BASE_VLM" >&2; exit 1; }
[[ -f "$HUMANO_ROOT/scripts/run/launch_evaluation.py" ]] || { echo "Missing HUMANO evaluation launcher under $HUMANO_ROOT" >&2; exit 1; }

export RUN_DIR
mkdir -p "$RUN_DIR"
export RUN_DIR="$(cd "$RUN_DIR" && pwd)"
export PYTHONPATH="$HEX_ROOT/examples/HUMANO${PYTHONPATH:+:$PYTHONPATH}"

read -r -a suites <<<"$SUITES"
read -r -a conditions <<<"$CONDITIONS"
resume_args=()
((resume)) && resume_args+=(--resume)

for condition in "${conditions[@]}"; do
  for suite in "${suites[@]}"; do
    suite_config="$HUMANO_ROOT/configs/suites/$suite.json"
    data_root="$HUMANO_ROOT/data/eval/$condition"
    eval_dir="$RUN_DIR/$condition/$suite"
    [[ -f "$suite_config" ]] || { echo "Missing suite config: $suite_config" >&2; exit 1; }
    [[ -d "$data_root/$suite" ]] || { echo "Missing evaluation data: $data_root/$suite" >&2; exit 1; }
    mkdir -p "$eval_dir"
    echo "[$(date -Is)] $condition / $suite: $NUM_EPISODES episodes/task, $PARALLEL_JOBS parallel jobs on GPUs $GPU_IDS"
    "$HUMANO_PYTHON" "$HUMANO_ROOT/scripts/run/launch_evaluation.py" \
      --policy remote --server-module launch_hex_server \
      --run-dir "$CHECKPOINT_PATH" --server-python "$HEX_PYTHON" \
      --suite-config "$suite_config" --data-root "$data_root" \
      --eval-dir "$eval_dir" \
      --sim-mode mujoco_isaac --wbc-controller sonic \
      --sonic-mode native --sonic-provider cpu \
      --num-episodes "$NUM_EPISODES" --episode-start 0 --num-workers 1 \
      --parallel-jobs "$PARALLEL_JOBS" --gpu-ids "$GPU_IDS" \
      --seed 42 --headless --no-save-video --fast "${resume_args[@]}"
  done
done
