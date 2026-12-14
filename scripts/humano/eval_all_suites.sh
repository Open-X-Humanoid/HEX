#!/bin/bash
# Run selected HUMANO suites/conditions sequentially with one HEX checkpoint.
set -euo pipefail

hex_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$hex_root"
source "$hex_root/scripts/humano/env.sh"
source "$hex_root/scripts/humano/eval_runtime.sh" "$HUMANO_ROOT"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-22085}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export HUMANO_EVAL_GPU_ID="${HUMANO_EVAL_GPU_ID:-1}"
export VK_ICD_FILENAMES="${VK_ICD_FILENAMES:-${HUMANO_ROOT}/downloads/nvidia_vulkan_icd.json}"
export PYTHONUNBUFFERED=1
export NO_ALBUMENTATIONS_UPDATE=1
export NUM_EPISODES="${NUM_EPISODES:-25}"
export SUITES="${SUITES:-basic advanced object spatial goal condition long movement}"
export CONDITIONS="${CONDITIONS:-id}"
run_dir_was_set=0
[[ -n "${RUN_DIR:-}" ]] && run_dir_was_set=1
export RUN_DIR="${RUN_DIR:-${hex_root}/results/humano/all_suites_$(date +%Y%m%d_%H%M%S)_$$}"
dry_run=0
resume=0
while (($#)); do
  case "$1" in
    --dry-run) dry_run=1 ;;
    --resume) resume=1 ;;
    --all-conditions)
      export CONDITIONS="id ood/background ood/camera ood/distractor ood/language ood/lighting ood/robot_initial ood/sensor_noise"
      ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/humano/eval_all_suites.sh [--dry-run] [--all-conditions] [--resume]

Defaults: all 8 suites, ID data, 25 episodes/task, GPU 1, HUMANO fine-tuned 100k checkpoint.
--all-conditions adds all 7 OOD conditions to ID.
--dry-run validates paths/data and writes the plan, without starting simulation.

Environment overrides: NUM_EPISODES, RUN_DIR, SUITES, CONDITIONS, CHECKPOINT_PATH,
HOST, PORT, CUDA_VISIBLE_DEVICES, HUMANO_EVAL_GPU_ID, HUMANO_ROOT, HUMANO_PYTHON.
Set RUN_DIR to a previous run directory and add --resume to continue it.
The same checkpoint is used for every suite. Logs and videos go under RUN_DIR.
An existing healthy server is reused; it must be serving CHECKPOINT_PATH.
Otherwise a server is started automatically and stopped when this script exits.
HELP
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done

if ((resume && !run_dir_was_set)); then
  echo "--resume requires RUN_DIR to point to an existing run directory." >&2
  exit 2
fi
if ((resume)) && [[ ! -d "$RUN_DIR" ]]; then
  echo "Cannot resume: RUN_DIR does not exist: $RUN_DIR" >&2
  exit 2
fi

[[ -x "$HUMANO_PYTHON" ]] || { echo "Missing HUMANO Python: $HUMANO_PYTHON" >&2; exit 1; }
[[ -f "$CHECKPOINT_PATH" ]] || { echo "Missing checkpoint: $CHECKPOINT_PATH" >&2; exit 1; }
[[ -f "$VK_ICD_FILENAMES" ]] || { echo "Missing Vulkan ICD: $VK_ICD_FILENAMES" >&2; exit 1; }
command -v curl >/dev/null
command -v flock >/dev/null
mkdir -p "$RUN_DIR"
export RUN_DIR="$(cd "$RUN_DIR" && pwd)"
exec 8>"$RUN_DIR/.run.lock"
flock -n 8 || { echo "This RUN_DIR is already in use." >&2; exit 1; }

# Validate every requested dataset before starting a potentially long run.
"$HUMANO_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

root = Path(os.environ['HUMANO_ROOT']).resolve()
out = Path(os.environ['RUN_DIR'])
episodes = int(os.environ['NUM_EPISODES'])
if episodes < 1:
    raise SystemExit('NUM_EPISODES must be positive')
suites = os.environ['SUITES'].split()
conditions = os.environ['CONDITIONS'].split()
allowed = {'id', *(f'ood/{x}' for x in ('background', 'camera', 'distractor', 'language', 'lighting', 'robot_initial', 'sensor_noise'))}
if not suites or not conditions or not set(conditions) <= allowed:
    raise SystemExit('Invalid SUITES or CONDITIONS')
if len(set(suites)) != len(suites) or len(set(conditions)) != len(conditions):
    raise SystemExit('Duplicate suite or condition')
plan = []
for condition in conditions:
    for suite in suites:
        if suite not in {'basic', 'advanced', 'object', 'spatial', 'goal', 'condition', 'long', 'movement'}:
            raise SystemExit(f'Unknown suite: {suite}')
        tasks = json.loads((root / 'configs/suites' / f'{suite}.json').read_text())['tasks']
        for task in tasks:
            paths = [root / 'data/eval' / condition / suite / name / 'meta/info.json' for name in (task, task + '-v0')]
            info = next((p for p in paths if p.is_file()), None)
            if info is None:
                raise SystemExit(f'Missing dataset: {paths[0]}')
            available = json.loads(info.read_text())['total_episodes']
            if available < episodes:
                raise SystemExit(f'{info}: only {available} episodes, requested {episodes}')
        plan.append((condition, suite, len(tasks)))
config = dict(checkpoint=str(Path(os.environ['CHECKPOINT_PATH']).resolve()), humano_root=str(root),
              suites=suites, conditions=conditions, num_episodes=episodes)
manifest = out / 'run_config.json'
if manifest.exists() and json.loads(manifest.read_text()) != config:
    raise SystemExit('Existing run_config.json differs. Use a new RUN_DIR.')
manifest.write_text(json.dumps(config, indent=2) + '\n')
(out / 'plan.tsv').write_text(''.join(f'{c}\t{s}\t{n}\n' for c, s, n in plan))
print(f'Plan: {len(suites)} suites, {len(conditions)} conditions, '
      f'{sum(n for _, _, n in plan)} tasks, {sum(n for _, _, n in plan) * episodes} episodes')
print(f'Checkpoint: {config["checkpoint"]}')
print(f'Results: {out}')
PY
if ((dry_run)); then
  echo "Preflight passed; no server or simulation was started."
  exit 0
fi

# Protect the stateful service from concurrent clients launched by this script.
exec 9>"${hex_root}/results/humano/.eval_all_${HOST//[^a-zA-Z0-9]/_}_${PORT}.lock"
flock -n 9 || { echo "Another all-suite evaluation is using this service." >&2; exit 1; }

# Ask the person running the script; never silently accept a license.
case "${OMNI_KIT_ACCEPT_EULA:-}" in
  YES|yes|Yes|Y|y|1) ;;
  *)
    echo "Isaac Sim requires acceptance of the NVIDIA Omniverse License Agreement:"
    echo "https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html"
    if ! read -r -p 'Do you accept the EULA? (Yes/No): ' answer || [[ "${answer,,}" != yes ]]; then
      echo "EULA was not accepted; evaluation was not started." >&2
      exit 1
    fi
    ;;
esac
export OMNI_KIT_ACCEPT_EULA=YES

exec > >(tee -a "$RUN_DIR/runner.log") 2>&1
server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
health_url="http://${HOST}:${PORT}/health"
healthy() {
  curl --max-time 3 --fail --silent "$health_url" |
    "$HUMANO_PYTHON" -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get("status")=="ok" and d.get("action_shape")==[40,78] else 1)' 2>/dev/null
}
if healthy; then
  if [[ "$HOST" == 127.0.0.1 || "$HOST" == localhost ]]; then
    "$HUMANO_PYTHON" - <<'PY'
import os
from pathlib import Path

expected = Path(os.environ['CHECKPOINT_PATH']).resolve()
for proc in Path('/proc').glob('[0-9]*/cmdline'):
    try:
        args = proc.read_bytes().decode().split('\0')
        if 'humano.policy.server' not in args:
            continue
        port = args[args.index('--port') + 1] if '--port' in args else '21000'
        if port != os.environ['PORT']:
            continue
        checkpoint = Path(args[args.index('--checkpoint') + 1])
        if not checkpoint.is_absolute():
            checkpoint = proc.parent / 'cwd' / checkpoint
        if checkpoint.resolve() == expected:
            print(f'Existing server checkpoint verified (PID {proc.parent.name}).')
            break
    except (OSError, ValueError, IndexError, UnicodeError):
        continue
else:
    raise SystemExit('Cannot verify the existing local server checkpoint. Use a free PORT to start a dedicated server.')
PY
  fi
  echo "Reusing server at $health_url."
else
  if [[ "$HOST" != 127.0.0.1 && "$HOST" != localhost ]]; then
    echo "Remote server is unavailable: $health_url" >&2
    exit 1
  fi
  echo "Starting HEX server; log: $RUN_DIR/server.log"
  bash scripts/humano/serve_hex.sh >"$RUN_DIR/server.log" 2>&1 8>&- 9>&- &
  server_pid=$!
  deadline=$((SECONDS + ${SERVER_START_TIMEOUT:-600}))
  until healthy; do
    if ! kill -0 "$server_pid" 2>/dev/null || ((SECONDS >= deadline)); then
      echo "HEX server failed to become ready."
      tail -n 40 "$RUN_DIR/server.log"
      exit 1
    fi
    sleep 2
  done
fi

printf 'condition\tsuite\texit_code\n' >"$RUN_DIR/suite_status.tsv"
failed=0
while IFS=$'\t' read -r condition suite task_count; do
  suite_dir="$RUN_DIR/$condition/$suite"
  mkdir -p "$suite_dir"
  echo "[$(date -Is)] $condition / $suite: $task_count tasks, $NUM_EPISODES episodes/task"
  suite_args=()
  ((resume)) && suite_args+=(--resume)
  if CONDITION="$condition" SUITE="$suite" EVAL_DIR="$suite_dir" \
       env -u CUDA_VISIBLE_DEVICES bash scripts/humano/eval_suite.sh "${suite_args[@]}" 2>&1 | tee -a "$suite_dir/console.log"; then
    code=0
  else
    code=$?
    failed=1
    echo "Suite failed ($code); see $suite_dir/console.log. Continuing to the next suite."
  fi
  printf '%s\t%s\t%s\n' "$condition" "$suite" "$code" >>"$RUN_DIR/suite_status.tsv"
done <"$RUN_DIR/plan.tsv"

"$HUMANO_PYTHON" - <<'PY'
import csv
import json
import os
from pathlib import Path

root = Path(os.environ['RUN_DIR'])
statuses = {(r['condition'], r['suite']): int(r['exit_code'])
            for r in csv.DictReader((root / 'suite_status.tsv').open(), delimiter='\t')}
rows = []
for condition, suite, count in csv.reader((root / 'plan.tsv').open(), delimiter='\t'):
    path = root / condition / suite / 'summary.json'
    row = dict(condition=condition, suite=suite, exit_code=statuses[(condition, suite)], requested_tasks=int(count),
               completed_tasks=0, failed_tasks=int(count), episodes=0,
               successful_episodes=0, success_rate=None, summary_path=str(path))
    if path.is_file():
        data = json.loads(path.read_text())
        for key in ('completed_tasks', 'failed_tasks', 'episodes', 'successful_episodes', 'success_rate'):
            row[key] = data[key]
    rows.append(row)
requested = sum(r['requested_tasks'] for r in rows) * int(os.environ['NUM_EPISODES'])
episodes = sum(r['episodes'] for r in rows)
successes = sum(r['successful_episodes'] for r in rows)
result = dict(runs=rows, requested_episodes=requested, completed_episodes=episodes,
              successful_episodes=successes, success_rate=successes / episodes if episodes else None,
              complete=episodes == requested and all(r['failed_tasks'] == 0 and r['exit_code'] == 0 for r in rows))
(root / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
with (root / 'summary.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
print(f'Completed episodes: {episodes}/{requested}; successes: {successes}')
print(f'Aggregate summaries: {root / "summary.json"} and {root / "summary.csv"}')
PY
exit "$failed"
