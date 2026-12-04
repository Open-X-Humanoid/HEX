# HEX evaluation on HUMANO

Use two terminals: HEX inference runs in the HEX environment, while simulation
runs in your installed HUMANO environment (MuJoCo, Isaac Sim, SONIC and assets).
The scripts use the HUMANO-adapted model code in `/wgi/tina_lv/bsh/code/HEX`.
They do not modify training or start evaluation automatically.

## 1. Start the policy service

Select a **finished fine-tuned checkpoint**, not the original pretrained weights:

```bash
cd /wgi/tina_lv/bsh/HEX
CHECKPOINT_PATH=/path/to/run/checkpoints/steps_30000_pytorch_model.pt \
CUDA_VISIBLE_DEVICES=0 bash scripts/humano/serve_hex.sh
```

By default the script selects the Basic split run at
`pretrained_models/hex/humano_split_2B/basic/hex_ac50_30k_state_query_history2_ft/checkpoints/steps_30000_pytorch_model.pt`.
Keep `config.yaml`, `dataset_statistics.json` and `embodiment_registry.json`
in the checkpoint's run directory. The VLM and run paths in `config.yaml` must
still be accessible. `HOST` and `PORT` default to `127.0.0.1:22085`.
Check readiness from another terminal:

```bash
curl http://127.0.0.1:22085/health
```

## 2. Check one task first

The evaluation scripts default to `/wgi/tina_lv/bsh/code/HUMANO/.venv/bin/python`,
separate from the HEX training environment. Set `HUMANO_PYTHON` to override it.

```bash
cd /wgi/tina_lv/bsh/HEX
bash scripts/humano/eval_task.sh
```

This runs one episode of Basic GroundBoxPick and saves video and evaluation logs.
Change `SUITE`, `TASK`, `CONDITION`, `NUM_EPISODES` or `EVAL_DIR` when needed.
Both processes must see the updated HUMANO source: `sonic_policy.py` now sends
the actual root quaternion, which the HEX state input requires.

## 3. Evaluate a suite

```bash
SUITE=basic NUM_EPISODES=25 bash scripts/humano/eval_suite.sh
SUITE=basic CONDITION=ood/lighting NUM_EPISODES=25 bash scripts/humano/eval_suite.sh
```

`NUM_EPISODES` is the episode count **per task**. Outputs default to
`results/humano/<condition>/<suite>/`, including `summary.json`, `summary.csv`
and per-task metrics/videos. Give each checkpoint a distinct `EVAL_DIR` to
avoid overwriting or mixing results. The seven OOD conditions are
`background`, `camera`, `distractor`, `language`, `lighting`, `robot_initial`
and `sensor_noise`; use `CONDITION=ood/<name>`. All scripts forward additional
CLI arguments, for example `--no-save-video` or `--episode-start 1`.

For split training, restart the server with each suite's own checkpoint before
evaluating that suite's ID/OOD sets. For joint training, keep one checkpoint
and evaluate all eight suites. Do not connect concurrent evaluation jobs to
the same stateful policy service. These launchers run in the foreground.

## Interface alignment

- RGB ego images resize to 224 x 224 using the training loader's PIL path,
  without BGR conversion or rotation.
- State uses the training order: seven joint groups (43), root orientation
  quaternion in MuJoCo `wxyz` order (4), projected gravity (3).
- State q99 normalization and action inverse-q99 normalization use the
  **fine-tuned run's** `unitree_g1_sonic` statistics, not evaluation data.
- Actions are `[motion_token(64), left_hand_joints(7), right_hand_joints(7)]`.
  HEX predicts 50 frames; the adapter returns the first 40 because HUMANO's
  policy protocol requires `(40, 78)`. No padding or temporal resampling.
- Episode reset clears HEX's visual query history and inference seed state.
- The online HEX inference path casts visual-query and action-conditioning
  tensors to their head weights' dtype; training code is unchanged.
- Evaluation uses `data/eval/id` or `data/eval/ood/...`, never `data/train`.

## Validation status

The launchers pass Bash syntax and mocked launch checks. Adapter state packing,
q99 transforms against the training implementation, RGB resizing, 50-to-40
action slicing, HUMANO request/response serialization, seeded inference/reset
and mixed-precision online inference pass isolated checks with a fake model.
These initial checks used a fake model; real checkpoint checks are recorded below.

### Basic checkpoint check (2026-12-04)

The Basic `steps_30000_pytorch_model.pt` checkpoint loads successfully. Offline
inference on episode 0, frames 0–2 of each of the ten Basic training tasks passes
(30 frames total), including query history and per-task reset. All returned
actions are finite with shape `(40, 78)`. This uses training observations and is
not a held-out evaluation or a closed-loop task success rate.

The real checkpoint exposed an FP32/BF16 mismatch in the state MoE's inference
scatter accumulation. `code/HEX/hex/model/modules/state_model/HEX_L2_StateDecoder.py`
now casts expert outputs to the accumulation buffer dtype; a CPU autocast
regression test covers this path without changing the training forward path.

A one-episode Basic GroundBox rollout was attempted, but Isaac Sim could not
create a Vulkan GPU device on this A100 runtime (`No device could be created`,
`GPU Foundation is not initialized`). No episode completed and no success rate
or rollout video is available. An Isaac-compatible ray-tracing GPU/runtime is
required to continue the official `mujoco_isaac` evaluation.

Results and logs are under `/wgi/tina_lv/bsh/HEX/results/humano/id/basic/`:
`offline_smoke/suite_summary.json`, `offline_suite_smoke.log`, and
`G1WholebodyGroundBoxPickTeleop/eval_latest.log`.

## Installed evaluation environment (2026-12-03)

The isolated runtime is `/wgi/tina_lv/bsh/code/HUMANO/.venv`, based on standalone
Python 3.10.22, PyTorch 2.7.0+cu128, MuJoCo 3.3.6 and Isaac Sim 4.5.0.0.
The original `miniconda3/envs/hex` environment is unchanged. Both evaluation
launchers select this runtime by default, without requiring activation.

- GPU matrix multiplication on the available A100 and CPU SONIC decoder
  inference pass. All five cuRobo CUDA extensions import successfully;
  they were compiled for A100 (`TORCH_CUDA_ARCH_LIST=8.0`). Rebuild cuRobo
  if moving evaluation to a different GPU architecture.
- Both evaluation CLI help commands pass. All six scene resource inventories
  match their recorded file sizes, with no missing files.
- The proxy rejects NVIDIA's `.cn` mirror, so the installation uses the
  official `.com` wheel URLs, retaining the lockfile's SHA256 values.
  The repository's `pyproject.toml` and `uv.lock` are unchanged.
- The pinned CUDA ONNX Runtime storage domain is also blocked. CPU
  `onnxruntime==1.17.1` is installed instead, matching the launchers' default
  `HUMANO_SONIC_PROVIDER=cpu`. `uv pip check` consequently reports the one
  unresolved **distribution requirement** for `onnxruntime-gpu`; CPU SONIC
  inference itself passes. GPU SONIC decoding has not been installed.
- Isaac Sim API import stops at its first-use NVIDIA EULA prompt. Review and
  accept the license yourself if you agree; no license acceptance or complete
  simulator startup was performed during installation.

Downloads, exact exported installation requirements and validation logs are
under `/wgi/tina_lv/bsh/.cache/humano-eval/`, including `install.log`,
`curobo-build.log`, `runtime-check.log`, `final-import-check.log` and
`pip-check.log`. A plain `uv sync` will try to restore the original GPU ONNX
Runtime requirement and the blocked mirror; it does not preserve this CPU
fallback installation automatically.
