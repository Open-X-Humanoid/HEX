# Evaluate HEX with HUMANO

This guide runs a fine-tuned HEX policy across HUMANO's evaluation suites. HEX serves policy actions from its inference environment; HUMANO runs the MuJoCo/Isaac Sim evaluation. The batch launcher connects the two environments and runs suites sequentially.

## 1. Prepare the repositories and evaluation data

Keep the HEX and HUMANO repositories as siblings, or set `HEX_ROOT` and `HUMANO_ROOT` to their locations:

```text
workspace/
├── HEX/
└── HUMANO/
```

Follow the [HUMANO installation and data guide](https://github.com/Symbiosis-Robotics/HUMANO) to install simulator assets and evaluation datasets. Evaluation data must be available under `HUMANO/data/eval/id` and `HUMANO/data/eval/ood`.

Download the default fine-tuned checkpoint and its run metadata from [X-Humanoid/HEX-Model](https://huggingface.co/X-Humanoid/HEX-Model/blob/main/humano_finetuned/hex_ac50_100k_state_query_history2_ft/checkpoints/steps_100000_pytorch_model.pt). The run directory must include `config.yaml`, `dataset_statistics.json`, and `embodiment_registry.json`. From the HEX repository, download the complete run directory with:

```bash
python -m pip install -U huggingface_hub
hf download X-Humanoid/HEX-Model \
  --include "humano_finetuned/hex_ac50_100k_state_query_history2_ft/**" \
  --local-dir pretrained_models
```

The resulting checkpoint path is `HEX/pretrained_models/humano_finetuned/hex_ac50_100k_state_query_history2_ft/checkpoints/steps_100000_pytorch_model.pt`. The scripts also detect the same run under `pretrained_models/hex/humano_2B/` or `pretrained_models/HUMANO-2B/`. Download the base Qwen3-VL model to `HEX/pretrained_models/Qwen3-VL-2B-Instruct`, or set `HEX_BASE_VLM` to its location. Set `CHECKPOINT_PATH` to use a different fine-tuned checkpoint.

The shared `scripts/humano/env.sh` resolves these defaults for training and evaluation. Set `HEX_MODEL_ROOT` to use a different model directory; an existing legacy `pretrain_models/` directory is supported when `pretrained_models/` is absent. Inference loads the run metadata beside the selected checkpoint, so copied run directories do not depend on their original absolute paths. `HEX_BASE_VLM` overrides the base model path saved in the checkpoint configuration.

Evaluation launchers default to PyTorch SDPA attention. Set `HEX_ATTN_IMPLEMENTATION=flash_attention_2` to select FlashAttention in an environment that provides it; training retains its FlashAttention default.

## 2. Create and select the Python environments

Create two independent environments: HEX runs policy inference, while HUMANO installs its own simulator, MuJoCo, and evaluation dependencies. Do not install HUMANO's Isaac Sim stack into the HEX training/inference environment.

### HUMANO simulation environment

The HUMANO repository's [installation guide](https://github.com/Symbiosis-Robotics/HUMANO/blob/main/docs/install.md) is the source of truth. It currently targets Linux x86_64, Python 3.10, PyTorch 2.7.0 with CUDA 12.8, Isaac Sim 4.5.0, and MuJoCo 3.3.6. It uses `uv` and builds cuRobo after syncing the locked dependencies. Install the required host tools first (including NVIDIA driver/CUDA toolkit, a C++ compiler, Git LFS, `uv`, and `tmux`), then run:

```bash
git clone --recurse-submodules https://github.com/Symbiosis-Robotics/HUMANO.git
cd HUMANO
git lfs pull

uv sync --locked --python 3.10 --no-install-package nvidia-curobo
source .venv/bin/activate
bash scripts/setup/install_curobo.sh

# Download simulation assets and ID/OOD evaluation data.
bash scripts/setup/download_data.sh
bash scripts/download_dataset.sh

# Download the SONIC model files used by the default evaluation setup.
python scripts/setup/download_model.py
```

This evaluation workflow supports two HUMANO runtime configurations: the Isaac Sim 6.2.0 / Python 3.12 environment used for the evaluations described here, and the Isaac Sim 4.5.0 / Python 3.10 environment pinned by HUMANO's official lockfile. Choose either configuration; keep it separate from the HEX environment and set `HUMANO_PYTHON` to that environment's Python. The local [`requirements-isaac62.txt`](requirements-isaac62.txt) records the 6.2.0 runtime package versions, but does not install Isaac Sim or native CycloneDDS libraries. For the 4.5.0 option, follow HUMANO's `uv sync` setup above. Check the Isaac Sim [4.5.0 requirements](https://docs.isaacsim.omniverse.nvidia.com/4.5.0/installation/requirements.html) or [6.2.0 requirements](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/requirements.html) for the version you choose.

### HEX inference environment

Create the HEX environment separately, following the [HEX setup](../../readme.md#installation). For example:

```bash
cd /path/to/HEX
conda create -n hex python=3.10 -y
conda activate hex
# Install the CUDA-enabled PyTorch build required by the host.
pip install -r requirements.txt
pip install -e .
```

The scripts prefer `HEX/.venv/bin/python`, then a sibling `miniconda3/envs/hex/bin/python`, then `python` on `PATH`. They locate HUMANO either beside HEX or under the sibling `code/HUMANO` directory. For simulation, the launcher prefers `HUMANO/.venv-isaac62/bin/python` when present, then `HUMANO/.venv/bin/python`. Since the official HUMANO setup creates `.venv`, explicitly select it when both environments exist. Set these variables when using other environment locations:

```bash
export HEX_ROOT=/path/to/HEX
export HUMANO_ROOT=/path/to/HUMANO
export HEX_PYTHON=/path/to/hex-env/bin/python
export HUMANO_PYTHON="$HUMANO_ROOT/.venv/bin/python"  # official HUMANO uv environment
```

`HUMANO_ROOT` must point to the HUMANO checkout containing `src/`, `configs/`, and `data/`. `HEX_PYTHON` must provide HEX and CUDA-enabled PyTorch; `HUMANO_PYTHON` must import HUMANO and the installed Isaac Sim. Export `HUMANO_PYTHON` explicitly because this checkout may also contain `.venv-isaac62`, which the launcher otherwise prefers over the official `.venv`. The HEX and HUMANO processes use separate environments because their Python and PyTorch requirements differ.

## 3. Run all suites on ID data

From the HEX repository, start the default all-suite evaluation:

```bash
cd /path/to/HEX
bash scripts/humano/eval_all_suites.sh
```

This runs all eight suites (`basic advanced object spatial goal condition long movement`) on ID data, with 25 episodes per task and the default HUMANO fine-tuned 100k checkpoint. The launcher starts the local HEX inference service if needed, evaluates suites sequentially, and writes aggregate results under `HEX/results/humano/`.

## 4. Run all suites on OOD data only

Set `CONDITIONS` to all seven OOD conditions to exclude ID data:

```bash
CONDITIONS="ood/background ood/camera ood/distractor ood/language ood/lighting ood/robot_initial ood/sensor_noise" \
bash scripts/humano/eval_all_suites.sh
```

This runs all eight suites on OOD data, with 25 episodes per task. Set `NUM_EPISODES`, `CHECKPOINT_PATH`, `RUN_DIR`, `SUITES`, and `CONDITIONS` to select other run settings.

## 5. Run all suites on ID and OOD data

Use `--all-conditions` to evaluate ID and all seven OOD conditions across all eight suites:

```bash
bash scripts/humano/eval_all_suites.sh --all-conditions
```

The OOD conditions are `background`, `camera`, `distractor`, `language`, `lighting`, `robot_initial`, and `sensor_noise`. The default output directory is a timestamped directory under `HEX/results/humano/`. Set `RUN_DIR` to choose the output directory. To resume, reuse the original `RUN_DIR`, checkpoint, suites, conditions, and episode count:

```bash
RUN_DIR=/path/to/existing/id_run \
bash scripts/humano/eval_all_suites.sh --resume

RUN_DIR=/path/to/existing/id_ood_run \
bash scripts/humano/eval_all_suites.sh --all-conditions --resume

CONDITIONS="ood/background ood/camera ood/distractor ood/language ood/lighting ood/robot_initial ood/sensor_noise" \
RUN_DIR=/path/to/existing/ood_run \
bash scripts/humano/eval_all_suites.sh --resume
```

Each run writes `summary.json`, `summary.csv`, suite status, logs, and per-suite results under `RUN_DIR`.

## 6. Run suites with parallel jobs

Use the parallel launcher to split each suite's episodes across independent HEX policy servers and simulator jobs. Set `GPU_IDS` to available host GPU indices; `PARALLEL_JOBS` defaults to the number of IDs. This example runs all suites on ID and OOD data using two GPUs:

```bash
GPU_IDS=0,1 bash scripts/humano/eval_parallel_suites.sh --all-conditions
```

The script uses the default fine-tuned 100k checkpoint and Qwen3-VL base model. It defaults to ID only; omit `--all-conditions` for ID only, or set `CONDITIONS` and `SUITES` to select a subset. Set `NUM_EPISODES`, `PARALLEL_JOBS`, `RUN_DIR`, and the environment/path variables from Section 2 to adjust the run. Each condition/suite writes to its own subdirectory under `RUN_DIR`.

To resume an interrupted run, reuse the same `RUN_DIR` and settings:

```bash
GPU_IDS=0,1 RUN_DIR=/path/to/existing/parallel_run \
bash scripts/humano/eval_parallel_suites.sh --all-conditions --resume
```
