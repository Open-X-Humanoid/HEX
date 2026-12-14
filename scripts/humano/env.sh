#!/usr/bin/env bash

export HEX_ROOT="${HEX_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"

if [[ -z "${HEX_MODEL_ROOT:-}" ]]; then
  if [[ -d "$HEX_ROOT/pretrained_models" || ! -d "$HEX_ROOT/pretrain_models" ]]; then
    HEX_MODEL_ROOT="$HEX_ROOT/pretrained_models"
  else
    HEX_MODEL_ROOT="$HEX_ROOT/pretrain_models"
  fi
fi
export HEX_MODEL_ROOT

if [[ -z "${HUMANO_ROOT:-}" ]]; then
  if [[ -d "$HEX_ROOT/../HUMANO/src/humano" ]]; then
    HUMANO_ROOT="$HEX_ROOT/../HUMANO"
  elif [[ -d "$HEX_ROOT/../code/HUMANO/src/humano" ]]; then
    HUMANO_ROOT="$HEX_ROOT/../code/HUMANO"
  else
    HUMANO_ROOT="$HEX_ROOT/../HUMANO"
  fi
fi
export HUMANO_ROOT

if [[ -z "${HEX_PYTHON:-}" ]]; then
  for hex_python_candidate in "$HEX_ROOT/.venv/bin/python" "$HEX_ROOT/../miniconda3/envs/hex/bin/python"; do
    if [[ -x "$hex_python_candidate" ]]; then
      HEX_PYTHON="$hex_python_candidate"
      break
    fi
  done
  HEX_PYTHON="${HEX_PYTHON:-$(command -v python)}"
fi
export HEX_PYTHON
export HEX_BASE_VLM="${HEX_BASE_VLM:-$HEX_MODEL_ROOT/Qwen3-VL-${PARA_TYPE:-2B}-Instruct}"

if [[ -z "${CHECKPOINT_PATH:-}" ]]; then
  humano_checkpoint="hex_ac50_100k_state_query_history2_ft/checkpoints/steps_100000_pytorch_model.pt"
  CHECKPOINT_PATH="$HEX_MODEL_ROOT/humano_finetuned/$humano_checkpoint"
  for humano_model_dir in humano_finetuned hex/humano_2B HUMANO-2B; do
    if [[ -f "$HEX_MODEL_ROOT/$humano_model_dir/$humano_checkpoint" ]]; then
      CHECKPOINT_PATH="$HEX_MODEL_ROOT/$humano_model_dir/$humano_checkpoint"
      break
    fi
  done
fi
export CHECKPOINT_PATH

export PRETRAINED_RUN_ID="${PRETRAINED_RUN_ID:-hex_ac100_200k_state_query_history2}"
if [[ -z "${PRETRAINED_RUN_ROOT_DIR:-}" ]]; then
  PRETRAINED_RUN_ROOT_DIR="$HEX_MODEL_ROOT/HEX-Model/pretrained_model"
  for hex_pretrained_dir in "$HEX_MODEL_ROOT/HEX-Model/pretrained_model" "$HEX_MODEL_ROOT/pretrained_model" "$HEX_MODEL_ROOT/HEX-Model"; do
    if [[ -d "$hex_pretrained_dir/$PRETRAINED_RUN_ID" ]]; then
      PRETRAINED_RUN_ROOT_DIR="$hex_pretrained_dir"
      break
    fi
  done
fi
export PRETRAINED_RUN_ROOT_DIR
