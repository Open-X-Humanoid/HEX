#!/bin/bash
set -e

cd /wgi/tina_lv/bsh/code/HEX

humano_root=/wgi/tina_lv/bsh/code/HUMANO
hex_root=/wgi/tina_lv/bsh/HEX
python_bin=/wgi/tina_lv/bsh/miniconda3/envs/hex/bin/python
checkpoint_path="${CHECKPOINT_PATH:-${hex_root}/pretrained_models/hex/humano_split_2B/basic/hex_ac50_30k_state_query_history2_ft/checkpoints/steps_30000_pytorch_model.pt}"
host="${HOST:-127.0.0.1}"
port="${PORT:-22085}"

export PYTHONPATH="$PWD:${humano_root}/src:${hex_root}/examples/HUMANO${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

exec "$python_bin" -m humano.policy.server \
  --adapter policy_adapter:load_policy \
  --checkpoint "${checkpoint_path}" \
  --host "${host}" \
  --port "${port}" \
  "$@"
