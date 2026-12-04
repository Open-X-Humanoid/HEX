#!/bin/bash
# set -e

# bash /wgi/tina_lv/bsh/HEX/scripts/humano/fine_tune_hex_split.sh

cd /wgi/tina_lv/bsh/code/HEX || exit 1

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export NCCL_BLOCKING_WAIT=1
export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=1000
export action_input_dim=2

para_type=2B
base_vlm=/wgi/tina_lv/bsh/HEX/pretrained_models/Qwen3-VL-${para_type}-Instruct
python_bin=/wgi/tina_lv/bsh/miniconda3/envs/hex/bin/python
data_root_dir=/wgi/tina_lv/bsh/code/HUMANO/data/train

vision_history_length=2
enable_mee=false
max_train_steps=30000
save_interval=30000
train_steps_k="$((max_train_steps / 1000))k"
run_id=hex_ac50_${train_steps_k}_state_query_history${vision_history_length}_ft
run_root_dir=/wgi/tina_lv/bsh/HEX/pretrained_models/hex/humano_split_${para_type}

pretrained_run_root_dir=/wgi/tina_lv/bsh/HEX/pretrained_models/HEX-Model
pretrained_run_id=hex_ac100_200k_state_query_history2
pretrained_models_path=${pretrained_run_root_dir}/${pretrained_run_id}/checkpoints/steps_200000_pytorch_model.pt
visible_devices="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
num_processes=8

# suites=(advanced basic condition goal long movement object spatial)
suites=(advanced condition goal)
suites=(long movement)
suites=(object spatial)
# suites=(basic)

for suite in "${suites[@]}"; do
  echo "Fine-tuning HUMANO suite: ${suite}"
  CUDA_VISIBLE_DEVICES="${visible_devices}" "$python_bin" -m accelerate.commands.launch \
    --config_file hex/config/deepseeds/deepspeed_zero2.yaml \
    --num_processes "${num_processes}" \
    --main_process_port "${MASTER_PORT:-29500}" \
    hex/training/fine_tune_hex.py \
    --config_yaml hex/config/training/hex_humano.yaml \
    --framework.name HEX \
    --framework.qwenvl.base_vlm "${base_vlm}" \
    --framework.pretrained_run_root_path "${pretrained_models_path}" \
    --framework.pretrained_run_root_dir "${pretrained_run_root_dir}" \
    --framework.pretrained_run_id "${pretrained_run_id}" \
    --framework.action_model.action_hidden_dim 2 \
    --framework.action_model.action_model_type DiT-B \
    --framework.qwenvl.add_query True \
    --datasets.vla_data.data_root_dir "${data_root_dir}" \
    --datasets.vla_data.data_mix "humano_${suite}" \
    --datasets.vla_data.per_device_batch_size 16 \
    --datasets.vla_data.need_state True \
    --datasets.vla_data.need_tag True \
    --datasets.vla_data.vision_history_length "${vision_history_length}" \
    --trainer.freeze_modules "" \
    --trainer.num_warmup_steps_state 1000 \
    --trainer.max_train_steps "${max_train_steps}" \
    --trainer.save_interval "${save_interval}" \
    --trainer.logging_frequency 100 \
    --trainer.eval_interval 10000 \
    --trainer.learning_rate.qwen_vl_interface 1e-5 \
    --trainer.learning_rate.state_model 4e-5 \
    --trainer.learning_rate.action_model 4e-5 \
    --run_root_dir "${run_root_dir}/${suite}" \
    --run_id "${run_id}" \
    --wandb_project hex_humano_split \
    --enable_mee "${enable_mee}" \
    "$@"
done
