#!/bin/bash
export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_TIMEOUT=22
export NCCL_IB_TC=160
export NCCL_NET_GDR_LEVEL=2
export NCCL_ALGO=Ring
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

wandb offline

task=reward_model_v1
version=20260518_v28_1.5B
epoch=10
lora_rank=64
cutoff_len=1280
# 基座模型
MODEL_PATH="/path/to/Qwen2.5-1.5B-Instruct"

# 项目目录, 替换
PROJECT_DIR=/path/to/task_decomposition/pref_reward_model
CODE_DIR=$PROJECT_DIR/code
data_dir=$PROJECT_DIR/data
# 训练集集目录
train_path=$data_dir/origin_data/$task/$version/train.tsv
dev_path=$data_dir/origin_data/$task/$version/test.tsv
# 模型保存地址
OUTPUT_PATH=$data_dir/output_models/$TASK/$version
log_dir=$data_dir/logs

torchrun \
    --nproc_per_node=\$nproc_per_node --nnodes=\$nnodes --node_rank=\$node_rank --master_addr=\$master_addr \
    --master_port=7569  $CODE_DIR/train_reward_model.py \
  --model  $MODEL_PATH \
  --train_path $train_path \
  --dev_path $dev_path \
  --save_dir $OUTPUT_PATH \
  --img_log_dir $log_dir \
  --img_log_name $TASK_$version \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-5 \
  --weight_decay 0.1 \
  --warmup_steps 100 \
  --lr_scheduler_type cosine \
  --cutoff_len  $cutoff_len \
  --save_steps 20 \
  --num_train_epochs 10 \
  --ddp_timeout 9000 \
  --logging_steps 10 \
  --num_train_epochs $epoch \
   --lora_rank $lora_rank \
