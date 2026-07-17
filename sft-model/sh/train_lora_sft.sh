export NCCL_SOCKET_IFNAME=eth0
export NCCL_IB_TIMEOUT=22
export NCCL_IB_TC=160
export NCCL_NET_GDR_LEVEL=2
export NCCL_ALGO=Ring
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1

wandb offline


# 替换 task 和 version
task=<task>
version=<version>
epoch=5

# 修改成你的项目目录
PROJECT_DIR=/path/to/task_decomposition/sft-model
# 基座模型
MODEL_PATH= /path/to/Qwen3-8B/

train_fname=train_alpaca
CODE_DIR=$PROJECT_DIR/LLaMA-Factory/
# 数据目录，包含数据集，保存的模型
data_dir=$PROJECT_DIR/data
datasetinfo_dir=$data_dir/origin_data
# 训练集集目录
origin_dataset_dir=$data_dir/origin_data/task/$version
# 模型保存地址
OUTPUT_PATH=$data_dir/output_models/task/$version


# 删除之前日志
rm -rf $OUTPUT_PATH/tensorboard_runs

torchrun \
    --nproc_per_node=8 --nnodes=1  \
    --master_port=7898 $CODE_DIR/src/train.py \
    --stage sft \
    --do_train \
    --use_fast_tokenizer \
    --model_name_or_path $MODEL_PATH \
    --dataset_dir $origin_dataset_dir \
    --datasetinfo_dir $datasetinfo_dir \
    --dataset $train_fname \
    --template qwen_alpaca \
    --finetuning_type lora \
    --lora_target q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
    --output_dir $OUTPUT_PATH \
    --overwrite_cache \
    --overwrite_output_dir \
    --warmup_steps 100 \
    --weight_decay 0.1 \
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 2 \
    --ddp_timeout 9000 \
    --learning_rate 1e-4 \
    --lr_scheduler_type cosine \
    --logging_steps 1 \
    --cutoff_len 4096 \
    --save_steps 1000 \
    --plot_loss \
    --num_train_epochs $epoch \
    --bf16 \
    --save_strategy "epoch" \
    --lora_rank 64 \
    2>&1  | tee ${PROJECT_DIR}/data/logs/train.log

