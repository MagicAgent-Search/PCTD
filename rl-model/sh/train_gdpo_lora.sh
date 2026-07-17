set -x
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# 修改成你的项目目录
project_dir=/path/to/task_decomposition/rl-model
# 时间戳，方便区分实验
current_time=$(date +"%Y%m%d_%H%M%S")

# 启动服务
# 默认启动 tool_recall服务
echo "Starting tool_recall_service ..."
# 修改成你的目录
emb_model_path=/path/to/Qwen3-Embedding-4B
tool_api_path==/path/to/data/OursBench/oursBench_tool_api_v7.xlsx
common_service_dir==/path/to/task_decomposition/common/
# 基座模型
MODEL_PATH=/path/to/task_decomposition/sft-model/data/output_models/OursBench/qwen3-8B-sft-v1/checkpoint-184/merged

export TOOL_RECALL_FINAL_TOP_K=10
nohup python3 ${common_service_dir}/tool_recall_service/tool_recall_service_multi_gpu.py --mode server --port 8020 --emb_model_path ${emb_model_path} --tool_api_path ${tool_api_path} --final_top_k ${TOOL_RECALL_FINAL_TOP_K} >  $project_dir/data/logs/tool_recall_service_gdpo.log 2>&1 &
TOOL_PID=$!
# 定义清理函数：杀掉后台 PID 并强制释放 8020 端口
cleanup_tool_recall_service() {
    echo "Cleaning up tool_recall_service (PID: $TOOL_PID, Port: 8020)..."
    # 先尝试优雅退出（触发 atexit handler 发送 __SHUTDOWN__ 给 worker 进程）
    kill -TERM $TOOL_PID 2>/dev/null
    sleep 2
    # 杀进程组：杀死主进程及其所有子进程（GPU worker 进程）
    kill -9 -- -$TOOL_PID 2>/dev/null
    # 双重保险：强制杀掉占用 8020 端口的进程
    fuser -k -9 8020/tcp 2>/dev/null || kill -9 $(lsof -t -i:8020) 2>/dev/null
    # 额外保险：清理可能脱离进程组的孤立 worker 进程
    pkill -9 -f "gpu_worker" 2>/dev/null
    echo "Cleanup tool_recall_service complete."
}

# 是否启动 reward-model服务，不启动就注销
echo "Starting reward_model_service (REWARD_WEIGHT=$REWARD_WEIGHT > 0)..."
# 使用 nohup 并在末尾加 &，使其在后台持续运行，不受主脚本退出影响
nohup python3  ${common_service_dir}/reward_model_service/reward_service_multi_gpu.py --mode server --port 8010  > $project_dir/data/logs/reward_service_gdpo.log 2>&1 &
REWARD_PID1=$!

# 定义清理函数：杀掉后台 PID 并强制释放 8010 端口
cleanup_reward_model_service() {
    echo "Cleaning up reward_service (PID: $REWARD_PID1, Port: 8010)..."
    # 先尝试优雅退出
    kill -TERM $REWARD_PID1 2>/dev/null
    sleep 2
    # 杀进程组：杀死主进程及其所有子进程
    kill -9 -- -$REWARD_PID1 2>/dev/null
    # 双重保险：强制杀掉占用 8010 端口的进程
    fuser -k -9 8010/tcp 2>/dev/null || kill -9 $(lsof -t -i:8010) 2>/dev/null
    echo "Cleanup reward_service complete."
}

# 统一清理函数：所有服务退出时都会被清理
cleanup_all() {
    cleanup_tool_recall_service
    cleanup_reward_model_service
}

# 只注册一次 trap，确保所有服务都能被清理
trap cleanup_all EXIT INT TERM

# task配置
task=<task>
version=<version>

# gdpo（grpo） 配置
export REWARD_WEIGHT=0.2
export TOOL_WEIGHT=0.8
# 根据权重配置设置 LOG_PATH
if [ "$(awk "BEGIN {print ($REWARD_WEIGHT > 0)}")" -eq 1 ] && [ "$(awk "BEGIN {print ($TOOL_WEIGHT > 0)}")" -eq 1 ]; then
    # REWARD_WEIGHT > 0 且 TOOL_WEIGHT > 0
    gdpo_signals='[{name: reward_model_score, weight: '"$REWARD_WEIGHT"'}, {name: tool_recall_score, weight: '"$TOOL_WEIGHT"'}]'
elif [ "$(awk "BEGIN {print ($REWARD_WEIGHT == 0)}")" -eq 1 ]; then
    # REWARD_WEIGHT = 0
    gdpo_signals='[{name: tool_recall_score, weight: '"$TOOL_WEIGHT"'}]'
else
    # TOOL_WEIGHT = 0
    gdpo_signals='[{name: reward_model_score, weight: '"$REWARD_WEIGHT"'}]'
fi

lr=1e-5
lr_warmup_steps_ratio=0.1
lr_scheduler_type=cosine
total_epochs=10
# 反事实工具召回信号
custom_score_path=$project_dir/custom_reward/counterfactual_reward.py
custom_score_name=batch_gdpo_counterfactual_compute_score
reward_manager=batch # naive prime batch
resume_mode=disable # disable
adv_estimator=gdpo
verl_dir=verl-gdpo  # 框架目录
kl_loss_coef=0.001

export TENSORBOARD_DIR=${project_dir}/tensorboard_log/${task}/${version}
export LOG_PATH=${project_dir}/data/logs/train_${task}_${version}.log
echo "Saved log_path=${LOG_PATH}..."

cd $project_dir/$verl_dir
python3 -m  verl.trainer.main_ppo \
    algorithm.adv_estimator=$adv_estimator \
    algorithm.gdpo_signals="$gdpo_signals" \
    data.train_files=${project_dir}/data/origin_data/${task}/${version}/train.parquet \
    data.val_files=${project_dir}/data/origin_data/${task}/${version}/val.parquet \
    data.train_batch_size=128 \
    data.val_batch_size=1024 \
    reward_model.enable_val_tool_recall_acc=True \
    reward_model.val_custom_reward_function.path=$project_dir/custom_reward/my_val_custom_score.py \
    reward_model.val_custom_reward_function.name=compute_val_score \
    reward_model.val_tool_recall_concurrent=8 \
    trainer.test_freq=10 \
    data.max_prompt_length=1024 \
    data.max_response_length=128 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    actor_rollout_ref.model.path=$MODEL_PATH\
    actor_rollout_ref.model.lora_rank=64 \
    actor_rollout_ref.model.lora_alpha=128 \
    actor_rollout_ref.actor.optim.lr=$lr \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=$lr_warmup_steps_ratio \
    actor_rollout_ref.actor.optim.lr_scheduler_type=$lr_scheduler_type\
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.n=8 \
    actor_rollout_ref.rollout.load_format=safetensors \
    actor_rollout_ref.rollout.layered_summon=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=False \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='[console,tensorboard]' \
    trainer.project_name=$task \
    trainer.experiment_name=$version \
    trainer.default_local_dir=$project_dir/checkpoints/${task}/${version} \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=10 \
    trainer.total_epochs=$total_epochs \
    custom_reward_function.path=$custom_score_path\
    custom_reward_function.name=$custom_score_name \
    trainer.resume_mode=$resume_mode \
    reward_model.launch_reward_fn_async=True \
    reward_model.reward_manager=$reward_manager\
    $@  2>&1 | tee ${LOG_PATH}



