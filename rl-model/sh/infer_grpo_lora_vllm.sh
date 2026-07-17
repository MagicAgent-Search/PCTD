#!/bin/bash
export NCCL_SOCKET_IFNAME=$NCCL_SOCKET_IFNAME
export NCCL_IB_DISABLE=$NCCL_IB_DISABLE
export NCCL_IB_TIMEOUT=22
export NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX
export NCCL_IB_TC=160
export NCCL_NET_GDR_LEVEL=2
export NCCL_IB_HCA=$NCCL_IB_HCA  # 如使用 InfiniBand 需配置，以太网环境可注释
export NCCL_ALGO=Ring

# ==========================================
# GPU 空闲检测
# ==========================================
# 显存使用率阈值（%），低于此值认为是空闲的
THRESHOLD_MEMORY=50
# GPU 计算利用率阈值（%），低于此值认为是空闲的
THRESHOLD_UTIL=30

get_free_gpus() {
    # 获取所有GPU的索引、显存使用率、计算利用率
    # 输出格式: index, memory_used(MiB), memory_total(MiB), gpu_util(%)
    local free_gpus=()
    while IFS=',' read -r index mem_used mem_total util; do
        # 去除空格
        index=$(echo $index | tr -d ' ')
        mem_used=$(echo $mem_used | tr -d ' ')
        mem_total=$(echo $mem_total | tr -d ' ')
        util=$(echo $util | tr -d ' %')
        # 计算显存使用率百分比
        mem=$(awk "BEGIN {printf \"%.0f\", $mem_used/$mem_total*100}")
        echo "[GPU $index] 显存使用率: ${mem}% | 计算利用率: ${util}%" >&2
        if [ "$mem" -lt "$THRESHOLD_MEMORY" ] && [ "$util" -lt "$THRESHOLD_UTIL" ]; then
            free_gpus+=($index)
        fi
    done < <(nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits)
    echo "${free_gpus[@]}"
}

# 检测空闲GPU
echo "========== GPU 空闲检测 =========="
free_gpus=($(get_free_gpus))
num_free_gpus=${#free_gpus[@]}

if [ $num_free_gpus -eq 0 ]; then
    echo "[ERROR] 没有可用的空闲GPU，程序退出"
    exit 1
fi

echo "检测到 $num_free_gpus 张空闲GPU: ${free_gpus[*]}"
echo "=================================="

# ==========================================
# 任务配置（环境变量可覆盖）
# ==========================================
TASK=<TASK>
VERSION=<VERSION>
SAVED_MODEL_STEP=global_step_170  # best step 
TEST_FNAME=<test>.json
OUT_FNAME=<test>_step170.json

# 项目目录
PROJECT_DIR=<your_own_path>/task_decomposition/rl-model

# 代码目录
SRC_DIR=${PROJECT_DIR}/src
# 数据目录，包含数据和模型
DATA_DIR=${PROJECT_DIR}/data
# 测试集目录
test_data_inputdir=${DATA_DIR}/origin_data/${TASK}/${VERSION}
# 测试结果输出目录
test_data_outputdir=${DATA_DIR}/eval_results/${TASK}/${VERSION}
# 基座模型目录
pretrained_model_path=<your_own_path>/task_decomposition/sft-model/data/output_models/OursBench/qwen3-8B-sft-v1/checkpoint-184/merged
# 微调模型目录
lora_model_path=${PROJECT_DIR}/checkpoints/${TASK}/${VERSION}/${SAVED_MODEL_STEP}/actor/lora_adapter
# 临时目录，测试集拆分用于跑多卡
temp_folder=${test_data_outputdir}/tmp_folder


mkdir -p ${test_data_outputdir}
mkdir -p ${temp_folder}

# LoRA 合并（提前完成，避免多卡竞争）
echo "========== LoRA 合并 =========="
python ${SRC_DIR}/merge.py \
    --pretrained_model_path ${pretrained_model_path} \
    --lora_model_path ${lora_model_path}
echo "=================================="

# 合并后的模型路径
merged_model_path=${lora_model_path}/merged


# 使用检测到的空闲GPU数量来拆分数据
num_gpus=$num_free_gpus
echo "使用 $num_gpus 张GPU进行推理..."

python ${SRC_DIR}/split_file.py ${test_data_inputdir}/${TEST_FNAME} ${num_gpus} ${temp_folder}/

for index in "${!free_gpus[@]}";
do
   gpu_id=${free_gpus[$index]}
   CUDA_VISIBLE_DEVICES=$gpu_id \
   python ${SRC_DIR}/infer_vllm.py \
      --test_data_path ${temp_folder}/test_$index.json \
      --test_data_outpath ${temp_folder}/out_data$index \
      --model_path ${merged_model_path} \
      --max_length 2048 & \
      2>&1  | tee $PROJECT_DIR/data/logs/infer.log
done
wait
echo 'finished!'

python ${SRC_DIR}/combine_file.py ${test_data_outputdir}/${OUT_FNAME} ${num_gpus} ${temp_folder}
rm ${temp_folder} -rf
