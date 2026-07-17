#!/bin/bash
# ==========================================
# 离线生成工具知识库 Embedding
#
# 单GPU:
#   GPU_ID=5 bash gen_embedding.sh
#
# 多GPU并行:
#   NUM_GPUS=4 bash gen_embedding.sh
#   或
#   GPU_IDS=0,1,2,3 bash gen_embedding.sh
#
# 多GPU + fp16 + 大batch:
#   NUM_GPUS=4 FP16=1 BATCH_SIZE=32 bash gen_embedding.sh
# ==========================================

set -e

# ---- 基础配置 ----
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_SCRIPT="generate_embeddings.py"

# Embedding 模型路径
EMB_MODEL_PATH="${EMB_MODEL_PATH:-/path/to/embedding_path}"
TOOL_API_PATH="${TOOL_API_PATH:-/path/to/tools.xlsx}"
OUTPUT_DIR="${OUTPUT_DIR:-/path/to/tool_emb}"

# GPU 配置
#   单GPU: GPU_ID=5
#   多GPU: NUM_GPUS=4  或  GPU_IDS=0,1,2,3
GPU_ID="${GPU_ID:-}"
NUM_GPUS="${NUM_GPUS:-0}"
GPU_IDS="${GPU_IDS:-}"

# 性能参数
BATCH_SIZE="${BATCH_SIZE:-32}"
FP16="${FP16:-}"

# ---- 切换到脚本目录 ----
cd "${SCRIPT_DIR}"

# ---- 构建命令行参数 ----
CMD_ARGS=(
    --emb_model_path "${EMB_MODEL_PATH}"
    --tool_api_path "${TOOL_API_PATH}"
    --output_dir "${OUTPUT_DIR}"
    --batch_size "${BATCH_SIZE}"
)

# 多GPU 优先于 单GPU
if [ -n "${GPU_IDS}" ]; then
    CMD_ARGS+=(--gpu_ids "${GPU_IDS}")
    echo "模式: 多GPU并行 (指定GPU: ${GPU_IDS})"
elif [ -n "${NUM_GPUS}" ] && [ "${NUM_GPUS}" != "1" ]; then
    CMD_ARGS+=(--num_gpus "${NUM_GPUS}")
    echo "模式: 多GPU并行 (自动检测 ${NUM_GPUS} 张空闲GPU)"
else
    CMD_ARGS+=(--gpu_id "${GPU_ID}")
    echo "模式: 单GPU (GPU ${GPU_ID})"
fi

if [ -n "${FP16}" ] && [ "${FP16}" != "0" ]; then
    CMD_ARGS+=(--fp16)
    echo "FP16  : 启用"
else
    echo "FP16  : 关闭"
fi

echo "Batch : ${BATCH_SIZE}"
echo "Output: ${OUTPUT_DIR}"
echo "Model : ${EMB_MODEL_PATH}"
echo "Tool  : ${TOOL_API_PATH}"
echo "=========================================="

python3 "${SERVICE_SCRIPT}" "${CMD_ARGS[@]}"
