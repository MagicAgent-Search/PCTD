#!/bin/bash
# ==========================================
# Tool Recall Service 启动脚本
# ==========================================

set -e

# ---- 基础配置 ----
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SERVICE_SCRIPT="tool_recall_service_multi_gpu.py"

# ---- 可修改参数 ----
PORT="${PORT:-8020}"
MODE="${MODE:-server}"
GPU_ID="${GPU_ID:-1}"
FINAL_TOP_K="${FINAL_TOP_K:-10}"
NUM_WORKERS="${NUM_WORKERS:-1}"

# Embedding 模型路径
EMB_MODEL_PATH="${EMB_MODEL_PATH:-/path/to/Qwen3-Embedding-4B}"

# 工具API Excel路径
TOOL_API_PATH="${TOOL_API_PATH:-/path/totools.xlsx}"

# Rerank 模型（默认不启用）
RERANK_FLAG=""
RERANK_MODEL_PATH="${RERANK_MODEL_PATH:-}"

# Embedding 缓存目录（指定后跳过在线生成 embedding）
EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-}"

# ---- 解析额外参数 ----
EXTRA_ARGS=""
if [ -n "${RERANK_MODEL_PATH}" ]; then
    RERANK_FLAG="--rerank"
    EXTRA_ARGS="--rerank_model_path ${RERANK_MODEL_PATH}"
fi
if [ -n "${EMBED_CACHE_DIR}" ]; then
    EXTRA_ARGS="${EXTRA_ARGS} --embed_cache_dir ${EMBED_CACHE_DIR}"
fi

# ---- 切换到脚本目录 ----
cd "${SCRIPT_DIR}"

echo "=========================================="
echo "启动 Tool Recall Service"
echo "=========================================="
echo "工作目录  : ${SCRIPT_DIR}"
echo "服务脚本  : ${SERVICE_SCRIPT}"
echo "模式      : ${MODE}"
echo "端口      : ${PORT}"
echo "GPU ID    : ${GPU_ID}"
echo "Top-K     : ${FINAL_TOP_K}"
echo "Worker数  : ${NUM_WORKERS} (0=自动检测空闲GPU)"
echo "Embedding : ${EMB_MODEL_PATH}"
echo "工具API   : ${TOOL_API_PATH}"
if [ -n "${RERANK_FLAG}" ]; then
    echo "Rerank    : 启用 (${RERANK_MODEL_PATH})"
else
    echo "Rerank    : 关闭"
fi
if [ -n "${EMBED_CACHE_DIR}" ]; then
    echo "Embed缓存 : ${EMBED_CACHE_DIR}"
fi
echo "=========================================="

python3 "${SERVICE_SCRIPT}" \
    --mode "${MODE}" \
    --port "${PORT}" \
    --gpu_id "${GPU_ID}" \
    --final_top_k "${FINAL_TOP_K}" \
    --num_workers "${NUM_WORKERS}" \
    --emb_model_path "${EMB_MODEL_PATH}" \
    --tool_api_path "${TOOL_API_PATH}" \
    ${RERANK_FLAG} \
    ${EXTRA_ARGS}
