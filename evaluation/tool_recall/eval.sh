#!/bin/bash
# ============================================================
# 工具召回评估启动脚本
# 用法: bash eval.sh [data_path]
# ============================================================

set -e

# -------------------- 环境配置 --------------------
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

# 项目根目录
PROJECT_ROOT="/opt/nas/p/decision/docker-env/tl/task_decomposition_exp"
EVAL_DIR="${PROJECT_ROOT}/evaluation/tool_recall"

cd "${EVAL_DIR}"

# -------------------- 服务参数 --------------------
# 工具召回服务端口
PORT=8020

# Embedding 模型路径
# EMB_MODEL_PATH="${EMB_MODEL_PATH:-/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B}"
EMB_MODEL_PATH="${EMB_MODEL_PATH:-/opt/nas/p/decision/docker-env/tanchenxin/toolqp/gte-Qwen2-1.5B-instruct}"
#-/opt/nas/p/liwenyan_Qwen3-Embedding/models/Qwen3-Embedding-4B}"

# EMB_MODEL_PATH="${EMB_MODEL_PATH:-/opt/nas/p/decision/docker-env/tl/rl-agent/common_code/tool_recall_service/model/lwy_20260312_ZH-checkpoint-972}" 

# 工具描述 Excel 路径
# TOOL_API_PATH="${TOOL_API_PATH:-/opt/nas/p/decision/docker-env/tl/task_decomposition_exp/data/ToolRet/test_data/toolret工具定义-code.xlsx}"
# TOOL_API_PATH="${TOOL_API_PATH:-/opt/nas/p/decision/docker-env/tl/task_decomposition_exp/data/OursBench/oursBench_tool_api_v7.xlsx}"

EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-/opt/nas/p/decision/docker-env/tl/task_decomposition_exp/data/ToolRet/tools/tool_emb/toolret-alltool-document-gte}"  # 预计算 embedding 缓存目录


# 日志路径
mkdir -p "${PROJECT_ROOT}/data/logs"

# -------------------- 评估参数 --------------------
DATA_PATH="${1:-/opt/nas/p/decision/docker-env/tl/task_decomposition_exp/data/ToolRet/ours_data/tool_iterations_16k_analysis_v2.json}"
PLAN_FIELD="${PLAN_FIELD:-recall_query,gt-plan}"
TOOLS_FIELD="${TOOLS_FIELD:-gt-tools}"
TOP_K="${TOP_K:-10}"
FINAL_TOP_K="${FINAL_TOP_K:-10}"
NUM_CONCURRENT="${NUM_CONCURRENT:-8}"
# OUTPUT_PATH="${OUTPUT_PATH:-${PROJECT_ROOT}/evaluation/tool_recall/OursBench}"
OUTPUT_FILENAME="${OUTPUT_FILENAME:-recallquery_tool_recall_score.xlsx}"

RERANK="${RERANK:-}"  # 传 "1" 启用 rerank
KEEP_SERVICE="${KEEP_SERVICE:-}"  # 传 "1" 保留服务不杀掉
MODEL_BACKEND="${MODEL_BACKEND:-transformers}"  # 模型后端: transformers(Qwen系列) 或 sentence_transformers(BGE系列)
SERVICE_SCRIPT="${SERVICE_SCRIPT:-}"  # 工具召回服务脚本路径，默认使用V1；使用sentence_transformers时需指定V2路径

# -------------------- 启动评估 --------------------
echo "============================================"
echo "  工具召回评估"
echo "============================================"
echo "数据文件:      ${DATA_PATH}"
echo "Plan 字段:     ${PLAN_FIELD}"
echo "Tools 字段:    ${TOOLS_FIELD}"
echo "评估 Top-K:    ${TOP_K}"
echo "召回 Top-K:    ${FINAL_TOP_K}"
echo "并发数:        ${NUM_CONCURRENT}"
echo "服务端口:      ${PORT}"
echo "Embedding模型: ${EMB_MODEL_PATH}"
echo "工具描述文件:  ${TOOL_API_PATH}"
echo "Rerank:        ${RERANK:-否}"
echo "模型后端:      ${MODEL_BACKEND:-transformers}"
echo "Embed缓存:     ${EMBED_CACHE_DIR:-否}"
echo "============================================"
echo ""

python eval_tool_recall.py \
    --data_path "${DATA_PATH}" \
    --plan_field "${PLAN_FIELD}" \
    --tools_field "${TOOLS_FIELD}" \
    --top_k "${TOP_K}" \
    --final_top_k "${FINAL_TOP_K}" \
    --num_concurrent "${NUM_CONCURRENT}" \
    --port "${PORT}" \
    --emb_model_path "${EMB_MODEL_PATH}" \
    --tool_api_path "${TOOL_API_PATH}" \
    --output_filename "${OUTPUT_FILENAME}" \
    ${OUTPUT_PATH:+--output_path "${OUTPUT_PATH}"} \
    ${RERANK:+--rerank} \
    ${KEEP_SERVICE:+--keep_service} \
    ${EMBED_CACHE_DIR:+--embed_cache_dir "${EMBED_CACHE_DIR}"} \
    --model_backend "${MODEL_BACKEND}" \
    ${SERVICE_SCRIPT:+--service_script "${SERVICE_SCRIPT}"}

