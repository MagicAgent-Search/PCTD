#!/bin/bash
# ============================================================
# 工具召回评估启动脚本
# 用法: bash evl_sft_tool_recall.sh
# ============================================================

set -e

# -------------------- 环境配置 --------------------
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

# 项目根目录, 替换
PROJECT_ROOT=/path/to//task_decomposition_exp
EVAL_DIR="${PROJECT_ROOT}/evaluation/tool_recall"


# -------------------- 数据配置 --------------------
TASK=<task>
VERSION=<version>
TEST_FNAME="${PROJECT_ROOT}/rl-model/data/eval_results/${TASK}/${VERSION}/test_out_step140.json"

cd "${EVAL_DIR}"
# -------------------- 服务参数 --------------------
# 工具召回服务端口
PORT=8020
# Embedding 模型路径
# EMB_MODEL_PATH="${EMB_MODEL_PATH:-/opt/nas/p/decision/docker-env/tl/rl-agent/common_code/tool_recall_service/model/lwy_20260312_ZH-checkpoint-972}" 
EMB_MODEL_PATH="${EMB_MODEL_PATH:-/path/to/Qwen3-Embedding-4B}"
# 工具描述 Excel 路径
TOOL_API_PATH="${TOOL_API_PATH:-/path/to/data/OursBench/oursBench_tool_api_v7.xlsx}"
# 或者使用预存储的embedding
EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-/path/to/embd_path}"  # 预计算 embedding 缓存目录

# 日志路径
mkdir -p "${PROJECT_ROOT}/data/logs"
# -------------------- 评估参数 --------------------
DATA_PATH="${TEST_FNAME}"
PLAN_FIELD="${PLAN_FIELD:-predict,gt-plan}"
TOOLS_FIELD="${TOOLS_FIELD:-gt-tools}"
TOP_K="${TOP_K:-10}"
FINAL_TOP_K="${FINAL_TOP_K:-10}"
NUM_CONCURRENT="${NUM_CONCURRENT:-8}"
# OUTPUT_PATH="${OUTPUT_PATH:-}"
OUTPUT_FILENAME="${OUTPUT_FILENAME:-rl_fintune_tool_recall_score.xlsx}"

RERANK="${RERANK:-}"          # 传 "1" 启用 rerank
KEEP_SERVICE="${KEEP_SERVICE:-}"  # 传 "1" 保留服务不杀掉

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
echo "保留服务:      ${KEEP_SERVICE:-否}"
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
    ${EMBED_CACHE_DIR:+--embed_cache_dir "${EMBED_CACHE_DIR}"}

