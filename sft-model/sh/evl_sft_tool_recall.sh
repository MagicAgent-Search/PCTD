#!/bin/bash
# ============================================================
# 工具召回评估启动脚本
# 用法: bash evl_sft_tool_recall.sh
# ============================================================

set -e

# -------------------- 环境配置 --------------------
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5,6,7"

# 项目根目录
PROJECT_ROOT=/path/to/task_decomposition
EVAL_DIR=${PROJECT_ROOT}/evaluation/tool_recall
SFT_DATA_DIR=${PROJECT_ROOT}/sft-model/data

cd "${SFT_DATA_DIR}"

# -------------------- 数据合并配置 --------------------
TASK="${TASK:-}"
VERSION="${VERSION:-}"
TEST_FNAME="${TEST_FNAME:-test}"

ORIGIN_DATA=${SFT_DATA_DIR}/origin_data/${TASK}/${VERSION}/${TEST_FNAME}.json
ALPACA_DATA=${SFT_DATA_DIR}/eval_results/${TASK}/${VERSION}/${TEST_FNAME}_alpaca.json
MERGED_DATA_DIR=${SFT_DATA_DIR}/eval_results/${TASK}/${VERSION}
MERGED_DATA=${MERGED_DATA_DIR}/${TEST_FNAME}_tool_recall.json

# -------------------- 合并数据集 --------------------
echo "============================================"
echo "  合并数据集"
echo "============================================"
echo "Origin:  ${ORIGIN_DATA}"
echo "Alpaca:  ${ALPACA_DATA}"
echo "Merged:  ${MERGED_DATA}"

mkdir -p "${MERGED_DATA_DIR}"

python -c "
import json

with open('${ORIGIN_DATA}', 'r', encoding='utf-8') as f:
    origin = json.load(f)
with open('${ALPACA_DATA}', 'r', encoding='utf-8') as f:
    alpaca = json.load(f)

assert len(origin) == len(alpaca), f'Length mismatch: {len(origin)} vs {len(alpaca)}'

for i, (o, a) in enumerate(zip(origin, alpaca)):
    assert o['id'] == alpaca[i].get('id', o['id']), f'ID mismatch at index {i}'
    o['pred_plan'] = a['pred_plan']

with open('${MERGED_DATA}', 'w', encoding='utf-8') as f:
    json.dump(origin, f, ensure_ascii=False, indent=2)

print(f'Merged {len(origin)} items -> ${MERGED_DATA}')
"

echo ""

# -------------------- 切换回评估目录 --------------------
cd "${EVAL_DIR}"

# -------------------- 服务参数 --------------------
# 工具召回服务端口
PORT=8020
EMB_MODEL_PATH="${EMB_MODEL_PATH:-/path/to/Qwen3-Embedding-4B}"
# 工具m目录
TOOL_API_PATH="${TOOL_API_PATH:-/path/to/task_decomposition/data/OursBench/oursBench_tool_api_v7.xlsx}"
# 或者使用预存储的embedding
EMBED_CACHE_DIR="${EMBED_CACHE_DIR:-/path/to/embd_path}"  # 预计算 embedding 缓存目录


# 日志路径
mkdir -p "${PROJECT_ROOT}/data/logs"
# -------------------- 评估参数 --------------------
DATA_PATH=${MERGED_DATA}
PLAN_FIELD=${PLAN_FIELD:-recall_query,pred_plan}
TOOLS_FIELD=${TOOLS_FIELD:-gt-tools}
TOP_K=${TOP_K:-10}
FINAL_TOP_K=${FINAL_TOP_K:-10}
NUM_CONCURRENT=${NUM_CONCURRENT:-4}
OUTPUT_FILENAME=${OUTPUT_FILENAME:-xxxxx.xlsx}

RERANK=${RERANK:-}     # 传 "1" 启用 rerank
KEEP_SERVICE=${KEEP_SERVICE:-1}  # 传 "1" 保留服务不杀掉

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

