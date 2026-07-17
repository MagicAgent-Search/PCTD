"""
接口	                                      用途	                       一次 GPU 调用处理
POST /v1/reward/score	                单样本，1 个 response	              1 条
POST /v1/reward/batch_score 	        批量，1 个 response/样本	          N 条
POST /v1/reward/score_plans	            单样本，多个 plan 比较	               M 条 (M plans)
POST /v1/reward/batch_score_plans	    批量，多 plan	                      N×M 条 (合并为 1 次)

"""
import sys
import torch
import argparse
import queue
from flask import Flask, request, jsonify
from inference import RewardModel
from api_schemas import (
    ScoreRequest, ScoreResponse,
    BatchScoreRequest, BatchScoreResponse,
    PlanScoreRequest, PlanScoreResponse,
    BatchPlanScoreRequest, BatchPlanScoreResponse,
)
from config import FINAL_MODEL_SAVE_DIR, PRETRAINED_MODEL_PATH, MAX_SEQ_LENGTH
from config import MODEL_VERSION, __version__ as PACKAGE_VERSION
from typing import List, Dict
from model import load_reward_model_for_inference
import pynvml


# ==========================================
# 0. GPU 空闲检测
# ==========================================

def get_free_gpus(threshold_memory=80, threshold_util=30):
    """获取空闲GPU列表

    Args:
        threshold_memory: 显存使用率阈值（%），低于此值认为是空闲的
        threshold_util: GPU 计算利用率阈值（%），低于此值认为是空闲的

    Returns:
        List[int]: 空闲的GPU索引列表
    """
    try:
        pynvml.nvmlInit()
        free_gpus = []
        for i in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            memory_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(handle)

            memory_used_percent = memory_info.used / memory_info.total * 100
            gpu_util = utilization.gpu

            print(f"[GPU {i}] 显存使用率: {memory_used_percent:.1f}% | 计算利用率: {gpu_util}%")

            if memory_used_percent < threshold_memory and gpu_util < threshold_util:
                free_gpus.append(i)

        pynvml.nvmlShutdown()
        return free_gpus
    except Exception as e:
        print(f"[WARNING] pynvml 检测失败: {e}，回退到 torch.cuda.device_count()")
        return list(range(torch.cuda.device_count()))


app = Flask(__name__)

# ======================
# 分块处理配置
# ======================
MAX_BATCH_ITEMS = 64  # 每次最多处理的items数量，防止内存溢出


@app.route("/v1/reward/score", methods=["POST"])
def score():
    req_data = request.get_json()
    req = ScoreRequest(**req_data)

    # 阻塞等待获取一个空闲的 GPU
    device = free_devices.get()
    try:
        rm = models_pool[device]
        score_val = rm.score(
            query=req.query,
            response=req.response,
            history=[t.dict() for t in (req.history or [])],
        )
    finally:
        # 无论成功或异常，必须将设备放回队列供其他请求使用
        free_devices.put(device)

    resp = ScoreResponse(
        reward_score=score_val,
        model_version=MODEL_VERSION,
    )
    return jsonify(resp.dict())


@app.route("/v1/reward/batch_score", methods=["POST"])
def batch_score():
    req_data = request.get_json()
    req = BatchScoreRequest(**req_data)

    items = [
        {
            "query": it.query,
            "response": it.response,
            "history": [t.dict() for t in (it.history or [])],
        }
        for it in req.items
    ]

    device = free_devices.get()
    try:
        rm = models_pool[device]
        scores = rm.batch_score(items)
    finally:
        free_devices.put(device)

    resp = BatchScoreResponse(
        reward_scores=scores,
        model_version=MODEL_VERSION,
    )
    return jsonify(resp.dict())


def _convert_history_for_rm(history_raw: List) -> List[Dict]:
    """将 history 从 [{role, content}, ...] 格式转换为 [{query, assistant, best_response}, ...]"""
    history_turns: List[Dict] = []
    i = 0
    while i < len(history_raw):
        turn_user = history_raw[i]
        # 支持 dict 和 Pydantic model 两种访问方式
        role = turn_user.get("role") if isinstance(turn_user, dict) else getattr(turn_user, "role", None)
        content = turn_user.get("content") if isinstance(turn_user, dict) else getattr(turn_user, "content", None)
        if role != "user":
            i += 1
            continue
        user_content = (content or "").strip()
        assistant_content = ""
        if i + 1 < len(history_raw):
            turn_assistant = history_raw[i + 1]
            assistant_role = turn_assistant.get("role") if isinstance(turn_assistant, dict) else getattr(turn_assistant, "role", None)
            assistant_content_raw = turn_assistant.get("content") if isinstance(turn_assistant, dict) else getattr(turn_assistant, "content", None)
            if assistant_role == "assistant":
                assistant_content = (assistant_content_raw or "").strip()
                i += 2
            else:
                i += 1
        else:
            i += 1
        history_turns.append({
            "query": user_content,
            "assistant": assistant_content,
            "best_response": "",
        })
    return history_turns


@app.route("/v1/reward/score_plans", methods=["POST"])
def score_plans():
    req_data = request.get_json()

    # # DEBUG: 打印收到的 payload
    # print(f"[DEBUG score_plans] req_data: {req_data}")
    # print(f"[DEBUG score_plans] plan: {req_data.get('plan')}")
    # print(f"[DEBUG score_plans] plan types: {[type(p) for p in req_data.get('plan', [])]}")

    # 手动解析，手动验证，绕过 Pydantic 严格验证问题
    query = req_data.get("query", "")
    plan = req_data.get("plan", [])
    history_raw = req_data.get("history", [])

    # 验证 plan 是字符串列表
    if not isinstance(plan, list):
        return jsonify({"error": f"plan must be list, got {type(plan)}"}), 400
    for i, p in enumerate(plan):
        if not isinstance(p, str):
            return jsonify({"error": f"plan[{i}] must be str, got {type(p)}, value={repr(p)[:200]}"}), 400

    history_turns = _convert_history_for_rm(history_raw)

    items = [
        {
            "query": query,
            "response": p,
            "history": history_turns,
        }
        for p in plan
    ]

    device = free_devices.get()
    try:
        rm = models_pool[device]
        scores = rm.batch_score(items)
    finally:
        free_devices.put(device)

    resp = PlanScoreResponse(
        query=query,
        history=history_raw,
        plan=plan,
        scores=scores,
        model_version=MODEL_VERSION,
    )
    return jsonify(resp.dict())


@app.route("/v1/reward/batch_score_plans", methods=["POST"])
def batch_score_plans():
    """批量版本的 score_plans 接口。

    输入: items = [{query, history, plan: [str1, str2]}, ...]
    处理: 所有样本的所有 plan 合并为一个 batch，分块 GPU 调用（防止内存溢出）
    输出: {scores: [[s0, s1], [s0, s1], ...], model_version}
          其中每个子列表是该样本每个 plan 的原始分数（不含 sigmoid）
    """
    req_data = request.get_json()
    items_data = req_data.get("items", [])

    # ========== DEBUG 日志 ==========
    num_gpus_available = torch.cuda.device_count()
    print(f"[DEBUG batch_score_plans] 调用到达 | items数量: {len(items_data)} | 可用GPU数: {num_gpus_available}")
    print(f"[DEBUG batch_score_plans] 当前队列中的空闲GPU数: {free_devices.qsize()}")
    # =================================

    if not items_data:
        return jsonify({"scores": [], "model_version": MODEL_VERSION})

    # 构建 interleaved 数据结构
    max_plans = 0
    for item in items_data:
        plan = item.get("plan", [])
        if len(plan) > max_plans:
            max_plans = len(plan)

    history_cache = {}
    all_items = []  # interleaved 顺序
    sample_plan_counts = []

    for item in items_data:
        query = item.get("query", "")
        plan = item.get("plan", [])
        hist = item.get("history", [])
        key = id(hist)
        if key not in history_cache:
            history_cache[key] = _convert_history_for_rm(hist)
        history_turns = history_cache[key]
        num_plans = len(plan)
        sample_plan_counts.append(num_plans)

        for p in plan:
            all_items.append({
                "query": query,
                "response": p,
                "history": history_turns,
            })

    # ========== DEBUG 日志 ==========
    total_items_count = len(all_items)
    num_chunks = (total_items_count + MAX_BATCH_ITEMS - 1) // MAX_BATCH_ITEMS
    print(f"[DEBUG batch_score_plans] 总plan项数: {total_items_count} | 分块数: {num_chunks} | 每块大小: {MAX_BATCH_ITEMS}")
    # =================================

    # 分块处理，防止内存溢出
    all_scores = []
    device = free_devices.get()
    # ========== DEBUG 日志 ==========
    print(f"[DEBUG batch_score_plans] ★ 实际使用的GPU: {device} (只用了1个GPU处理所有 {total_items_count} 条)")
    # =================================
    try:
        rm = models_pool[device]
        for i in range(0, len(all_items), MAX_BATCH_ITEMS):
            chunk = all_items[i:i + MAX_BATCH_ITEMS]
            print(f"[DEBUG batch_score_plans]   正在GPU {device} 上处理 chunk {i//MAX_BATCH_ITEMS + 1}/{num_chunks}, 大小: {len(chunk)}")
            chunk_scores = rm.batch_score(chunk)
            all_scores.extend(chunk_scores)
    finally:
        free_devices.put(device)

    # 按样本重组 scores
    sample_scores = []
    idx = 0
    for num_plans in sample_plan_counts:
        sample_scores.append([float(all_scores[idx + j]) for j in range(num_plans)])
        idx += num_plans

    resp = BatchPlanScoreResponse(
        scores=sample_scores,
        model_version=MODEL_VERSION,
    )
    return jsonify(resp.dict())


if __name__ == "__main__":
    # 开启多线程模式以支持并发请求处理
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='local')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--model_path', type=str)
    args = parser.parse_args()


    # ======================
    # 多卡模型池初始化
    # ======================
    free_gpus = get_free_gpus()
    num_gpus = len(free_gpus)
    if num_gpus == 0:
        print("[ERROR] 没有可用的空闲GPU，程序退出")
        sys.exit(1)
    devices = [f"cuda:{i}" for i in free_gpus]
    print(f"检测到 {num_gpus} 张空闲GPU: {free_gpus}，开始加载模型...")

    # 使用线程安全的队列来管理空闲的设备 ID
    free_devices = queue.Queue()
    models_pool = {}

    print(f"Initializing models on {num_gpus} devices: {devices}")
    for device in devices:
        if args.model_path:
            model_path = args.model_path
        else:
            model_path = FINAL_MODEL_SAVE_DIR
        print(f"Initializing {model_path} model on  device: {device}")
        tokenizer, model = load_reward_model_for_inference(
            model_path,
            PRETRAINED_MODEL_PATH,
            MAX_SEQ_LENGTH,
            device
        )
        models_pool[device] = RewardModel(tokenizer, model, device)
        free_devices.put(device)  # 将初始化好的设备放入空闲队列
    print("All models loaded successfully.")

    app.run(host="0.0.0.0", port=args.port, debug=False)
