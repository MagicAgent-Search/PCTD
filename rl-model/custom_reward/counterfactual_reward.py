import json
import os
import sys
import torch
import requests
import time
import numpy as np
import math
from typing import List, Dict, Any, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

from preference_reward import batch_compute_reward_score

# 在函数外部创建一个全局 Session，复用底层 TCP 连接
session = requests.Session()
# 1. 将原来的异步函数重命名为内部函数（加下划线前缀）

# ==================== Batch GDPO Compute Score (反事实版本) ====================

def _extract_gold_tools(extra_info):
    """从 extra_info 中提取 gold 工具列表（去重 + 过滤 not_supported）"""
    if extra_info is None:
        return []
    tool_str = extra_info.get("tool", "")
    if not tool_str:
        return []
    raw = tool_str.split("<br>") if "<br>" in tool_str else [tool_str]
    seen, gold = set(), []
    for t in raw:
        t = t.strip()
        if t and t != "not_supported" and t not in seen:
            seen.add(t)
            gold.append(t)
    return gold


def batch_get_tool_recall_from_service(
    items,
    final_top_k=None,
    num_concurrent: int = 8,
) -> List[List[str]]:
    """
    并发调用 tool_recall 批量API

    Args:
        items:
        num_concurrent: 并发数

    Returns:
        List[List[str]]: 每条文本召回的工具列表
    """
    if final_top_k is None:
        final_top_k = int(os.getenv('TOOL_RECALL_TOP_K', '10'))

    # 安全处理 items，避免 numpy 数组的布尔判断歧义
    if items is None:
        items = []
    elif not isinstance(items, (list, tuple)):
        # 可能是 numpy 数组，转换为列表
        items = list(items)

    n = len(items)
    if n == 0:
        return []

    # 构建批量请求 items
    batch_items = []
    for it in items:
        # 处理可能的 numpy 字符串类型
        if isinstance(it, (str, bytes)):
            text = str(it)
        elif isinstance(it, dict):
            text = str(it.get("text", ""))
        else:
            text = str(it)
        batch_items.append({"solution_str": text, "final_top_k": final_top_k})

    # 分块并发调用
    chunk_size = max(1, (n + num_concurrent - 1) // num_concurrent)
    chunks = [batch_items[i:i+chunk_size] for i in range(0, n, chunk_size)]

    session = requests.Session()
    headers = {"Content-Type": "application/json"}
    # ============== 服务配置 ==============
    TOOL_RECALL_URL = os.getenv("TOOL_RECALL_URL", "http://localhost:8020/v1/tool_call/batch_predict")
    TOOL_RECALL_TIMEOUT = int(os.getenv("TOOL_RECALL_TIMEOUT", "300"))
    print(TOOL_RECALL_URL)
    def _call_chunk(chunk: List[Dict], idx: int) -> tuple:
        try:
            resp = session.post(
                TOOL_RECALL_URL,
                json={"items": chunk},
                headers=headers,
                timeout=TOOL_RECALL_TIMEOUT
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return idx, results
        except Exception as e:
            print(f"[batch_get_tool_recall] Error: {e}")
            return idx, [[] for _ in chunk]

    chunk_results = [None] * len(chunks)
    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = {
            executor.submit(_call_chunk, chunk, idx): idx
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            idx, results = future.result()
            chunk_results[idx] = results

    # 合并结果
    final_results = []
    for chunk in chunk_results:
        final_results.extend(chunk)
    return final_results


def _compute_mrr(recalled_tools, gold_tools, k=10):
    """
    计算 MRR@K: 对每个 gold tool，看是否在 recalled_tools 中，
    如果在则得分 = 1/(rank+1)，否则 0，最终取平均。
    """
    if not gold_tools or not recalled_tools:
        return 0.0
    recalled_k = recalled_tools[:k]
    scores = []
    for gt in gold_tools:
        if gt in recalled_k:
            rank = recalled_k.index(gt)
            scores.append(1.0 / (rank + 1))
        else:
            scores.append(0.0)
    return float(np.mean(scores)) if scores else 0.0


def calc_ndcg(retrieved_list: list, true_tools: list, k: int) -> float:
    """
    计算 NDCG@k（工具召回场景，二值相关：命中=1，未命中=0）

    Args:
        retrieved_list: 召回的工具有序列表
        true_tools: 标注的工具集合（无序）
        k: 评估 top-k

    Returns:
        NDCG@k 值，范围 [0, 1]
    """
    if not true_tools or not retrieved_list or k <= 0:
        return 1.0 if not true_tools else 0.0

    true_set = set(true_tools)
    retrieved_k = retrieved_list[:k]

    # DCG@k: 每个命中位置的增益为 1 / log2(rank+1)
    dcg = 0.0
    for i, tool in enumerate(retrieved_k):
        if tool in true_set:
            dcg += 1.0 / np.log2(i + 2)  # rank 从 1 开始，即 i+2

    # IDCG@k: 理想情况下所有 true_tools 排在 top 位置
    ideal_hits = min(k, len(true_tools))
    idcg = 0.0
    for i in range(ideal_hits):
        idcg += 1.0 / np.log2(i + 2)

    if idcg == 0.0:
        return 1.0

    return dcg / idcg


def _compute_counterfactual_reward(solution_recall_tool, raw_recall_tool, gold_tool, k=10, index=0):
    """
    计算反事实奖励（Counterfactual Reward）。

    通过对比"分解后子任务工具召回"与"原始query工具召回"的差异，
    衡量任务分解对工具召回质量的提升程度。奖励由两部分组成：

    1. **NDCG 正增益 (r_cf_plus)**：
       分解后的 NDCG@k 减去原始 query 的 NDCG@k，
       正值表示分解后工具排序质量提升。

    2. **完整覆盖增益 (r_full)**：
       检查 gold 工具集是否被召回列表完整包含。
       分解后完整覆盖得 1.0，原始 query 完整覆盖得 1.0，
       两者之差表示分解带来的覆盖率提升。

    最终反事实奖励 = 0.5 * NDCG增益 + 0.5 * 覆盖增益，范围 [-1, 1]。

    Args:
        solution_recall_tool: List[str] - 分解后子任务的工具召回列表
        raw_recall_tool: List[str] - 原始 query 的工具召回列表
        gold_tool: List[str] - 标注的工具列表
        k: int - top-k 评估截断值，默认 10

    Returns:
        float: 反事实奖励值，范围 [-1, 1]
    """
    ndcg_sol = calc_ndcg(solution_recall_tool, gold_tool, k)

    # 原始 query 的 NDCG@k
    ndcg_raw = calc_ndcg(raw_recall_tool, gold_tool, k)
    # 反事实 NDCG 正增益
    r_cf_plus = max(0.0, ndcg_sol - ndcg_raw)# max(0.0, ndcg_sol - ndcg_raw)

    # 完整覆盖增益：gold 工具集是否被完整召回
    gold_set = set(gold_tool)
    full_sol = 1.0 if gold_set and gold_set.issubset(solution_recall_tool) else 0.0
    full_raw = 1.0 if gold_set and gold_set.issubset(raw_recall_tool) else 0.0
    r_full = full_sol - full_raw

    # 组合两部分增益

    cf_plus_weight =  float(os.getenv("cf_plus_weight", "0.5"))
    full_plus_weight =  float(os.getenv("full_plus_weight", "0.5"))
    r_cf = cf_plus_weight * r_cf_plus + full_plus_weight  * r_full
    # print(f"[counterfactual_reward]: solution_recall_tool={solution_recall_tool}, raw_recall_tool={raw_recall_tool},  gold_tool={gold_tool} ")
    if index ==0:
        #print(f"[counterfactual_reward]: r_cf={r_cf}, r_cf_plus={r_cf_plus},  r_full={r_full} ")
        print(f"[counterfactual_reward]: solution_recall_tool={solution_recall_tool}, raw_recall_tool={raw_recall_tool},  gold_tool={gold_tool} ")
        print(f"[counterfactual_reward]: r_cf={r_cf}, r_cf_plus={r_cf_plus},  r_full={r_full},  cf_plus_weight={cf_plus_weight}, full_plus_weight={full_plus_weight} ")

    return r_cf

def batch_counterfactual_compute_score(data_sources, solution_strs, ground_truths,
                                        extra_infos=None, num_concurrent=8, step=0, **kwargs):
    if extra_infos is None:
        extra_infos = [None] * len(data_sources)

    n = len(data_sources)
    if n == 0:
        return []

    final_top_k = int(os.getenv('TOOL_RECALL_TOP_K', '10'))

    # ============================================================
    # Step 1: 原始 query 工具召回
    # ============================================================
    raw_queries = []
    raw_gold = []
    for i in range(n):
        ei = extra_infos[i]
        raw_q = ei.get("recall_query", "") if isinstance(ei, dict) else ""
        raw_queries.append(raw_q)
        raw_gold.append(_extract_gold_tools(ei))

    # 调用带 subtask 的 tool recall 接口
    raw_recall_results = batch_get_tool_recall_from_service(
        raw_queries, final_top_k=final_top_k, num_concurrent=num_concurrent
    )

    # ============================================================
    # Step 2: 候选 y_i 的原子任务工具召回
    # ============================================================
    solution_recall_results = batch_get_tool_recall_from_service(
        solution_strs, final_top_k=final_top_k, num_concurrent=num_concurrent
    )

    # ============================================================
    # Step 3: 计算反事实奖励
    # ============================================================
    counterfactual_rewards = []
    for i in range(n):
        r_cf  = _compute_counterfactual_reward(
            solution_recall_tool=solution_recall_results[i],
            raw_recall_tool=raw_recall_results[i],
            gold_tool=raw_gold[i],
            k=final_top_k, index=i,
        )
        counterfactual_rewards.append(r_cf)
 
    return counterfactual_rewards

def batch_gdpo_counterfactual_compute_score(data_sources,
                             solution_strs,
                             ground_truths,
                             extra_infos=None,
                             step=0,
                             **kwargs):
    """批量版本的 GDPO 反事实 reward 计算，用于 BatchRewardManager。

    组合两个信号：
    1. reward_model_score：调用 RM 服务对分解质量打分
    2. tool_recall_score：调用反事实工具召回奖励（batch_counterfactual_compute_score）

    最终 score = REWARD_WEIGHT * reward_model_score + TOOL_WEIGHT * tool_recall_score

    权重通过环境变量 REWARD_WEIGHT（默认 0.2）和 TOOL_WEIGHT（默认 0.8）配置。

    Args:
        data_sources: List[str] - 数据来源标识列表
        solution_strs: List[str] - 模型生成的任务分解结果
        ground_truths: List[str] - 标准答案列表
        extra_infos: List[dict] - 额外信息列表，需包含 "recall_query" 字段
        step: int - 当前训练步数

    Returns:
        List[dict]: 每个样本的评分字典:
            {
                "score": 总奖励 (用于 PPO/GRPO),
                "reward_model_score": RM 模型评分 (GDPO 信号1),
                "tool_recall_score": 反事实工具召回奖励 (GDPO 信号2),
            }
    """
    # 默认权重配置，可通过环境变量覆盖
    reward_weight = float(os.getenv('REWARD_WEIGHT', '0.2'))
    tool_weight = float(os.getenv('TOOL_WEIGHT', '0.8'))


    if reward_weight > 0:
        # 1. 批量调用 reward_model 服务获取 reward_model_scores
        try:
            reward_model_scores = batch_compute_reward_score(
                data_sources=data_sources,
                solution_strs=solution_strs,
                ground_truths=ground_truths,
                extra_infos=extra_infos,
            )
        except Exception as e:
            print(f"batch_compute_reward_score 调用失败: {e}")
            reward_model_scores = [0.0] * len(data_sources)
    else:
        reward_model_scores = [0.0] * len(data_sources)

    if tool_weight > 0:
        # 2. 批量调用 tool_recall 服务获取 tool_recall_scores
        try:
            tool_recall_scores = batch_counterfactual_compute_score(
                data_sources=data_sources,
                solution_strs=solution_strs,
                ground_truths=ground_truths,
                extra_infos=extra_infos,
            )
        except Exception as e:
            print(f"batch_compute_tool_recall_score 调用失败: {e}")
            tool_recall_scores = [0.0] * len(data_sources)
    else:
        tool_recall_scores = [0.0] * len(data_sources)

    # 3. 组合成 BatchRewardManager 期望的格式
    n = len(data_sources)
    results = []
    for i in range(n):
        reward_model_score = reward_model_scores[i]
        tool_recall_score = tool_recall_scores[i]
        total_score = reward_weight * reward_model_score + tool_weight * tool_recall_score
        results.append({
            "score": total_score,  # primary signal (用于 PPO/GRPO)
            "reward_model_score": reward_model_score,  # GDPO signal 1
            "tool_recall_score": tool_recall_score,  # GDPO signal 2
        })

    return results


