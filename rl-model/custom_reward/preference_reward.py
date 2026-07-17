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

# 在函数外部创建一个全局 Session，复用底层 TCP 连接
session = requests.Session()
# 1. 将原来的异步函数重命名为内部函数（加下划线前缀）

def sigmoid(x):
  """
  计算 Sigmoid 函数值。

  Sigmoid 函数的公式是：f(x) = 1 / (1 + e^(-x))

  参数:
    x (float 或 int): 输入值。

  返回:
    float: 对应输入值的 Sigmoid 函数结果，范围在 (0, 1) 之间。
  """
  return 1 / (1 + math.exp(-x))


# ==================== Batch Reward Score (批量版本) ====================
def batch_compute_reward_score(data_sources,
                               solution_strs,
                               ground_truths,
                               extra_infos=None,
                               num_concurrent: int = 8,
                              step=0,  **kwargs):
    """
    批量版本的 reward score 计算。
    调用 reward_service 的 /v1/reward/batch_score_plans 接口，
    并发发送多个请求，充分利用 reward service 的多 GPU 并行能力。

    Args:
        data_sources: List[str] - 数据来源标识列表
        solution_strs: List[str] - 回复字符串列表
        ground_truths: List[str] - 标准答案列表
        extra_infos: List[dict] - 额外信息列表
        num_concurrent: int - 并发 HTTP 请求数，默认 8（假设 reward service 有 8 GPU）

    Returns:
        List[float]: 每个样本的 reward scores
    """
    if extra_infos is None:
        extra_infos = [None] * len(data_sources)

    n = len(data_sources)
    all_scores = [0.0] * n
    print(f"一个batch数据量={n}")
    # 将样本分成 num_concurrent 个 chunk
    chunk_size = (n + num_concurrent - 1) // num_concurrent  # 向上取整
    chunks = []
    for i in range(0, n, chunk_size):
        end = min(i + chunk_size, n)
        chunks.append((i, end))

    def _call_batch(start, end):
        """发送一个 batch 请求，返回 (start, scores_list)"""
        batch_items = []
        for ds, sol, gt, ei in zip(
            data_sources[start:end],
            solution_strs[start:end],
            ground_truths[start:end],
            extra_infos[start:end]
        ):

            query = ei.get('question') if ei and isinstance(ei, dict) else None
            history = ei.get('history') if ei and isinstance(ei, dict) else None
            batch_items.append({
                "model": "reward-model",
                "query": query,
                "plan": [sol, gt],
                "history": history if history is not None else []
            })
        REWARD_MODEL_URL =os.getenv("REWARD_MODEL_URL", "http://localhost:8010/v1/reward/batch_score_plans")
        try:
            response = session.post(REWARD_MODEL_URL, json={"items": batch_items}, timeout=300)
            response.raise_for_status()
            result = response.json()
            plan_scores_list = result.get("scores", [])

            # 计算 sigmoid
            final_scores = []
            for plan_scores in plan_scores_list:
                if len(plan_scores) >= 2:
                    # sigmoid
                    final_scores.append(sigmoid(float(plan_scores[0]) - float(plan_scores[1])))
                elif len(plan_scores) == 1:
                    final_scores.append(float(plan_scores[0]))
                else:
                    final_scores.append(0.0)
            return start, final_scores
        except Exception as e:
            print(f"调用批量奖励服务失败 (chunk {start}-{end}): {e}")
            return start, [0.0] * (end - start)

    # 并发发送所有 chunk 请求
    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = {executor.submit(_call_batch, s, e): (s, e) for s, e in chunks}
        for future in as_completed(futures):
            start, scores = future.result()
            chunk_size = len(scores)
            all_scores[start:start + chunk_size] = scores

    return all_scores



