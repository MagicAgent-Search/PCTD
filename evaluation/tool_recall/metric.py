import numpy as np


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


def calc_completion_rate(retrieved_list: list, true_tools: list, k: int) -> float:
    """
    计算完成率（工具召回是否完全正确）

    只要所有 true_tools 都出现在 top-k 召回结果中即返回 1.0，
    允许召回额外的工具。

    Args:
        retrieved_list: 召回的工具有序列表
        true_tools: 标注的工具集合
        k: 评估 top-k

    Returns:
        1.0（完全命中）或 0.0（未完全命中）
    """
    if not true_tools:
        return 1.0

    retrieved_k = set(retrieved_list[:k])
    true_set = set(true_tools)

    return 1.0 if true_set.issubset(retrieved_k) else 0.0


def calc_hit_rate(retrieved_list: list, true_tools: list, k: int) -> float:
    """
    计算 Hit Rate@k（单个工具级别的命中率）

    Args:
        retrieved_list: 召回的工具有序列表
        true_tools: 标注的工具集合
        k: 评估 top-k

    Returns:
        Hit Rate@k 值，范围 [0, 1]
    """
    if not true_tools:
        return 1.0

    retrieved_k = retrieved_list[:k]
    hits = sum(1 for tool in true_tools if tool in retrieved_k)
    return hits / len(true_tools)
