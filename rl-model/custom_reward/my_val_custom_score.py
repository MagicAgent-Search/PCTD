import os
import requests
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Dict, Any, Optional, Union

try:
    import openpyxl
    from openpyxl import Workbook
except ImportError:
    openpyxl = None



# ============== 核心函数 ==============

def batch_compute_tool_recall_acc(
    data_sources: List[str],
    solution_strs: List[str],
    ground_truths: List[Any],
    extra_infos: Optional[List[Dict]] = None,
    step: int = 0,
    num_concurrent: int = 8,
) -> List[Dict[str, Any]]:
    """
    验证阶段工具召回准确率计算

    Args:
        data_sources: 数据来源列表
        solution_strs: 响应文本列表 (对应推理结果)
        ground_truths: 标准答案列表
        extra_infos: 额外信息，包含 _true_tools (真实工具列表)
        step: 当前步数
        num_concurrent: 并发数

    Returns:
        List[Dict]: 每条记录包含 tool_recall_acc 信号
    """
    final_top_k = int(os.getenv('TOOL_RECALL_TOP_K', '10'))
    print(f"[batch_compute_tool_recall_acc] TOOL_RECALL_TOP_K={final_top_k}")


    # 1. 提取真实工具列表（过滤掉 not_supported）
    true_tools_list = []
    # 安全处理 extra_infos，避免 numpy 数组的布尔判断歧义
    if extra_infos is None:
        infos_to_iterate = []
    elif isinstance(extra_infos, (list, tuple)):
        infos_to_iterate = extra_infos
    else:
        # 可能是 numpy 数组或其他类型，转换为列表
        infos_to_iterate = list(extra_infos)
    # print(f"[batch_compute_tool_recall_acc][extra_infos]: {extra_infos[:3]}")
    from ast import literal_eval
    for info in infos_to_iterate:
        # 从 extra_info 中提取真实工具列表，字段名为 "tool"
        true_tool_raw = info.get("tool", []) if isinstance(info, dict) else []
        # 兼容两种格式：1) 列表字符串 "['tool1', 'tool2']"  2) <br>分割字符串 "tool1<br>tool2"
        try:
            true_tools = literal_eval(str(true_tool_raw))
            if not isinstance(true_tools, list):
                raise ValueError("Not a list")
        except (ValueError, SyntaxError):
            true_tools = str(true_tool_raw).split("<br>") if "<br>" in str(true_tool_raw) else [true_tool_raw]
        true_tools_list.append(_filter_not_supported_tools(true_tools))
    
    print(f"[batch_compute_tool_recall_acc][solution_strs]: {solution_strs[:10]}")
    print(f"[batch_compute_tool_recall_acc][true_tools_list]: {true_tools_list[:10]}")
    # 2. 并发调用 tool_recall 服务
    recall_results = batch_get_tool_recall_from_service(solution_strs, num_concurrent=num_concurrent)

    # 3. 计算每条记录的工具召回准确率
    results = []
    for i, (recalled_tools, true_tools) in enumerate(zip(recall_results, true_tools_list)):
        # exact_match: 真实工具是否都在召回结果中
        is_correct = 1.0 if _calc_exact_match(recalled_tools, true_tools, k=final_top_k) else 0.0
        results.append({
            "tool_recall_acc": is_correct,
        })

    # # 4. 保存推理结果到 Excel（step=0 时保存）
    # if step == 0:
    #     _save_inference_to_excel(solution_strs, recall_results, true_tools_list, results, step=step)

    return results


def batch_get_tool_recall_from_service(
    items,
    final_top_k=None,
    num_concurrent: int = 8,
) -> List[List[str]]:
    """
    并发调用 tool_recall 批量API

    Args:
        items: 文本列表或字典列表 [{"text": "...", "final_top_k": 10}, ...]
        num_concurrent: 并发数

    Returns:
        List[List[str]]: 每条文本召回的工具列表
    """
    # 安全处理 items，避免 numpy 数组的布尔判断歧义
    if items is None:
        items = []
    elif not isinstance(items, (list, tuple)):
        # 可能是 numpy 数组，转换为列表
        items = list(items)

    n = len(items)
    if n == 0:
        return []
    if final_top_k is None:
        final_top_k = int(os.getenv('TOOL_RECALL_TOP_K', '10'))
    print(f"[batch_get_tool_recall_from_service] TOOL_RECALL_TOP_K={final_top_k}")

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
            print(f"[Chunk {idx}] Sending {len(chunk)} items, first item: {chunk[0] if chunk else 'empty'}")
            resp = session.post(
                TOOL_RECALL_URL,
                json={"items": chunk},
                headers=headers,
                timeout=TOOL_RECALL_TIMEOUT
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            print(f"[Chunk {idx}] Received {len(results)} results, first result: {results[0] if results else 'empty'}")
            return idx, results
        except Exception as e:
            # print(f"[batch_get_tool_recall] Chunk {idx} Error: {e}")
            import traceback
            traceback.print_exc()
            return idx, [[] for _ in chunk]

    chunk_results = [None] * len(chunks)
    print(f"[batch_get_tool_recall] Total {n} items, split into {len(chunks)} chunks, chunk_size={chunk_size}")

    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = {
            executor.submit(_call_chunk, chunk, idx): idx
            for idx, chunk in enumerate(chunks)
        }
        for future in as_completed(futures):
            idx, results = future.result()
            chunk_results[idx] = results
            # print(f"[batch_get_tool_recall] Chunk {idx} completed, returned {len(results)} results")

    # 合并结果
    final_results = []
    for idx, chunk in enumerate(chunk_results):
        if chunk is None:
            # print(f"[ERROR] Chunk {idx} result is None!")
            chunk = []
        final_results.extend(chunk)
    return final_results


def _calc_exact_match(recalled_tools, true_tools, k: int = 10) -> bool:
    """
    判断真实工具是否都在召回的Top-K结果中
    允许召回更多工具（超集匹配）
    注意：传入的 true_tools 应该已经排除 not_supported
    """
    # 确保是列表类型，处理 numpy 数组
    if hasattr(true_tools, 'tolist'):
        true_tools = true_tools.tolist()
    if hasattr(recalled_tools, 'tolist'):
        recalled_tools = recalled_tools.tolist()

    # 确保 true_tools 是列表
    if true_tools is None:
        true_tools = []
    if not isinstance(true_tools, (list, tuple)):
        true_tools = [true_tools]

    # 空真实工具视为无效（无法验证），返回 False
    if len(true_tools) == 0:
        return False

    # 空召回工具视为错误
    if recalled_tools is None:
        return False
    if not isinstance(recalled_tools, (list, tuple)):
        recalled_tools = [recalled_tools]
    if len(recalled_tools) == 0:
        return False

    recalled_set = set(str(t) for t in recalled_tools[:k])
    return all(str(t) in recalled_set for t in true_tools)


def _filter_not_supported_tools(true_tools) -> List[str]:
    """
    过滤掉 not_supported 工具

    参考 batch_test_reward_v2.py 的处理逻辑：
    for t in true_tools_temp:
        if t not in true_tools and t != "not_supported":
            true_tools.append(t)
    """
    # 确保是列表类型
    if true_tools is None:
        return []

    # 如果是 numpy 数组，先转为普通列表
    if hasattr(true_tools, 'tolist'):
        true_tools = true_tools.tolist()

    filtered = []
    filtered_set = set()  # 用 set 做去重，提高查找效率
    for t in true_tools:
        t_str = str(t).strip()
        if t_str and t_str != "not_supported" and t_str not in filtered_set:
            filtered.append(t_str)
            filtered_set.add(t_str)
    return filtered


# ============== 便捷入口函数 ==============

def compute_val_score(**kwargs) -> List[Dict[str, Any]]:
    """
    验证阶段评分入口函数

    与 verl-opd 框架的 BatchRewardManager 兼容
    """
    return batch_compute_tool_recall_acc(**kwargs)


# ============== 工具函数 =============

def extract_val_signals_from_batch(test_batch, val_signal_names=["tool_recall_acc"]):
    """
    从 test_batch 中提取验证信号所需的数据

    Args:
        test_batch: DataProto 对象
        val_signal_names: 需要提取的信号名列表

    Returns:
        dict: 包含 solution_strs, extra_infos 等
    """
    # 获取 responses
    from verl.protocol import DataProto
    output_ids = test_batch.batch["responses"]
    solution_strs = [test_batch.batch.get("tokenizer", None).decode(ids, skip_special_tokens=True)
                    if "tokenizer" in test_batch.batch
                    else str(ids) for ids in output_ids]

    # 获取 extra_info
    extra_infos = test_batch.non_tensor_batch.get("extra_info", [{}] * len(test_batch.batch))

    # 获取 data_sources
    data_sources = test_batch.non_tensor_batch.get("data_source", ["unknown"] * len(test_batch.batch))

    return {
        "solution_strs": solution_strs,
        "extra_infos": extra_infos,
        "data_sources": data_sources,
    }


def _save_inference_to_excel(
    solution_strs: List[str],
    recall_results: List[List[str]],
    true_tools_list: List[List[str]],
    results: List[Dict[str, Any]],
    step: int = 0,
):
    """
    保存推理结果到 Excel 文件（追加模式）

    Args:
        solution_strs: 模型生成的响应文本列表
        recall_results: 召回的工具列表
        true_tools_list: 真实工具列表
        results: 包含 tool_recall_acc 的结果列表
        step: 当前步数
    """
    if not openpyxl:
        print("[WARN] openpyxl not installed, skip saving to Excel")
        return

    # 获取保存路径
    save_dir = os.getenv("TOOL_RECALL_SAVE_DIR", "/opt/nas/p/decision/docker-env/tl/rl-agent/grpo_model/code")
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"tool_recall_inference_step{step}.xlsx")

    # 准备数据
    headers = ["idx", "solution_str", "recalled_tools", "true_tools", "tool_recall_acc"]
    rows = []
    for i, (sol, recalled, true_tools, result) in enumerate(zip(solution_strs, recall_results, true_tools_list, results)):
        rows.append([
            i,
            sol if sol else "",
            "|".join(recalled) if recalled else "",
            "|".join(true_tools) if true_tools else "",
            result.get("tool_recall_acc", 0.0),
        ])

    # 判断文件是否存在，决定是追加还是创建
    if os.path.exists(save_path):
        # 追加模式：加载现有工作簿，添加新数据
        try:
            wb = openpyxl.load_workbook(save_path)
            ws = wb.active
            # 检查是否需要添加表头
            if ws.max_row == 0 or (ws.max_row == 1 and ws.cell(1, 1).value is None):
                ws.append(headers)
            # 添加数据行
            for row in rows:
                ws.append(row)
            wb.save(save_path)
            print(f"[SAVE] Appended {len(rows)} rows to {save_path}")
        except Exception as e:
            print(f"[ERROR] Failed to append to Excel: {e}")
            return
    else:
        # 创建新文件
        try:
            wb = Workbook()
            ws = wb.active
            ws.title = f"step{step}"
            ws.append(headers)
            for row in rows:
                ws.append(row)
            wb.save(save_path)
            print(f"[SAVE] Created new Excel file: {save_path} with {len(rows)} rows")
        except Exception as e:
            print(f"[ERROR] Failed to create Excel: {e}")
            return