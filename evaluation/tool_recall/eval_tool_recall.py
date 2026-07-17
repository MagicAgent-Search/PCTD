import os
import sys
import json
import time
import socket
import atexit
import signal
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from tqdm import tqdm

from metric import calc_ndcg, calc_completion_rate

# ====================================================================
# 路径配置
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
TOOL_RECALL_SERVICE_PATH = os.path.join(
    PROJECT_ROOT, "common", "tool_recall_service", "tool_recall_service_multi_gpu.py"
)
TOOL_RECALL_LOG_PATH = os.path.join(PROJECT_ROOT, "data", "logs", "tool_recall_eval.log")
os.makedirs(os.path.dirname(TOOL_RECALL_LOG_PATH), exist_ok=True)

# HTTP Session 复用
_session = requests.Session()


# ====================================================================
# 服务管理
class ServiceManager:
    """统一的服务生命周期管理器"""

    def __init__(self, port):
        self.process = None
        self.port = port

    def cleanup(self, *args):
        pid = self.process.pid if self.process else "Unknown"
        print(f"\n清理后台服务 (PID: {pid}, Port: {self.port})...")
        if self.process is not None:
            try:
                # 杀掉整个进程组（包括 multiprocessing 子进程、resource_tracker 等）
                os.killpg(self.process.pid, signal.SIGKILL)
            except Exception:
                pass
        try:
            subprocess.run(
                f"fuser -k -9 {self.port}/tcp",
                shell=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL
            )
        except Exception:
            pass
        # 清理可能残留的 multiprocessing resource_tracker 孤儿进程
        try:
            subprocess.run(
                "pkill -9 -f 'multiprocessing.resource_tracker'",
                shell=True, stderr=subprocess.DEVNULL, stdout=subprocess.DEVNULL
            )
        except Exception:
            pass
        print("清理完成。")
        if args:
            sys.exit(0)


def start_service(script_path, log_file_path, port, extra_args=None):
    """启动后台服务"""
    print(f"启动后台服务: {script_path}")
    log_file = open(log_file_path, "w")
    cmd = ["python3", script_path, "--mode", "api", "--port", str(port)]
    if extra_args:
        cmd.extend(extra_args)
    process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        preexec_fn=os.setpgrp,
    )
    print(f"服务已启动，PID: {process.pid}")
    return process


def is_port_in_use(port, host="127.0.0.1"):
    """检测端口是否已被占用"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        result = sock.connect_ex((host, port))
        return result == 0


def wait_for_port(port, host="127.0.0.1", timeout=1200, check_interval=30):
    """轮询等待服务就绪"""
    start_time = time.time()
    print(f"等待端口 {port} 上的服务就绪...")
    while time.time() - start_time < timeout:
        if is_port_in_use(port, host):
            print(f"-> 端口 {port} 上的服务已就绪！")
            return True
        time.sleep(check_interval)
    print(f"-> 超时：端口 {port} 上的服务在 {timeout} 秒内未启动。")
    return False


# ====================================================================
# 工具召回批量调用
def batch_get_tool_recall(plans: list, final_top_k: int, port: int, num_concurrent: int = 8) -> list:
    """
    批量调用工具召回服务

    Args:
        plans: 计划文本列表（每个元素是以 <br> 分隔的计划字符串）
        final_top_k: 每个计划最终返回的工具数
        port: 服务端口
        num_concurrent: HTTP 并发数

    Returns:
        list[list[str]]：每个计划的工具召回列表
    """
    if not plans:
        return []

    n = len(plans)
    chunk_size = max(1, (n + num_concurrent - 1) // num_concurrent)
    chunks = []
    for i in range(0, n, chunk_size):
        chunks.append((i, plans[i : i + chunk_size]))

    def _call_chunk(chunk_offset, chunk_plans):
        batch_items = [
            {"solution_str": plan, "final_top_k": final_top_k}
            for plan in chunk_plans
        ]
        try:
            resp = _session.post(
                f"http://localhost:{port}/v1/tool_call/batch_predict",
                json={"items": batch_items},
                timeout=3000,
            )
            resp.raise_for_status()
            results = resp.json().get("results", [])
            return chunk_offset, results
        except Exception as e:
            print(f"  批量调用工具召回服务失败 (chunk {chunk_offset}): {e}")
            return chunk_offset, [[]] * len(chunk_plans)

    chunk_results = {}
    with ThreadPoolExecutor(max_workers=num_concurrent) as executor:
        futures = {
            executor.submit(_call_chunk, offset, chunk): offset
            for offset, chunk in chunks
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="工具召回进度"):
            offset, results = future.result()
            chunk_results[offset] = results

    # 按原始顺序组装
    flat = []
    for offset, chunk in chunks:
        results = chunk_results.get(offset, [])
        if results:
            flat.extend(results)
        else:
            flat.extend([[]] * len(chunk))

    return flat


# ====================================================================
# 数据加载
def load_raw_data(data_path: str, tools_field: str) -> list:
    """
    加载 JSON 数据，提取 gt-tools（plan 按需从不同字段提取）

    Args:
        data_path: JSON 文件路径
        tools_field: gt-tools 字段名（唯一值）

    Returns:
        list[dict]，每个元素包含原始数据 + _true_tools
    """
    print(f"加载数据文件: {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("JSON 数据顶层必须是数组")

    samples = []
    for item in data:
        tools_text = str(item.get(tools_field, ""))

        # 按 <br> 分割 gt-tools，去重去空
        true_tools_raw = [t.strip() for t in tools_text.split("<br>") if t.strip()]
        # 去重保持顺序
        true_tools = []
        for t in true_tools_raw:
            if t not in true_tools and t != "not_supported":
                true_tools.append(t)

        samples.append({**item, "_true_tools": true_tools})

    print(f"共加载 {len(samples)} 条样本")
    return samples


def extract_plans(samples: list, plan_field: str, combine_query: int=0) -> list:
    """从样本列表中按指定字段提取 plan 文本"""
    if combine_query:
        return [str(s.get(plan_field, "")) + "<br>" + str(s.get("recall_query", "")) for s in samples]
    else:
        return [str(s.get(plan_field, "")) for s in samples]


# ====================================================================
# 评估流程
def _eval_single_plan_field(samples, plan_field, final_top_k, port, num_concurrent, top_k, combine_query):
    """对单个 plan_field 执行召回+指标计算，返回 (result_df, summary_dict)"""
    plans = extract_plans(samples, plan_field, combine_query)

    print(f"\n开始批量工具召回（plan_field={plan_field}, final_top_k={final_top_k}, 并发数={num_concurrent}）...")
    print(f"\n打印前10个plan_field {plans[:10]},...")
    start_time = time.time()
    recall_results = batch_get_tool_recall(plans, final_top_k, port, num_concurrent)
    elapsed = time.time() - start_time
    print(f"工具召回完成，耗时: {elapsed:.2f} 秒")

    print(f"计算评估指标（plan_field={plan_field}, top_k={top_k}）...")
    results = []
    for i, sample in enumerate(tqdm(samples, desc=f"指标计算 [{plan_field}]")):
        retrieved = recall_results[i] if recall_results and i < len(recall_results) else []
        true_tools = sample["_true_tools"]
        if true_tools:
            row_result = {
                f"{plan_field}_ndcg": calc_ndcg(retrieved, true_tools, top_k),
                f"{plan_field}_completion_rate": calc_completion_rate(retrieved, true_tools, top_k),
                f"{plan_field}_retrieved_tools": str(retrieved),
                f"{plan_field}_retrieved_count": len(retrieved),
            }
            results.append(row_result)

    result_df = pd.DataFrame(results)
    summary = {
        "plan_field": plan_field,
        "样本数": len(results),
        "平均NDCG": result_df[f"{plan_field}_ndcg"].mean(),
        "平均完成率": result_df[f"{plan_field}_completion_rate"].mean(),
    }
    return result_df, summary


def _validate_embed_cache_dir(cache_dir: str):
    """校验 embed_cache_dir 是否有效，无效则报错退出"""
    if not os.path.isdir(cache_dir):
        print(f"[ERROR] embed_cache_dir 不存在或不是目录: {cache_dir}")
        sys.exit(1)
    required_files = ["embeddings.npy", "metadatas.json"]
    missing = [f for f in required_files if not os.path.isfile(os.path.join(cache_dir, f))]
    if missing:
        print(f"[ERROR] embed_cache_dir 中缺少文件: {missing}  (目录: {cache_dir})")
        sys.exit(1)


def run_evaluation(data_path, plan_field, tools_field, top_k, final_top_k, port,
                   num_concurrent, output_path, rerank=False,
                   emb_model_path=None, tool_api_path=None, output_filename="tool_recall_score.xlsx",
                   keep_service=False, embed_cache_dir=None, model_backend="transformers",
                   service_script=None, combine_query=0):
    """执行完整的评估流程"""

    # 解析多个 plan_field
    plan_fields = [f.strip() for f in plan_field.split(",") if f.strip()]
    if not plan_fields:
        raise ValueError("plan_field 不能为空")
    print(f"Plan 字段: {plan_fields}")
    print(f"Tools 字段: {tools_field}")

    # 0. 服务管理
    service_manager = ServiceManager(port=port)

    if not is_port_in_use(port):
        extra_args = []
        if rerank:
            extra_args.append("--rerank")
        if emb_model_path:
            extra_args.extend(["--emb_model_path", emb_model_path])
        if tool_api_path:
            extra_args.extend(["--tool_api_path", tool_api_path])
        if embed_cache_dir:
            extra_args.extend(["--embed_cache_dir", embed_cache_dir])
        if model_backend:
            extra_args.extend(["--model_backend", model_backend])
        service_start_time = time.time()
        service_script_path = service_script or TOOL_RECALL_SERVICE_PATH
        service_manager.process = start_service(
            service_script_path, TOOL_RECALL_LOG_PATH, port, extra_args=extra_args
        )
        wait_for_port(port, host="127.0.0.1", timeout=1200, check_interval=30)
        service_elapsed = time.time() - service_start_time
        print(f"服务加载耗时: {service_elapsed:.2f} 秒")
    else:
        print(f"工具召回服务已在端口 {port} 上运行")

    # 注册退出清理
    def cleanup_all():
        print("\n正在清理服务...")
        service_manager.cleanup()

    if not keep_service:
        atexit.register(cleanup_all)

        def signal_handler(signum, frame):
            cleanup_all()
            sys.exit(0)

        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)

    # 1. 加载数据（tools_field 唯一，只加载一次）
    samples = load_raw_data(data_path, tools_field)

    # 2-3. 对每个 plan_field 执行召回+指标计算
    all_result_dfs = {}
    all_summaries = []
    for pf in plan_fields:
        result_df, summary = _eval_single_plan_field(
            samples, pf, final_top_k, port, num_concurrent, top_k, combine_query
        )
        all_result_dfs[pf] = result_df
        all_summaries.append(summary)

    # 4. 组装逐样本输出（原始数据 + 各 plan_field 的指标）
    original_data = []
    for s in samples:
        d = {k: v for k, v in s.items() if not k.startswith("_")}
        d["true_tools"] = str(s["_true_tools"])
        d["true_tools_count"] = len(s["_true_tools"])
        original_data.append(d)

    combined_df = pd.DataFrame(original_data)
    for pf in plan_fields:
        combined_df = pd.concat([combined_df, all_result_dfs[pf]], axis=1)

    # 5. 确定输出路径
    if output_path is None:
        abs_data_path = os.path.abspath(data_path)
        output_path = os.path.splitext(abs_data_path)[0]
    os.makedirs(output_path, exist_ok=True)
    output_file = os.path.join(output_path, output_filename)

    # 6. 写入 Excel
    print(f"\n保存结果到: {output_file}")
    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        # Sheet 1: 逐样本结果
        combined_df.to_excel(writer, sheet_name="逐样本结果", index=False)

        # Sheet 2: 多 plan_field 对比汇总
        summary_df = pd.DataFrame(all_summaries)
        summary_df.to_excel(writer, sheet_name="汇总统计", index=False)

        # 分域统计（如有 domain 字段，按第一个 plan_field 的指标做分域）
        if "domain" in combined_df.columns:
            combined_df["domain"] = combined_df["domain"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else str(x)
            )
            ndcg_col = f"{plan_fields[0]}_ndcg"
            cr_col = f"{plan_fields[0]}_completion_rate"
            domain_stats = combined_df.groupby("domain").agg(
                样本数=(ndcg_col, "count"),
                平均NDCG=(ndcg_col, "mean"),
                平均完成率=(cr_col, "mean"),
            ).reset_index()
            domain_stats.to_excel(writer, sheet_name="分域统计", index=False)

        # 分轮次统计
        if "turn" in combined_df.columns:
            combined_df["turn"] = combined_df["turn"].apply(
                lambda x: ", ".join(x) if isinstance(x, list) else str(x)
            )
            ndcg_col = f"{plan_fields[0]}_ndcg"
            cr_col = f"{plan_fields[0]}_completion_rate"
            turn_stats = combined_df.groupby("turn").agg(
                样本数=(ndcg_col, "count"),
                平均NDCG=(ndcg_col, "mean"),
                平均完成率=(cr_col, "mean"),
            ).reset_index()
            turn_stats.to_excel(writer, sheet_name="分轮次统计", index=False)

    # 7. 打印统计结果
    print("\n" + "=" * 50)
    print("评估结果汇总")
    print("=" * 50)
    for s in all_summaries:
        print(f"[{s['plan_field']}] 样本数={s['样本数']}  "
              f"NDCG={s['平均NDCG']:.4f}  "
              f"完成率={s['平均完成率']:.4f}")
    print("=" * 50)

    # 清理服务
    if not keep_service:
        cleanup_all()

    return combined_df


# ====================================================================
# 主入口
def main():
    parser = argparse.ArgumentParser(description="工具召回评估脚本")

    parser.add_argument("--data_path", type=str, required=True, help="JSON 数据文件路径")
    parser.add_argument("--plan_field", type=str, default="gt-plan", help="plan 字段名，多个用逗号分隔，如 pred_plan,gt-plan")
    parser.add_argument("--tools_field", type=str, default="gt-tools", help="gt-tools 字段名（唯一值）")
    parser.add_argument("--top_k", type=int, default=15, help="评估 top-k")
    parser.add_argument("--final_top_k", type=int, default=15, help="传给召回服务的 final_top_k")
    parser.add_argument("--num_concurrent", type=int, default=8, help="HTTP 并发数")
    parser.add_argument("--output_path", type=str, default=None, help="输出 Excel 路径")
    parser.add_argument("--port", type=int, default=8020, help="工具召回服务端口")
    parser.add_argument("--rerank", action="store_true", help="是否启用 rerank（传入则启用）")
    parser.add_argument("--emb_model_path", type=str, default=None, help="Embedding 模型路径（覆盖服务默认值）")
    parser.add_argument("--tool_api_path", type=str, default=None, help="工具描述 Excel 路径（覆盖服务默认值）")
    parser.add_argument("--output_filename", type=str, default="tool_recall_score.xlsx", help="输出 Excel 文件名")
    parser.add_argument("--keep_service", action="store_true", help="保留工具召回服务不杀掉（默认杀掉）")
    parser.add_argument("--embed_cache_dir", type=str, default=None, help="预计算的 embedding 缓存目录")
    parser.add_argument("--model_backend", type=str, default="transformers",
                        choices=["transformers", "sentence_transformers"],
                        help="模型后端类型: transformers(Qwen系列) 或 sentence_transformers(BGE系列)")
    parser.add_argument("--service_script", type=str, default=None,
                        help="工具召回服务脚本路径（默认使用V1版本，使用V2时传入V2路径）")
    parser.add_argument("--combine_query", type=int, default=0,
                        help="是否把query作为一路召回通道")

    args = parser.parse_args()

    # 校验 embed_cache_dir
    if args.embed_cache_dir:
        _validate_embed_cache_dir(args.embed_cache_dir)

    print(f"参数配置:")
    print(f"  数据路径:     {args.data_path}")
    print(f"  Plan 字段:    {args.plan_field}")
    print(f"  Tools 字段:   {args.tools_field}")
    print(f"  评估 Top-K:   {args.top_k}")
    print(f"  召回 Top-K:   {args.final_top_k}")
    print(f"  并发数:       {args.num_concurrent}")
    print(f"  输出路径:     {args.output_path or '自动生成'}")
    print(f"  输出文件名:   {args.output_filename}")
    print(f"  服务端口:     {args.port}")
    print(f"  Rerank:       {'是' if args.rerank else '否'}")
    print(f"  保留服务:     {'是' if args.keep_service else '否'}")
    if args.emb_model_path:
        print(f"  Embedding模型: {args.emb_model_path}")
    if args.tool_api_path:
        print(f"  工具描述文件:  {args.tool_api_path}")
    if args.embed_cache_dir:
        print(f"  Embed缓存:    {args.embed_cache_dir}")
    print(f"  模型后端:      {args.model_backend}")
    print()

    run_evaluation(
        data_path=args.data_path,
        plan_field=args.plan_field,
        tools_field=args.tools_field,
        top_k=args.top_k,
        final_top_k=args.final_top_k,
        port=args.port,
        num_concurrent=args.num_concurrent,
        output_path=args.output_path,
        rerank=args.rerank,
        emb_model_path=args.emb_model_path,
        tool_api_path=args.tool_api_path,
        output_filename=args.output_filename,
        keep_service=args.keep_service,
        embed_cache_dir=args.embed_cache_dir,
        model_backend=args.model_backend,
        service_script=args.service_script,
        combine_query=args.combine_query
    )


if __name__ == "__main__":
    main()
