"""
离线预计算工具知识库的 Embedding 向量和 Metadata。
支持单GPU和多GPU并行模式。

用法 (单GPU):
    python generate_embeddings.py \
        --emb_model_path /path/to/embedding/model \
        --tool_api_path /path/to/tool_api.xlsx \
        --output_dir /path/to/output \
        --gpu_id 0 \
        --batch_size 8 \
        --fp16

用法 (多GPU并行):
    python generate_embeddings.py \
        --emb_model_path /path/to/embedding/model \
        --tool_api_path /path/to/tool_api.xlsx \
        --output_dir /path/to/output \
        --num_gpus 4 \
        --batch_size 32 \
        --fp16

输出:
    {output_dir}/embeddings.npy   — (n_docs, hidden_dim) float32 数组
    {output_dir}/metadatas.json   — [{tool_en_name, tool_description}, ...]
"""

import sys
import time
import os
import argparse
import json
import multiprocessing as mp

import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm


# ==========================================
# GPU 检测
# ==========================================

def get_free_gpus(threshold_memory=80, threshold_util=30):
    """获取空闲GPU列表"""
    try:
        import pynvml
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


# ==========================================
# Embedding 模型相关函数
# ==========================================

def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Qwen 官方推荐的 last_token_pool"""
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    else:
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]


def load_embedding_model(model_path: str, device: torch.device, use_fp16: bool = False):
    """加载 Embedding 模型，返回 (tokenizer, model)"""
    print(f"[PID {os.getpid()}] Loading Embedding Model: {model_path}  (fp16={use_fp16})")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, padding_side="left")
    load_kwargs = {"trust_remote_code": True}
    if use_fp16:
        load_kwargs["torch_dtype"] = torch.float16
    model = AutoModel.from_pretrained(model_path, **load_kwargs).to(device).eval()
    return tokenizer, model


@torch.no_grad()
def batch_get_embeddings(texts: list, tokenizer, model, device, batch_size: int = 8, desc: str = "Computing embeddings"):
    """批量计算 embedding，返回 List[List[float]]"""
    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=desc):
        chunk = texts[i:i + batch_size]
        inputs = tokenizer(chunk, return_tensors="pt", truncation=True, padding=True, max_length=2048).to(device)
        outputs = model(**inputs, use_cache=False)
        emb = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
        emb = F.normalize(emb, p=2, dim=-1)
        all_embeddings.extend(emb.cpu().numpy().tolist())
    return all_embeddings


# ==========================================
# Worker 进程（多GPU模式）
# ==========================================

def gpu_worker(gpu_id, texts_chunk, metadatas_chunk, emb_model_path, use_fp16, batch_size, conn):
    """Worker 进程：在指定 GPU 上加载模型，计算其分片的 embedding，通过 Pipe 返回结果"""
    try:
        # 限制 OpenMP 线程数
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"

        torch.cuda.set_device(gpu_id)
        device = torch.device(f"cuda:{gpu_id}")
        pid = os.getpid()

        t_start = time.time()
        tokenizer, model = load_embedding_model(emb_model_path, device, use_fp16=use_fp16)
        load_time = time.time() - t_start
        print(f"[PID {pid}] GPU {gpu_id} 模型加载完成，耗时 {load_time:.1f}s，处理 {len(texts_chunk)} 条文本")

        t_comp = time.time()
        embeddings = batch_get_embeddings(
            texts_chunk, tokenizer, model, device,
            batch_size=batch_size,
            desc=f"GPU {gpu_id} embedding"
        )
        comp_time = time.time() - t_comp
        print(f"[PID {pid}] GPU {gpu_id} Embedding 计算完成，耗时 {comp_time:.1f}s")

        conn.send((metadatas_chunk, embeddings))
    except Exception as e:
        print(f"[PID {os.getpid()}] GPU {gpu_id} Worker 异常: {e}")
        conn.send(None)
    finally:
        conn.close()


# ==========================================
# 单GPU模式
# ==========================================

def run_single_gpu(valid_texts, metadatas, args):
    """单GPU模式"""
    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu_id}")
    else:
        device = torch.device("cpu")
    print(f"使用设备: {device}")

    tokenizer, model = load_embedding_model(args.emb_model_path, device, use_fp16=args.fp16)
    print(f"有效工具数: {len(valid_texts)}")

    t_start = time.time()
    embeddings = batch_get_embeddings(valid_texts, tokenizer, model, device, batch_size=args.batch_size)
    elapsed = time.time() - t_start
    print(f"Embedding 计算完成，耗时 {elapsed:.1f}s")

    return metadatas, embeddings


# ==========================================
# 多GPU并行模式
# ==========================================

def run_multi_gpu(valid_texts, metadatas, args):
    """多GPU并行模式：将数据分片到多个GPU上并行计算"""
    mp.set_start_method('spawn', force=True)

    # 获取可用GPU
    if args.gpu_ids:
        selected_gpus = [int(g.strip()) for g in args.gpu_ids.split(",")]
    else:
        free_gpus = get_free_gpus()
        num_gpus = len(free_gpus)
        if num_gpus == 0:
            raise RuntimeError("没有可用的空闲GPU")
        num_workers = args.num_gpus if args.num_gpus > 0 else num_gpus
        num_workers = min(num_workers, num_gpus)
        selected_gpus = free_gpus[:num_workers]

    num_workers = len(selected_gpus)
    print(f"使用 {num_workers} 张GPU 并行: {selected_gpus}")
    print(f"总数据量: {len(valid_texts)} 条")

    # 将数据均匀分片
    chunk_size = (len(valid_texts) + num_workers - 1) // num_workers
    chunks = []
    for i in range(num_workers):
        start = i * chunk_size
        end = min(start + chunk_size, len(valid_texts))
        chunks.append((valid_texts[start:end], metadatas[start:end]))
        print(f"  GPU {selected_gpus[i]}: {end - start} 条")

    # 启动 worker 进程
    overall_start = time.time()
    processes = []
    parent_conns = []

    for i, gpu_id in enumerate(selected_gpus):
        texts_chunk, meta_chunk = chunks[i]
        parent_conn, child_conn = mp.Pipe(duplex=False)
        p = mp.Process(
            target=gpu_worker,
            args=(gpu_id, texts_chunk, meta_chunk, args.emb_model_path,
                  args.fp16, args.batch_size, child_conn),
            name=f"GPU-Worker-{gpu_id}",
            daemon=True
        )
        p.start()
        processes.append(p)
        parent_conns.append(parent_conn)

    # 收集结果（按原始顺序）
    all_results = []
    for i, (p, conn) in enumerate(zip(processes, parent_conns)):
        result = conn.recv()
        if result is None:
            print(f"[ERROR] GPU {selected_gpus[i]} worker 返回异常，终止")
            for pp in processes:
                pp.terminate()
            sys.exit(1)
        all_results.append(result)
        p.join()

    overall_elapsed = time.time() - overall_start
    print(f"所有 GPU worker 完成（总耗时 {overall_elapsed:.1f}s）")

    # 按原始顺序拼接结果
    all_metadatas = []
    all_embeddings = []
    for meta_chunk, emb_chunk in all_results:
        all_metadatas.extend(meta_chunk)
        all_embeddings.extend(emb_chunk)

    return all_metadatas, all_embeddings


# ==========================================
# 主入口
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="离线生成工具知识库 Embedding")
    parser.add_argument("--emb_model_path", type=str, required=True,
                        help="Embedding 模型路径")
    parser.add_argument("--tool_api_path", type=str, required=True,
                        help="工具描述 Excel 文件路径")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="输出目录，将生成 embeddings.npy 和 metadatas.json")

    # 单GPU参数
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="单GPU模式下的 GPU 编号（默认 0）。当 --num_gpus > 1 时忽略此参数")

    # 多GPU参数
    parser.add_argument("--num_gpus", type=int, default=1,
                        help="使用的GPU数量（默认 1，即单GPU模式）。设为 0 表示使用所有检测到的空闲GPU")
    parser.add_argument("--gpu_ids", type=str, default=None,
                        help="指定GPU编号列表，逗号分隔，如 '0,1,2,3'。指定后 --num_gpus 参数被忽略")

    # 性能参数
    parser.add_argument("--batch_size", type=int, default=8,
                        help="每GPU的 batch size（默认 8，显存不足时减小此值）")
    parser.add_argument("--fp16", action="store_true",
                        help="以 fp16 精度加载模型，可减少约一半显存占用")
    args = parser.parse_args()

    # 加载工具数据
    print(f"加载工具描述文件: {args.tool_api_path}")
    data = pd.read_excel(args.tool_api_path, index_col=False)

    # 收集有效文本和元数据
    valid_texts = []
    metadatas = []
    skipped = 0
    for _, row in data.iterrows():
        text = row["tool_description"]
        if not isinstance(text, str) or not text.strip():
            skipped += 1
            continue
        valid_texts.append(text)
        metadatas.append({
            "tool_en_name": row["tool_en_name"],
            "tool_description": text
        })

    total = len(metadatas)
    if skipped > 0:
        print(f"[WARNING] 跳过 {skipped} 条空/non-str tool_description 记录")
    print(f"有效工具数: {total}")

    # 选择执行模式
    use_multi_gpu = (args.gpu_ids is not None) or (args.num_gpus > 1) or (args.num_gpus == 0)
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"\n{'='*50}\n  多GPU并行模式\n{'='*50}")
        all_metadatas, all_embeddings = run_multi_gpu(valid_texts, metadatas, args)
    else:
        if use_multi_gpu and torch.cuda.device_count() <= 1:
            print("[WARNING] 多GPU模式要求但只有1张GPU，回退到单GPU模式")
        print(f"\n{'='*50}\n  单GPU模式\n{'='*50}")
        all_metadatas, all_embeddings = run_single_gpu(valid_texts, metadatas, args)

    # 保存结果
    os.makedirs(args.output_dir, exist_ok=True)

    embeddings_array = np.array(all_embeddings, dtype=np.float32)
    emb_path = os.path.join(args.output_dir, "embeddings.npy")
    np.save(emb_path, embeddings_array)
    print(f"Embedding 已保存到: {emb_path}  shape={embeddings_array.shape}  "
          f"size={embeddings_array.nbytes / (1024**2):.2f}MB")

    meta_path = os.path.join(args.output_dir, "metadatas.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(all_metadatas, f, ensure_ascii=False, indent=2)
    print(f"Metadata 已保存到: {meta_path}  条目数={len(all_metadatas)}")

    # 校验
    print("\n验证缓存文件加载...")
    loaded_emb = np.load(emb_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        loaded_meta = json.load(f)
    assert len(loaded_emb) == len(loaded_meta), "Embedding 与 Metadata 数量不一致!"
    print(f"验证通过: {len(loaded_emb)} 条记录, embedding dim={loaded_emb.shape[1]}")


if __name__ == "__main__":
    main()
