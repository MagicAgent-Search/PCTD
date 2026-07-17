import sys
import time

import pandas as pd
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM
import torch
import torch.nn.functional as F
import numpy as np
import json
from flask import Flask, request, jsonify
import argparse
import pynvml

app = Flask(__name__)

import multiprocessing as mp
import atexit
import os
from tqdm import tqdm


import datetime


def _log(msg):
    """带时间戳的统一日志输出"""
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
    print(f"[{ts}] {msg}")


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

# 多进程任务队列：worker 进程从中取任务
task_queue = None  # mp.Queue，在 main 中初始化
# 保存所有 worker 进程引用，用于优雅退出
_worker_processes = []

# 每次最多处理的 sub-query 数量，防止内存溢出
MAX_BATCH_SUBQUERIES = 64
# 每次最多处理的 doc 数量（用于 rerank），防止内存溢出
MAX_BATCH_DOCS = 512


# ==========================================
# 1. 基础配置与模型加载函数
# ==========================================

def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """
    Qwen 官方推荐的 last_token_pool：
    - 如果是左 padding：直接取最后一个位置的 hidden_state
    - 否则根据 attention_mask 计算每个样本的实际长度，再取最后一个非 padding token

    仅用于 transformers 后端（Qwen 模型）。
    """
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


def get_device(use_gpu, gpu_id):
    if use_gpu and torch.cuda.is_available():
        num_gpu = torch.cuda.device_count()
        if gpu_id < 0 or gpu_id >= num_gpu:
            print(f"[警告] 指定的 GPU_ID={gpu_id} 超出当前可用 GPU 数量 {num_gpu}，自动切换到 CPU。")
            return torch.device("cpu")
        device = torch.device(f"cuda:{gpu_id}")
        print(f"使用设备: {device}（总 GPU 数量: {num_gpu}）")
        return device
    else:
        if use_gpu and not torch.cuda.is_available():
            print("[警告] 设置了 USE_GPU_ON=True，但未检测到可用 GPU，自动切换到 CPU。")
        device = torch.device("cpu")
        print(f"使用设备: {device}")
        return device


class CombinedInference:
    """统一的推理类，支持两种模型后端：

    - ``model_backend="transformers"``: 使用 HuggingFace transformers 加载 Qwen 系列模型
      （Embedding 模型 + 可选的 Reranker 因果 LM 模型）
    - ``model_backend="sentence_transformers"``: 使用 sentence-transformers 加载 BGE 等模型
      （Embedding 用 SentenceTransformer，Reranker 用 CrossEncoder）
    """

    def __init__(self, emb_model_path, rerank_model_path, device, use_rerank=False,
                 model_backend="transformers"):
        """
        Args:
            emb_model_path: Embedding 模型路径
            rerank_model_path: Reranker 模型路径（use_rerank=True 时必须）
            device: torch.device
            use_rerank: 是否加载 Reranker 模型
            model_backend: "transformers" 或 "sentence_transformers"
        """
        if model_backend not in ("transformers", "sentence_transformers"):
            raise ValueError(f"不支持的 model_backend: {model_backend}，可选: transformers, sentence_transformers")

        self.device = device
        self.use_rerank = use_rerank
        self.model_backend = model_backend

        if model_backend == "transformers":
            self._init_transformers_backend(emb_model_path, rerank_model_path)
        else:
            self._init_sentence_transformers_backend(emb_model_path, rerank_model_path)

    # ==================== transformers 后端 ====================

    def _init_transformers_backend(self, emb_model_path, rerank_model_path):
        """加载 Qwen 系列模型（transformers）"""
        # --- 加载 Embedding 模型 ---
        print(f"[transformers] Loading Embedding Model: {emb_model_path}")
        self.emb_tokenizer = AutoTokenizer.from_pretrained(emb_model_path, trust_remote_code=True, padding_side="left")
        self.emb_model = AutoModel.from_pretrained(emb_model_path, trust_remote_code=True).to(self.device).eval()

        # --- 加载 Reranker 模型（可选）---
        if self.use_rerank:
            print(f"[transformers] Loading Reranker Model: {rerank_model_path}")
            self.rerank_tokenizer = AutoTokenizer.from_pretrained(rerank_model_path, trust_remote_code=True, use_fast=False,
                                                                  padding_side='left')
            self.rerank_model = AutoModelForCausalLM.from_pretrained(
                rerank_model_path,
                trust_remote_code=True,
                torch_dtype=torch.float16,
                attn_implementation="flash_attention_2"
            ).to(self.device).eval()

            self.token_false_id = self.rerank_tokenizer.convert_tokens_to_ids("no")
            self.token_true_id = self.rerank_tokenizer.convert_tokens_to_ids("yes")
            self.rerank_prefix = "<Instruct>"
            self.rerank_suffix = "<Yes>"

            # 标记 sentence_transformers 特有属性为 None
            self._st_reranker = None
        else:
            print("Reranker Model not loaded (use_rerank=False)")
            self.rerank_model = None
            self.rerank_tokenizer = None
            self._st_reranker = None

        # 标记 sentence_transformers 特有属性为 None
        self._st_embedder = None

    # ==================== sentence_transformers 后端 ====================

    def _init_sentence_transformers_backend(self, emb_model_path, rerank_model_path):
        """加载 sentence-transformers 模型（BGE 等）"""
        from sentence_transformers import SentenceTransformer

        # --- 加载 Embedding 模型 ---
        print(f"[sentence_transformers] Loading Embedding Model: {emb_model_path}")
        self._st_embedder = SentenceTransformer(emb_model_path, device=self.device)

        # --- 加载 Reranker 模型（可选）---
        if self.use_rerank:
            from sentence_transformers import CrossEncoder
            print(f"[sentence_transformers] Loading Reranker Model: {rerank_model_path}")
            self._st_reranker = CrossEncoder(rerank_model_path, device=self.device)
        else:
            print("Reranker Model not loaded (use_rerank=False)")
            self._st_reranker = None

        # 标记 transformers 特有属性为 None
        self.emb_tokenizer = None
        self.emb_model = None
        self.rerank_tokenizer = None
        self.rerank_model = None

    # ==================== Embedding 接口 ====================

    @torch.no_grad()
    def get_embedding(self, text):
        """获取文本的 embedding，支持单个 str 或 List[str]。

        - 单个 str: 返回 List[float]（1D）
        - List[str]: 返回 List[List[float]]（2D）
        """
        is_single = isinstance(text, str)
        if is_single:
            texts = [text]
        else:
            texts = [str(t) if not isinstance(t, str) else t for t in text]

        if self.model_backend == "transformers":
            result = self._get_embedding_transformers(texts)
        else:
            result = self._get_embedding_sentence_transformers(texts)

        if is_single:
            return result[0].tolist() if isinstance(result, np.ndarray) else result[0]
        else:
            return result.tolist() if isinstance(result, np.ndarray) else result

    def _get_embedding_transformers(self, texts):
        """transformers 后端的 embedding 计算（Qwen 模型）"""
        inputs = self.emb_tokenizer(texts, return_tensors="pt", truncation=True, padding=True, max_length=2048).to(
            self.device)
        outputs = self.emb_model(**inputs, use_cache=False)
        emb = last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
        emb = F.normalize(emb, p=2, dim=-1)
        return emb.cpu().numpy()

    def _get_embedding_sentence_transformers(self, texts):
        """sentence_transformers 后端的 embedding 计算（BGE 等模型）"""
        # SentenceTransformer.encode 内置了 pooling 和 normalize
        embeddings = self._st_embedder.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings  # np.ndarray, shape (batch, dim)

    # ==================== Rerank 接口 — 单样本 ====================

    @torch.no_grad()
    def compute_rerank_scores(self, query, docs, instruction="Given the user query, retrieval the relevant passages"):
        if not self.use_rerank:
            raise RuntimeError("Rerank model is not loaded. Set use_rerank=True when initializing CombinedInference.")

        if self.model_backend == "transformers":
            return self._compute_rerank_scores_transformers(query, docs, instruction)
        else:
            return self._compute_rerank_scores_sentence_transformers(query, docs, instruction)

    def _compute_rerank_scores_transformers(self, query, docs, instruction):
        """transformers 后端的 rerank（Qwen 因果 LM）"""
        pairs = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}" for doc in docs]

        prefix_ids = self.rerank_tokenizer.encode(self.rerank_prefix, add_special_tokens=False)
        suffix_ids = self.rerank_tokenizer.encode(self.rerank_suffix, add_special_tokens=False)

        encoded = self.rerank_tokenizer(pairs, padding=False, truncation=True,
                                        max_length=2048 - len(prefix_ids) - len(suffix_ids))
        input_ids = [prefix_ids + ids + suffix_ids for ids in encoded['input_ids']]
        inputs = self.rerank_tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(self.device)

        logits = self.rerank_model(**inputs).logits[:, -1, :]
        true_vector = logits[:, self.token_true_id]
        false_vector = logits[:, self.token_false_id]

        batch_scores = torch.stack([false_vector, true_vector], dim=1)
        probs = torch.nn.functional.softmax(batch_scores, dim=1)
        return probs[:, 1].cpu().tolist()  # 返回 "yes" 的概率

    def _compute_rerank_scores_sentence_transformers(self, query, docs, instruction):
        """sentence_transformers 后端的 rerank（CrossEncoder）"""
        # CrossEncoder 输入为 [[query, doc], ...] 的 pair 列表
        pairs = [[query, doc] for doc in docs]
        scores = self._st_reranker.predict(pairs, show_progress_bar=False)
        # scores 是 float32 的 list/np.ndarray，转为 Python float list
        if isinstance(scores, np.ndarray):
            return scores.tolist()
        return list(scores)

    # ==================== Rerank 接口 — 批量 ====================

    @torch.no_grad()
    def batch_compute_rerank_scores(self, queries_docs_list, instruction="Given the user query, retrieval the relevant passages"):
        """批量版本的 rerank：每个 query 有自己的 docs 列表。

        Args:
            queries_docs_list: List[Tuple(query, docs)]，每个元素是一个 (query, [doc1, doc2, ...]) 元组

        Returns:
            List[List[float]]：每个 query 的 docs 对应的 rerank scores
        """
        if not self.use_rerank:
            raise RuntimeError("Rerank model is not loaded. Set use_rerank=True when initializing CombinedInference.")

        if not queries_docs_list:
            return []

        if self.model_backend == "transformers":
            return self._batch_compute_rerank_scores_transformers(queries_docs_list, instruction)
        else:
            return self._batch_compute_rerank_scores_sentence_transformers(queries_docs_list, instruction)

    def _batch_compute_rerank_scores_transformers(self, queries_docs_list, instruction):
        """transformers 后端的批量 rerank"""
        # 展开所有 (query, doc) 对
        all_pairs = []
        doc_counts = []  # 记录每个 query 有多少个 docs
        for query, docs in queries_docs_list:
            pairs = [f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}" for doc in docs]
            all_pairs.extend(pairs)
            doc_counts.append(len(docs))

        prefix_ids = self.rerank_tokenizer.encode(self.rerank_prefix, add_special_tokens=False)
        suffix_ids = self.rerank_tokenizer.encode(self.rerank_suffix, add_special_tokens=False)

        # 分块处理，防止内存溢出
        all_scores = []
        num_rerank_chunks = (len(all_pairs) + MAX_BATCH_DOCS - 1) // MAX_BATCH_DOCS
        print(f"[DEBUG batch_compute_rerank_scores] rerank总分块数: {num_rerank_chunks} | 每块大小: {MAX_BATCH_DOCS}")
        for i in range(0, len(all_pairs), MAX_BATCH_DOCS):
            chunk_pairs = all_pairs[i:i + MAX_BATCH_DOCS]
            print(f"[DEBUG batch_compute_rerank_scores]   rerank chunk {i//MAX_BATCH_DOCS + 1}/{num_rerank_chunks}, 大小: {len(chunk_pairs)}")
            encoded = self.rerank_tokenizer(chunk_pairs, padding=False, truncation=True,
                                            max_length=2048 - len(prefix_ids) - len(suffix_ids))
            input_ids = [prefix_ids + ids + suffix_ids for ids in encoded['input_ids']]
            inputs = self.rerank_tokenizer.pad({"input_ids": input_ids}, padding=True, return_tensors="pt").to(self.device)

            logits = self.rerank_model(**inputs).logits[:, -1, :]
            true_vector = logits[:, self.token_true_id]
            false_vector = logits[:, self.token_false_id]

            batch_scores = torch.stack([false_vector, true_vector], dim=1)
            probs = torch.nn.functional.softmax(batch_scores, dim=1)
            all_scores.extend(probs[:, 1].cpu().tolist())

        # 按 query 分组返回
        results = []
        idx = 0
        for count in doc_counts:
            results.append(all_scores[idx:idx + count])
            idx += count
        return results

    def _batch_compute_rerank_scores_sentence_transformers(self, queries_docs_list, instruction):
        """sentence_transformers 后端的批量 rerank（CrossEncoder）"""
        # 展开所有 (query, doc) 对
        all_pairs = []
        doc_counts = []
        for query, docs in queries_docs_list:
            pairs = [[query, doc] for doc in docs]
            all_pairs.extend(pairs)
            doc_counts.append(len(docs))

        # CrossEncoder 分块处理
        all_scores = []
        for i in range(0, len(all_pairs), MAX_BATCH_DOCS):
            chunk_pairs = all_pairs[i:i + MAX_BATCH_DOCS]
            scores = self._st_reranker.predict(chunk_pairs, show_progress_bar=False)
            if isinstance(scores, np.ndarray):
                all_scores.extend(scores.tolist())
            else:
                all_scores.extend(scores)

        # 按 query 分组返回
        results = []
        idx = 0
        for count in doc_counts:
            results.append(all_scores[idx:idx + count])
            idx += count
        return results

    # ==================== 相似度计算接口 ====================

    @torch.no_grad()
    def batch_compute_similarity(self, solution_strs, ground_truths):
        """批量计算 solution_str 与 ground_truth 的余弦相似度。

        Args:
            solution_strs: List[str]，模型生成的分解结果
            ground_truths: List[str]，标准答案

        Returns:
            List[float]: 每对文本的余弦相似度，范围 [0, 1]
        """
        if not solution_strs:
            return []

        all_scores = []
        # 分块处理，防止内存溢出
        for i in range(0, len(solution_strs), MAX_BATCH_SUBQUERIES):
            chunk_sol = solution_strs[i:i + MAX_BATCH_SUBQUERIES]
            chunk_gt = ground_truths[i:i + MAX_BATCH_SUBQUERIES]

            # 用已有的 get_embedding 批量获取向量（返回 List[List[float]]）
            emb_sol = np.array(self.get_embedding(chunk_sol))
            emb_gt = np.array(self.get_embedding(chunk_gt))

            # 余弦相似度（embedding 已在 get_embedding 中 L2 归一化）
            chunk_scores = (emb_sol * emb_gt).sum(axis=1)
            all_scores.extend(chunk_scores.tolist())

        # 裁剪到 [0, 1]，处理浮点精度问题
        return [float(max(0.0, min(1.0, s))) for s in all_scores]


# ==========================================
# 2. 本地检索类
# ==========================================

class ToolRetrieverModel(object):
    def __init__(self, kb_data, embed_text_func, cache_dir=None):
        self.metadatas = []
        self.embed_text = embed_text_func
        self.init_retriever(kb_data, cache_dir=cache_dir)

    def init_retriever(self, data, cache_dir=None):
        """
        初始化本地知识库。
        当 cache_dir 指定时，从预计算的 embeddings.npy 和 metadatas.json 加载；
        否则在线计算 embedding。
        """
        self.db_vectors = []
        self.metadatas = []

        if cache_dir and os.path.isdir(cache_dir):
            emb_path = os.path.join(cache_dir, "embeddings.npy")
            meta_path = os.path.join(cache_dir, "metadatas.json")
            if os.path.isfile(emb_path) and os.path.isfile(meta_path):
                t_start = time.time()
                self.db_vectors = np.load(emb_path)
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.metadatas = json.load(f)
                elapsed = time.time() - t_start
                print(f"[缓存加载] 从 {cache_dir} 加载 {len(self.metadatas)} 条记录，"
                      f"embedding dim={self.db_vectors.shape[1]}，耗时 {elapsed:.1f}s")
                return len(self.metadatas)
            else:
                print(f"[WARNING] 缓存目录 {cache_dir} 中未找到 embeddings.npy/metadatas.json，回退到在线计算")

        # ---- 以下为原有在线计算逻辑 ----
        # Step 1: 收集有效文本和元数据
        valid_texts = []
        for _, row in data.iterrows():
            text = row["tool_description"]
            if not isinstance(text, str) or not text.strip():
                continue
            valid_texts.append(text)
            self.metadatas.append({
                "tool_en_name": row["tool_en_name"],
                "tool_description": text
            })

        # Step 2: 分块批量计算 embedding，防止大知识库 OOM
        batch_size = 64
        for i in tqdm(range(0, len(valid_texts), batch_size)):
            chunk = valid_texts[i:i + batch_size]
            embeddings = self.embed_text(chunk)
            self.db_vectors.extend(embeddings)

        total = len(self.metadatas)
        skipped = len(data) - total
        if skipped > 0:
            print(f"[WARNING] 跳过 {skipped} 条空/non-str tool_description 记录")

        # 转成数组
        self.db_vectors = np.array(self.db_vectors)
        print(f"向量存储大小={sys.getsizeof(self.db_vectors) / (1024 ** 2):.4f} MB")
        print(f"元数据存储大小={sys.getsizeof(self.metadatas) / (1024 ** 2):.4f} MB")
        return len(self.metadatas)

    def search(self, query, k=20):
        """单个 query 的搜索"""
        query_vector = self.embed_text(query)
        # 计算相似度
        scores = query_vector @ self.db_vectors.T
        if isinstance(scores, float):
            scores = [scores]
        sorted_index_lst = np.argsort(scores)[::-1][:k]

        recall_items = []
        for idx in sorted_index_lst:
            item = self.metadatas[idx].copy()
            item["score"] = round(float(scores[idx]), 6)
            recall_items.append(item)

        return recall_items

    def batch_search(self, queries, k=20):
        """批量 query 的搜索，返回每个 query 的 top-k 结果"""
        # queries: List[str]，返回 List[List[recall_item]]
        query_vectors = self.embed_text(queries)  # List[List[float]]
        # 批量计算相似度矩阵: (num_queries, num_docs)
        query_matrix = np.array(query_vectors)
        score_matrix = query_matrix @ self.db_vectors.T  # (num_queries, num_docs)

        results = []
        for scores in score_matrix:
            sorted_index_lst = np.argsort(scores)[::-1][:k]
            recall_items = []
            for idx in sorted_index_lst:
                item = self.metadatas[idx].copy()
                item["score"] = round(float(scores[idx]), 6)
                recall_items.append(item)
            results.append(recall_items)
        return results


# ==========================================
# 3. 主执行流程
# ==========================================
def run_signle_task_pipeline(query_text, local_retriever, engine):
    print(f"\n[Step 1 & 2] Retrieving Top-20 from Local DB for Query: {query_text}")
    search_hits = local_retriever.search(query_text, k=20)

    if not search_hits:
        print("No results found in Local DB.")
        return []

    # 准备 Rerank 数据
    candidate_names = [hit.get("tool_en_name") for hit in search_hits]
    candidate_descs = [hit.get("tool_description") for hit in search_hits]
    emb_scores = [hit.get("score") for hit in search_hits]

    # 根据 use_rerank 决定是否使用 rerank 模型
    if engine.use_rerank:
        print(f"[Step 3] Reranking {len(candidate_names)} candidates...")
        rerank_scores = engine.compute_rerank_scores(query_text, candidate_descs)
    else:
        rerank_scores = emb_scores  # 不使用 rerank 时，使用 embedding 分数

    # 结果组合与排序
    final_results = []
    for name, desc, e_score, r_score in zip(candidate_names, candidate_descs, emb_scores, rerank_scores):
        final_results.append({
            "tool_name": name,
            "description": desc[:100] + "..." if len(desc) > 100 else desc,
            "emb_score": round(e_score, 4),
            "rerank_score": round(r_score, 4)
        })

    # 按 Rerank 分数倒序排列
    final_results.sort(key=lambda x: x["rerank_score"], reverse=True)

    return final_results[:final_top_k]

def run_pipeline(query_text, local_retriever, engine, final_top_k):
    #  多任务
    if "<br>" in query_text:
        query_list = query_text.split("<br>")
    else:
        query_list = [query_text]

    combine_final_results = []
    for sub_query_text in query_list:
        final_results = run_signle_task_pipeline(sub_query_text, local_retriever, engine)
        combine_final_results.append(final_results)

    tool_results_tasks_final = []
    tool_results_tasks_final_details = []
    max_rank = max(len(lst) for lst in combine_final_results)
    seen_pred_tools = set()
    for current_rank in range(max_rank):
        for task_tools_list in combine_final_results:
            if current_rank < len(task_tools_list):
                tool_name = task_tools_list[current_rank]["tool_name"]
                if tool_name not in seen_pred_tools:
                    tool_results_tasks_final.append(tool_name)
                    tool_results_tasks_final_details.append(task_tools_list[current_rank])
                    seen_pred_tools.add(tool_name)
                    if len(tool_results_tasks_final) >= final_top_k:
                        break
        if len(tool_results_tasks_final) >= final_top_k:
            break

    return tool_results_tasks_final[:final_top_k]


# ==========================================
# 4. 批量处理流程（用于 batch API）
# ==========================================

def batch_run_pipeline(solution_strs_with_br, local_retriever, engine, final_top_k):
    """批量版本的 run_pipeline。

    处理多个样本，每个样本有多个 sub-task，返回每个样本的 top-k 工具列表。

    Args:
        solution_strs_with_br: List[str]，每个样本的 solution_str（包含 <br> 分割的多个任务）
        local_retriever: ToolRetrieverModel 实例
        engine: CombinedInference 实例
        final_top_k: int（每个 sub-task 返回的 top-k）

    Returns:
        tuple: (sample_task_ranges, all_task_topk_tools)
            - sample_task_ranges: List[Tuple(start_idx, end_idx)]，每个样本的 sub-task 在扁平列表中的范围
            - all_task_topk_tools: List[List[str]]，每个 sub-task 的 top-k 工具名列表（按 sample_task_ranges 顺序）
    """
    if not solution_strs_with_br:
        return [], []

    # Step 1: 解析所有样本的 sub-tasks，扁平化
    sample_task_ranges = []  # List[Tuple(start_idx, end_idx)]
    all_sub_queries = []     # 扁平化的所有 sub-task 查询

    for sol_str in solution_strs_with_br:
        sub_tasks = sol_str.split("<br>") if "<br>" in sol_str else [sol_str]
        start_idx = len(all_sub_queries)
        end_idx = start_idx + len(sub_tasks)
        sample_task_ranges.append((start_idx, end_idx))
        all_sub_queries.extend(sub_tasks)

    if not all_sub_queries:
        return [(0, 0)] * len(solution_strs_with_br), []

    # Step 2: 分块批量搜索，防止内存溢出
    all_search_hits = []
    num_embed_chunks = (len(all_sub_queries) + MAX_BATCH_SUBQUERIES - 1) // MAX_BATCH_SUBQUERIES
    print(f"[DEBUG batch_run_pipeline] embedding分块数: {num_embed_chunks} | 每块大小: {MAX_BATCH_SUBQUERIES}")
    for i in range(0, len(all_sub_queries), MAX_BATCH_SUBQUERIES):
        chunk_queries = all_sub_queries[i:i + MAX_BATCH_SUBQUERIES]
        print(f"[DEBUG batch_run_pipeline]   embedding chunk {i//MAX_BATCH_SUBQUERIES + 1}/{num_embed_chunks}, 大小: {len(chunk_queries)}")
        chunk_hits = local_retriever.batch_search(chunk_queries, k=20)
        all_search_hits.extend(chunk_hits)

    # Step 3: 准备批量 rerank 数据
    queries_docs = []
    for i, hits in enumerate(all_search_hits):
        docs = [hit.get("tool_description", "") for hit in hits] if hits else []
        queries_docs.append((all_sub_queries[i], docs))

    # Step 4: 批量 rerank（已经内置分块处理）
    if engine.use_rerank:
        print(f"[DEBUG batch_run_pipeline] 开始批量rerank, queries_docs数量: {len(queries_docs)}")
        all_rerank_scores = engine.batch_compute_rerank_scores(queries_docs)
        print(f"[DEBUG batch_run_pipeline] rerank完成, 返回scores数量: {len(all_rerank_scores)}")
    else:
        all_rerank_scores = [
            [hit.get("score", 0.0) for hit in hits]
            for hits in all_search_hits
        ]

    # Step 5: 组合每个 sub-task 的 top-k 结果
    all_task_topk_tools = []  # List[List[str]]，每个 sub-task 的 top-k 工具名列表
    for i, hits in enumerate(all_search_hits):
        if not hits:
            all_task_topk_tools.append([])
            continue

        rerank_scores = all_rerank_scores[i]
        emb_scores = [hit.get("score", 0.0) for hit in hits]
        tool_names = [hit.get("tool_en_name", "") for hit in hits]
        tool_descs = [hit.get("tool_description", "") for hit in hits]

        combined = [
            {
                "tool_name": name,
                "description": desc[:100] + "..." if len(desc) > 100 else desc,
                "emb_score": round(e_score, 4),
                "rerank_score": round(r_score, 4)
            }
            for name, desc, e_score, r_score in zip(tool_names, tool_descs, emb_scores, rerank_scores)
        ]
        combined.sort(key=lambda x: x["rerank_score"], reverse=True)
        # 只保留 top-final_k 个工具名
        topk_names = [c["tool_name"] for c in combined[:final_top_k]]
        all_task_topk_tools.append(topk_names)

    return sample_task_ranges, all_task_topk_tools


def batch_run_pipeline_v2(solution_strs_with_br, local_retriever, engine, final_top_k):
    """v2版本的批量 run_pipeline。

    与 batch_run_pipeline 相同，但返回完整的 dict 信息（tool_name + emb_score + rerank_score + doc），
    而不是仅返回工具名列表。

    Args:
        solution_strs_with_br: List[str]，每个样本的 solution_str（包含 <br> 分割的多个任务）
        local_retriever: ToolRetrieverModel 实例
        engine: CombinedInference 实例
        final_top_k: int（每个 sub-task 返回的 top-k）

    Returns:
        tuple: (sample_task_ranges, all_task_topk_dicts)
            - sample_task_ranges: List[Tuple(start_idx, end_idx)]
            - all_task_topk_dicts: List[List[dict]]，每个 sub-task 的 top-k 结果列表，每个 dict 包含
              tool_name, emb_score, rerank_score, doc
    """
    if not solution_strs_with_br:
        return [], []

    # Step 1: 解析所有样本的 sub-tasks，扁平化
    sample_task_ranges = []
    all_sub_queries = []
    for sol_str in solution_strs_with_br:
        sub_tasks = sol_str.split("<br>") if "<br>" in sol_str else [sol_str]
        start_idx = len(all_sub_queries)
        end_idx = start_idx + len(sub_tasks)
        sample_task_ranges.append((start_idx, end_idx))
        all_sub_queries.extend(sub_tasks)

    if not all_sub_queries:
        return [(0, 0)] * len(solution_strs_with_br), []

    # Step 2: 分块批量搜索
    all_search_hits = []
    for i in range(0, len(all_sub_queries), MAX_BATCH_SUBQUERIES):
        chunk_queries = all_sub_queries[i:i + MAX_BATCH_SUBQUERIES]
        chunk_hits = local_retriever.batch_search(chunk_queries, k=20)
        all_search_hits.extend(chunk_hits)

    # Step 3: 准备批量 rerank 数据
    queries_docs = []
    for i, hits in enumerate(all_search_hits):
        docs = [hit.get("tool_description", "") for hit in hits] if hits else []
        queries_docs.append((all_sub_queries[i], docs))

    # Step 4: 批量 rerank
    if engine.use_rerank:
        all_rerank_scores = engine.batch_compute_rerank_scores(queries_docs)
    else:
        all_rerank_scores = [
            [hit.get("score", 0.0) for hit in hits]
            for hits in all_search_hits
        ]

    # Step 5: 组合每个 sub-task 的 top-k 结果（返回完整 dict）
    all_task_topk_dicts = []
    for i, hits in enumerate(all_search_hits):
        if not hits:
            all_task_topk_dicts.append([])
            continue

        rerank_scores = all_rerank_scores[i]
        emb_scores = [hit.get("score", 0.0) for hit in hits]
        tool_names = [hit.get("tool_en_name", "") for hit in hits]
        tool_descs = [hit.get("tool_description", "") for hit in hits]

        combined = [
            {"tool_name": name, "emb_score": round(e_score, 4),
             "rerank_score": round(r_score, 4), "doc": desc}
            for name, desc, e_score, r_score
            in zip(tool_names, tool_descs, emb_scores, rerank_scores)
        ]
        combined.sort(key=lambda x: x["rerank_score"], reverse=True)
        all_task_topk_dicts.append(combined[:final_top_k])

    return sample_task_ranges, all_task_topk_dicts


@app.route("/v1/tool_call/predict", methods=["GET", "POST"])
def json_request():
    data = json.loads(request.data)
    test_query = data["query"]
    final_top_k = data.get("final_top_k", 10)

    # 创建 Pipe 用于接收 worker 的返回结果
    parent_conn, child_conn = mp.Pipe(duplex=False)
    task_queue.put((child_conn, 'single', test_query, final_top_k))
    result = parent_conn.recv()
    parent_conn.close()

    if result is None:
        return jsonify({"error": "worker processing failed"}), 500
    return jsonify(result)


@app.route("/v1/tool_call/batch_predict", methods=["POST"])
def batch_predict():
    """批量版本的 tool recall 接口。

    输入: {
        "items": [
            {
                "solution_str": "task1<br>task2<br>task3",  # 包含 <br> 分割的多个子任务
                "final_top_k": 15
            },
            ...
        ]
    }

    处理: 通过任务队列分发给 worker 进程做批量 embedding + rerank
    输出: {
        "results": [  // 每个样本的 top-k 工具名列表
            ["tool_a", "tool_b", ...],  // sample 0
            ["tool_c", "tool_d", ...],  // sample 1
            ...
        ]
    }
    """
    try:
        req_data = request.get_json()
        items = req_data.get("items", [])

        _log(f"[batch_predict] 调用到达 | items数量: {len(items)}")

        if not items:
            return jsonify({"results": []})

        # 解析数据
        solution_strs = []
        final_top_k = 10

        for item in items:
            sol = item.get("solution_str", "")
            solution_strs.append(sol)
            final_top_k = item.get("final_top_k", final_top_k)

        total_subtasks = sum(len(s.split("<br>")) for s in solution_strs)
        _log(f"[batch_predict] 总sub-task数: {total_subtasks} | final_top_k: {final_top_k}")
        _log(f"[batch_predict] solution_strs长度分布: {[len(s) for s in solution_strs]}")

        # 通过 Pipe + 任务队列分发到 worker 进程
        parent_conn, child_conn = mp.Pipe(duplex=False)
        _log("[batch_predict] 任务已放入队列，等待 worker 处理...")
        task_queue.put((child_conn, 'batch', solution_strs, final_top_k))
        result = parent_conn.recv()
        parent_conn.close()

        if result is None:
            _log("[batch_predict] ERROR: worker 返回 None，处理失败")
            return jsonify({"error": "worker processing failed"}), 500

        _log("[batch_predict] worker 处理成功，开始组装结果")
        sample_task_ranges, all_task_topk_tools = result

        # 按 sample_task_ranges 重新组装成 per-sample 的结果
        results = []
        for (start_idx, end_idx) in sample_task_ranges:
            if start_idx == end_idx:
                results.append([])
            else:
                subtask_tools = [all_task_topk_tools[idx] for idx in range(start_idx, end_idx)]
                max_rank = max(len(lst) for lst in subtask_tools)
                seen = set()
                sample_result = []
                for rank in range(max_rank):
                    for tools in subtask_tools:
                        if rank < len(tools):
                            name = tools[rank]
                            if name not in seen:
                                seen.add(name)
                                sample_result.append(name)
                                if len(sample_result) >= final_top_k:
                                    break
                    if len(sample_result) >= final_top_k:
                        break
                results.append(sample_result)

        _log(f"[batch_predict] 返回 {len(results)} 条结果")
        return jsonify({"results": results})
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        _log(f"[batch_predict] 未捕获异常: {e}\n{tb}")
        return jsonify({"error": f"server error: {e}"}), 500


@app.route("/v2/tool_call/batch_predict", methods=["POST"])
def batch_predict_v2():
    """v2版本的批量 tool recall 接口，返回完整信息。

    输入: 与 /v1/tool_call/batch_predict 相同
        {
            "items": [
                {
                    "solution_str": "task1<br>task2<br>task3",
                    "final_top_k": 15
                },
                ...
            ]
        }

    输出: {
        "results": [
            [
                {"tool_name": "xxx", "emb_score": 0.85, "rerank_score": 0.92, "doc": "..."},
                ...
            ],
            ...
        ]
    }
    """
    try:
        req_data = request.get_json()
        items = req_data.get("items", [])

        _log(f"[batch_predict_v2] 调用到达 | items: {len(items)}")
        if not items:
            return jsonify({"results": []})

        solution_strs = []
        final_top_k = 10
        for item in items:
            sol = item.get("solution_str", "")
            solution_strs.append(sol)
            final_top_k = item.get("final_top_k", final_top_k)

        total_subtasks = sum(len(s.split("<br>")) for s in solution_strs)
        _log(f"[batch_predict_v2] 总sub-task数: {total_subtasks} | final_top_k: {final_top_k}")
        _log(f"[batch_predict_v2] solution_strs长度分布: {[len(s) for s in solution_strs]}")

        parent_conn, child_conn = mp.Pipe(duplex=False)
        _log("[batch_predict_v2] 任务已放入队列，等待 worker 处理...")
        task_queue.put((child_conn, 'batch_v2', solution_strs, final_top_k))
        result = parent_conn.recv()
        parent_conn.close()

        if result is None:
            _log("[batch_predict_v2] ERROR: worker 返回 None，处理失败")
            return jsonify({"error": "worker processing failed"}), 500

        _log("[batch_predict_v2] worker 处理成功，开始组装结果")
        sample_task_ranges, all_task_topk_dicts = result
        results = []
        for (start_idx, end_idx) in sample_task_ranges:
            if start_idx == end_idx:
                results.append([])
            else:
                subtask_dicts = [all_task_topk_dicts[idx] for idx in range(start_idx, end_idx)]
                max_rank = max(len(lst) for lst in subtask_dicts)
                seen = set()
                sample_result = []
                for rank in range(max_rank):
                    for tools in subtask_dicts:
                        if rank < len(tools):
                            d = tools[rank]
                            name = d["tool_name"]
                            if name not in seen:
                                seen.add(name)
                                sample_result.append(d)
                                if len(sample_result) >= final_top_k:
                                    break
                    if len(sample_result) >= final_top_k:
                        break
                results.append(sample_result)

        _log(f"[batch_predict_v2] 返回 {len(results)} 条结果")
        return jsonify({"results": results})
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        _log(f"[batch_predict_v2] 未捕获异常: {e}\n{tb}")
        return jsonify({"error": f"server error: {e}"}), 500


@app.route("/v1/tool_call/batch_compute_similarity", methods=["POST"])
def batch_compute_similarity():
    """批量相似度计算接口。

    复用已加载的 Embedding 模型，计算 solution_str 与 ground_truth 的余弦相似度。

    输入: {
        "items": [
            {"solution_str": "打开蓝牙<br>关闭wifi", "ground_truth": "打开蓝牙<br>关闭wifi"},
            ...
        ]
    }

    输出: {
        "scores": [1.0, 0.8523, ...]
    }
    """
    try:
        req_data = request.get_json()
        items = req_data.get("items", [])

        _log(f"[batch_compute_similarity] 调用到达 | items: {len(items)}")
        if not items:
            return jsonify({"scores": []})

        solution_strs = [it["solution_str"] for it in items]
        ground_truths = [it["ground_truth"] for it in items]

        _log(f"[batch_compute_similarity] solution_strs长度: {[len(s) for s in solution_strs]}")
        _log(f"[batch_compute_similarity] ground_truths长度: {[len(g) for g in ground_truths]}")

        # 通过 Pipe + 任务队列分发到 worker 进程
        parent_conn, child_conn = mp.Pipe(duplex=False)
        _log("[batch_compute_similarity] 任务已放入队列，等待 worker 处理...")
        task_queue.put((child_conn, 'similarity', solution_strs, ground_truths))
        result = parent_conn.recv()
        parent_conn.close()

        if result is None:
            _log("[batch_compute_similarity] ERROR: worker 返回 None，处理失败")
            return jsonify({"error": "worker processing failed"}), 500

        _log(f"[batch_compute_similarity] 返回 {len(result)} 条相似度分数")
        return jsonify({"scores": result})
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        _log(f"[batch_compute_similarity] 未捕获异常: {e}\n{tb}")
        return jsonify({"error": f"server error: {e}"}), 500


# ==========================================
# Flask 全局异常处理器（兜底）
# ==========================================
@app.errorhandler(Exception)
def handle_global_exception(e):
    import traceback
    tb = traceback.format_exc()
    _log(f"[FLASK ERROR] 全局异常处理器捕获: {e}\n{tb}")
    return jsonify({"error": f"internal server error: {e}"}), 500


def gpu_worker(gpu_id, task_queue, emb_model_path, rerank_model_path, use_rerank, tool_api_path,
               ready_event, model_backend="transformers", embed_cache_dir=None):
    """多进程 worker：在指定 GPU 上加载模型，然后循环处理任务。

    每个 worker 进程独占一张 GPU，模型加载完成后进入任务处理循环。
    通过 task_queue 接收 (conn, task_type, ...) 元组，通过 conn（Pipe 的一端）返回结果。
    加载完成后通过 ready_event 通知主进程。

    进程退出条件：收到 task_type == '__SHUTDOWN__'。
    """
    # 限制每个进程的 OpenMP 线程数，避免多进程线程爆炸
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"

    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    pid = os.getpid()
    print(f"[Worker-{pid}] 开始加载模型到 Device: {device} | backend={model_backend}")
    t_start = time.time()

    try:
        engine = CombinedInference(emb_model_path, rerank_model_path, device,
                                   use_rerank=use_rerank, model_backend=model_backend)
        # 每个 worker 独立加载知识库（避免跨进程传输大 DataFrame）
        # 当 embed_cache_dir 指定时，直接加载预计算的 embedding，不再需要 Excel
        if embed_cache_dir:
            local_retriever = ToolRetrieverModel(None, engine.get_embedding, cache_dir=embed_cache_dir)
        else:
            kb_data = pd.read_excel(tool_api_path, index_col=False)
            local_retriever = ToolRetrieverModel(kb_data, engine.get_embedding)
    except Exception as e:
        print(f"[Worker-{pid}] GPU {gpu_id} 加载失败: {e}")
        import traceback
        traceback.print_exc()
        ready_event.set()  # 加载失败也要通知，避免主进程死等
        sys.exit(1)

    elapsed = time.time() - t_start
    print(f"[Worker-{pid}] Device {device} 加载完成，耗时 {elapsed:.1f}s，等待任务...")
    ready_event.set()  # 通知主进程：本 worker 已就绪

    # 任务处理循环
    while True:
        try:
            task = task_queue.get()
            conn, task_type = task[0], task[1]

            if task_type == '__SHUTDOWN__':
                print(f"[Worker-{pid}] 收到退出信号，进程结束。")
                conn.send('ok')
                break

            # 记录任务上下文，方便出错时排查
            _log(f"[Worker-{pid}] 收到任务: type={task_type}")

            if task_type == 'single':
                _, _, query, final_top_k = task
                _log(f"[Worker-{pid}]   query长度: {len(query)} | final_top_k={final_top_k}")
                result = run_pipeline(query, local_retriever, engine, final_top_k)
                conn.send(result)

            elif task_type == 'batch':
                _, _, solution_strs, final_top_k = task
                _log(f"[Worker-{pid}]   batch任务: 样本数={len(solution_strs)} | final_top_k={final_top_k}")
                _log(f"[Worker-{pid}]   solution_strs长度分布: {[len(s) for s in solution_strs]}")
                sample_task_ranges, all_task_topk_tools = batch_run_pipeline(
                    solution_strs, local_retriever, engine, final_top_k
                )
                conn.send((sample_task_ranges, all_task_topk_tools))

            elif task_type == 'batch_v2':
                _, _, solution_strs, final_top_k = task
                _log(f"[Worker-{pid}]   batch_v2任务: 样本数={len(solution_strs)} | final_top_k={final_top_k}")
                _log(f"[Worker-{pid}]   solution_strs长度分布: {[len(s) for s in solution_strs]}")
                result = batch_run_pipeline_v2(
                    solution_strs, local_retriever, engine, final_top_k
                )
                conn.send(result)

            elif task_type == 'similarity':
                _, _, solution_strs, ground_truths = task
                _log(f"[Worker-{pid}]   similarity任务: 对数={len(solution_strs)}")
                _log(f"[Worker-{pid}]   solution_strs长度: {[len(s) for s in solution_strs]}")
                _log(f"[Worker-{pid}]   ground_truths长度: {[len(g) for g in ground_truths]}")
                scores = engine.batch_compute_similarity(solution_strs, ground_truths)
                conn.send(scores)

            else:
                _log(f"[Worker-{pid}] 未知任务类型: {task_type}")
                conn.send(None)

            _log(f"[Worker-{pid}] 任务 {task_type} 处理完成")

        except (EOFError, BrokenPipeError):
            print(f"[Worker-{pid}] 主进程连接断开，退出。")
            break
        except Exception as e:
            import traceback
            tb = traceback.format_exc()
            task_summary = task[:3] if len(task) >= 3 else list(task)  # 前3个元素
            _log(f"[Worker-{pid}] 任务处理异常: task_type={task_type if 'task_type' in dir() else 'unknown'} | error={e}")
            _log(f"[Worker-{pid}] traceback:\n{tb}")
            _log(f"[Worker-{pid}] task前3项: {[str(x)[:200] if isinstance(x, str) else type(x).__name__ for x in task_summary]}")
            try:
                conn.send(None)
            except Exception:
                _log(f"[Worker-{pid}] 无法通过 pipe 发送 None，pipe 可能已断开")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='local')
    parser.add_argument('--port', type=int, default=8020)
    parser.add_argument('--gpu_id', type=int, default=None,
                        help='指定使用的GPU编号。server模式下未指定时自动检测空闲GPU')
    parser.add_argument('--emb_model_path', type=str, default="/path/to")
    parser.add_argument('--tool_api_path', type=str, default="/path/to")

    parser.add_argument('--final_top_k', type=int, default=10)
    parser.add_argument('--rerank', action='store_true', help='是否加载并使用rerank模型（默认关闭）')
    parser.add_argument('--rerank_model_path', type=str, help='rerank模型路径')
    parser.add_argument('--num_workers', type=int, default=0,
                        help='使用的GPU worker数量（默认0表示使用所有检测到的空闲GPU）。'
                             '可限制实际使用的GPU数量，例如有8张空闲卡但只想用4张时设为4')
    parser.add_argument('--embed_cache_dir', type=str, default=None,
                        help='预计算的 embedding 缓存目录。指定后跳过在线生成 embedding，'
                             '直接从该目录加载 embeddings.npy 和 metadatas.json')
    parser.add_argument('--model_backend', type=str, default='transformers',
                        choices=['transformers', 'sentence_transformers'],
                        help='模型后端类型: transformers（Qwen系列）或 sentence_transformers（BGE系列）。'
                             '默认: transformers')
    args = parser.parse_args()

    # 参数非空校验
    if not args.emb_model_path or not args.emb_model_path.strip():
        print("[ERROR] emb_model_path 不能为空，请指定有效的Embedding模型路径")
        sys.exit(1)
    if not args.embed_cache_dir:
        if not args.tool_api_path or not args.tool_api_path.strip():
            print("[ERROR] tool_api_path 不能为空，请指定有效的工具API Excel文件路径（或通过 --embed_cache_dir 指定缓存目录）")
            sys.exit(1)

    print("")

    final_top_k =  args.final_top_k
    if args.embed_cache_dir:
        print(f"使用预计算 embedding 缓存: {args.embed_cache_dir}")
        kb_data = None  # 缓存模式下不需要 Excel
    else:
        print("Loading Local Knowledge Base...")
        kb_data = pd.read_excel(args.tool_api_path, index_col=False)

    if args.mode == "local":
        gpu_id = args.gpu_id if args.gpu_id is not None else 0
        device = f"cuda:{gpu_id}"
        engine = CombinedInference(args.emb_model_path, args.rerank_model_path, device,
                                   use_rerank=args.rerank, model_backend=args.model_backend)
        local_retriever = ToolRetrieverModel(kb_data, engine.get_embedding, cache_dir=args.embed_cache_dir)
        test_query = "然后帮我打开状态栏显示流量<br>再设置一个流量使用达到90%的提醒"
        run_pipeline(test_query, local_retriever, engine, final_top_k)
    else:
        # 多进程模式：必须用 spawn，fork 与 CUDA 不兼容
        mp.set_start_method('spawn', force=True)

        # 选择GPU：优先使用 --gpu_id 指定，否则自动检测空闲GPU
        if args.gpu_id is not None:
            selected_gpus = [args.gpu_id]
            num_workers = 1
            print(f"使用指定GPU: {args.gpu_id}，启动 1 个 worker 进程...")
        else:
            free_gpus = get_free_gpus()
            num_gpus = len(free_gpus)
            if num_gpus == 0:
                print("[ERROR] 没有可用的空闲GPU，程序退出")
                sys.exit(1)

            # 限制使用的 GPU 数量
            num_workers = args.num_workers if args.num_workers > 0 else num_gpus
            num_workers = min(num_workers, num_gpus)
            selected_gpus = free_gpus[:num_workers]

            print(f"检测到 {num_gpus} 张空闲GPU: {free_gpus}，使用前 {num_workers} 张: {selected_gpus}，启动 worker 进程（并行加载）...")

        # 初始化任务队列和就绪信号
        task_queue = mp.Queue()
        ready_events = [mp.Event() for _ in selected_gpus]

        # 启动 worker 进程（并行加载模型）
        overall_start = time.time()
        for gpu_id, ready_event in zip(selected_gpus, ready_events):
            p = mp.Process(
                target=gpu_worker,
                args=(gpu_id, task_queue,
                      args.emb_model_path, args.rerank_model_path, args.rerank,
                      args.tool_api_path, ready_event, args.model_backend, args.embed_cache_dir),
                name=f"GPU-Worker-{gpu_id}",
                daemon=True
            )
            p.start()
            _worker_processes.append(p)

        # 等待所有 worker 模型加载完成
        for i, ready_event in enumerate(ready_events):
            ready_event.wait()
        overall_elapsed = time.time() - overall_start
        print(f"所有 GPU worker 模型加载完成（耗时 {overall_elapsed:.1f}s）")

        # 注册退出清理：向所有 worker 发送退出信号
        def _cleanup_workers():
            for _ in _worker_processes:
                try:
                    parent_conn, child_conn = mp.Pipe(duplex=False)
                    task_queue.put((child_conn, '__SHUTDOWN__'))
                    parent_conn.recv(timeout=5)
                    parent_conn.close()
                except Exception:
                    pass
            for p in _worker_processes:
                p.join(timeout=10)
                if p.is_alive():
                    p.terminate()

        atexit.register(_cleanup_workers)

        # 模型全部就绪后再启动 Flask 服务
        app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
