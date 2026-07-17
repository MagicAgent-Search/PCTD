#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@FileName: infer_planning_vllm.py
@Info    : 使用 vLLM 进行批量推理（适配 rl-model 数据格式）
"""

import os
import argparse
import json
from ast import literal_eval
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


parser = argparse.ArgumentParser()
parser.add_argument('--test_data_path', required=True, type=str, default='')
parser.add_argument('--test_data_outpath', required=True, type=str, default='')
parser.add_argument('--model_path', required=True, type=str, default='', help='模型路径（基座模型或已合并的 LoRA 模型）')
parser.add_argument('--max_length', required=False, type=int, default=4096, help='最大序列长度')
parser.add_argument('--max_new_tokens', required=False, type=int, default=2048, help='最大生成 token 数')
parser.add_argument('--tensor_parallel_size', required=False, type=int, default=1, help='GPU 数量')
args = parser.parse_args()
print(f"参数: {args}")


def read_json(input_file):
    """读取json格式文件"""
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def save_json(data, output_file):
    """保存json格式文件"""
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    test_data = read_json(args.test_data_path)
    print(f"测试集条数：{len(test_data)}")

    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False, trust_remote_code=True)
    tokenizer.pad_token = "<|endoftext|>"
    if tokenizer.eos_token != "<|im_end|>":
        print("修改 eos token")
        tokenizer.eos_token = "<|im_end|>"
    stop_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id is not None else None

    # 构造 prompt 列表：将 messages 通过 chat_template 转换为 prompt 字符串
    prompts = []
    for sample in test_data:
        messages = sample["messages"]
        if isinstance(messages, str):
            messages = literal_eval(messages)
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        prompts.append(prompt)

    # 初始化 vLLM
    print(f"加载 vLLM 模型: {args.model_path}")
    llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        max_model_len=args.max_length,
        tensor_parallel_size=args.tensor_parallel_size,
    )

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        stop_token_ids=stop_token_ids,
        skip_special_tokens=False,
    )

    print("开始 vLLM 批量推理...")
    outputs = llm.generate(prompts, sampling_params)

    # 解析结果
    for sample, output in zip(test_data, outputs):
        sample["predict"] = output.outputs[0].text

    save_json(test_data, args.test_data_outpath)
    print(f"推理完成，结果已保存至: {args.test_data_outpath}")
