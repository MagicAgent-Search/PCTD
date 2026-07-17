#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@FileName: merge.py
@Info    : 将 LoRA adapter 合并到基座模型并保存
"""

import os
import argparse
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


parser = argparse.ArgumentParser()
parser.add_argument('--pretrained_model_path', required=True, type=str, help='基座模型路径')
parser.add_argument('--lora_model_path', required=True, type=str, help='LoRA adapter 路径')
parser.add_argument('--merged_model_path', required=False, type=str, default='', help='合并后模型保存路径，默认为 {lora_model_path}/merged')
args = parser.parse_args()

if not args.merged_model_path:
    args.merged_model_path = os.path.join(args.lora_model_path, "merged")

print(f"基座模型: {args.pretrained_model_path}")
print(f"LoRA 模型: {args.lora_model_path}")
print(f"合并输出: {args.merged_model_path}")

# 检查是否已经合并过
if os.path.exists(os.path.join(args.merged_model_path, "config.json")):
    print(f"合并模型已存在，跳过合并: {args.merged_model_path}")
    exit(0)

# 合并 tokenizer
tokenizer = AutoTokenizer.from_pretrained(args.pretrained_model_path, use_fast=False, trust_remote_code=True)
tokenizer.save_pretrained(args.merged_model_path)

# 合并模型
pretrain_model = AutoModelForCausalLM.from_pretrained(
    args.pretrained_model_path,
    trust_remote_code=True,
    device_map="auto"
)
model = PeftModel.from_pretrained(pretrain_model, args.lora_model_path)
model_merge = model.merge_and_unload()
model_merge.save_pretrained(args.merged_model_path)
print(f"LoRA 合并完成，模型已保存至: {args.merged_model_path}")
