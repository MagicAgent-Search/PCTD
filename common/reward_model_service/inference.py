# reward_model/inference.py
from typing import List, Dict
import sys
import torch
from utils import build_rm_input
from config import MAX_SEQ_LENGTH, SYSTEM_PROMPT

class RewardModel:
    def __init__(self, tokenizer, model, device):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        # 使用 device_map="auto" 时，不再手动管理单一 device
        # self.device = next(self.model.parameters()).device

    def score(
        self,
        query: str,
        response: str,
        history: List[Dict] = None,
    ) -> float:
        """
        单条打分接口，内部统一走 batch_score 路径保证一致性
        """
        items = [{"query": query, "response": response, "history": history or []}]
        scores = self.batch_score(items)
        return float(scores[0])

    def batch_score(
        self,
        items: List[Dict],
    ) -> List[float]:
        """
        批量打分
        items: [
          {"query": "...", "response": "...", "history": [...]},
          ...
        ]
        """
        texts = [
            build_rm_input(it["query"], it["response"], it.get("history"), SYSTEM_PROMPT)
            for it in items
        ]
        # print(texts)
        encoded = self.tokenizer(
            texts,
            max_length=MAX_SEQ_LENGTH,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        ).to(self.device)
        input_ids = encoded["input_ids"]
        attention_mask = encoded["attention_mask"]

        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            # print(f"logits dtype: {outputs.dtype}")  # 看看是不是 bfloat16
            scores = outputs.squeeze(-1).float().cpu().numpy().tolist()

        return [float(s) for s in scores]

    def score_plans(
        self,
        query: str,
        plans: List[str],
        history: List[Dict] = None,
    ) -> List[float]:
        """
        一个 query + 多个 plan（候选 response）一起打分的便捷接口
        """
        items = [
            {
                "query": query,
                "response": p,
                "history": history or [],
            }
            for p in plans
        ]
        return self.batch_score(items)
