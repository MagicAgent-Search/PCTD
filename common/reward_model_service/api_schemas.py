# reward_model/api_schemas.py
from pydantic import BaseModel
from typing import List, Optional, Dict

class HistoryTurn(BaseModel):
    query: str
    assistant: str
    best_response: str

class ScoreRequest(BaseModel):
    query: str
    response: str
    history: Optional[List[HistoryTurn]] = None

class BatchScoreRequest(BaseModel):
    items: List[ScoreRequest]

class ScoreResponse(BaseModel):
    reward_score: float
    model_version: str

class BatchScoreResponse(BaseModel):
    reward_scores: List[float]
    model_version: str


# reward_model/api_schemas.py (在你原有基础上追加)

from pydantic import BaseModel
from typing import List, Optional, Literal

class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str

class PlanScoreRequest(BaseModel):
    model: str
    history: List[HistoryItem]
    query: str
    plan: List[str]
    temperature: Optional[float] = 0
    stream: Optional[bool] = False

class PlanScoreResponse(BaseModel):
    history: List[HistoryItem]
    query: str
    plan: List[str]
    scores: List[float]
    model_version: str


# 批量 score_plans 接口的 schema
class BatchPlanScoreRequest(BaseModel):
    """批量版本的 score_plans 请求。每个样本支持多个 plan 比较。"""
    items: List[PlanScoreRequest]


class BatchPlanScoreResponse(BaseModel):
    """批量版本的 score_plans 响应。每个样本返回其所有 plan 的原始分数列表。"""
    scores: List[List[float]]  # [[s0, s1], [s0, s1], ...] 每个子列表是一个样本的所有 plan 分数
    model_version: str
