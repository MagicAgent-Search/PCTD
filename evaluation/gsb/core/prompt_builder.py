"""
Prompt构建器 - 生成LLM as Judge评估prompt
"""

import yaml
from typing import Dict, List, Any, Optional, Tuple
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


class PromptBuilder:
    """评估Prompt构建器"""

    def __init__(self, prompts_config: Dict[str, Any]):
        """
        初始化Prompt构建器

        Args:
            prompts_config: Prompt配置字典，从prompts.yaml加载
        """
        self.system_prompt = prompts_config.get("system_prompt", "")
        self.pairwise_system_prompt = prompts_config.get("pairwise_system_prompt", "")
        self.absolute_system_prompt = prompts_config.get("absolute_system_prompt", "")
        self.pairwise_user_template = prompts_config.get("pairwise_user_prompt", "")
        self.absolute_user_template = prompts_config.get("absolute_user_prompt", "")
        self.dimension_weights = prompts_config.get("dimension_weights", {})

        logger.info("Prompt构建器初始化完成")

    def build_pairwise_prompt(
        self,
        query: str,
        response_a: str,
        response_b: str,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        构建pairwise比较评估prompt（方案A vs 方案B）

        Args:
            query: 用户当前查询
            response_a: 方案A的响应
            response_b: 方案B的响应
            history: 对话历史，格式为 [{"role": "user/assistant", "content": "..."}]

        Returns:
            消息列表，格式为 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        """
        history_str = self._format_history(history) if history else "无（单轮对话）"

        # 组装system消息：共享系统prompt + pairwise专属系统prompt
        system_content = self.system_prompt + "\n\n" + self.pairwise_system_prompt

        # 组装user消息：场景背景 + 两个待比较方案
        user_content = self.pairwise_user_template.format(
            history=history_str,
            query=query,
            response_a=response_a,
            response_b=response_b
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

        return messages

    def build_absolute_prompt(
        self,
        query: str,
        response: str,
        history: Optional[List[Dict[str, str]]] = None
    ) -> List[Dict[str, str]]:
        """
        构建绝对评分评估prompt（单方案独立评分）

        Args:
            query: 用户当前查询
            response: 待评估的分解方案
            history: 对话历史，格式为 [{"role": "user/assistant", "content": "..."}]

        Returns:
            消息列表，格式为 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
        """
        history_str = self._format_history(history) if history else "无（单轮对话）"

        # 组装system消息：共享系统prompt + absolute专属系统prompt
        system_content = self.system_prompt + "\n\n" + self.absolute_system_prompt

        # 组装user消息：场景背景 + 待评估方案
        user_content = self.absolute_user_template.format(
            history=history_str,
            query=query,
            response=response
        )

        messages = [
            {"role": "system", "content": system_content},
            {"role": "user", "content": user_content}
        ]

        return messages

    def _format_history(self, history: List[Dict[str, str]]) -> str:
        """
        格式化对话历史为字符串

        Args:
            history: 对话历史列表

        Returns:
            格式化的对话历史字符串
        """
        lines = []
        for turn in history:
            role = turn.get("role", "")
            content = turn.get("content", "")

            if role == "user":
                lines.append(f"用户: {content}")
            elif role == "assistant":
                lines.append(f"助手: {content}")

        return "\n".join(lines)

    @staticmethod
    def extract_from_messages(messages: List[Dict[str, str]]) -> Tuple[str, Optional[List[Dict[str, str]]]]:
        """
        从OursBench数据格式的messages中提取query和history

        规则：messages的最后一条user消息作为query，
        该消息之前的所有消息作为history。

        Args:
            messages: OursBench格式的消息列表

        Returns:
            (query, history) 元组
        """
        if not messages:
            return "", None

        # 从后往前找最后一条user消息
        last_user_idx = -1
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "user":
                last_user_idx = i
                break

        if last_user_idx == -1:
            # 没有user消息，用最后一条消息作为query
            last_msg = messages[-1]
            return last_msg.get("content", ""), None

        query = messages[last_user_idx].get("content", "")
        history = messages[:last_user_idx] if last_user_idx > 0 else None

        return query, history

    def build_prompt_from_sample(
        self,
        sample: Dict[str, Any],
        mode: str = "pairwise",
        response_a_key: str = "response_a",
        response_b_key: str = "response_b",
        response_key: str = "response"
    ) -> Tuple[List[Dict[str, str]], str]:
        """
        从样本数据构建评估prompt，自动识别数据格式

        支持两种数据格式:
        1. OursBench格式: 包含messages + gt-plan + pred_plan/predict
        2. 标准格式: 包含query + history + response_a + response_b

        Args:
            sample: 样本数据字典
            mode: 评估模式 "pairwise" | "absolute"
            response_a_key: pairwise模式下response_a在sample中的key
            response_b_key: pairwise模式下response_b在sample中的key
            response_key: absolute模式下response在sample中的key

        Returns:
            (消息列表, 检测到的数据格式类型) 元组
        """
        # 自动检测数据格式：有messages字段则为oursbench格式
        if "messages" in sample:
            return self._build_from_oursbench(sample, mode), "oursbench"
        else:
            return self._build_from_standard(
                sample, mode, response_a_key, response_b_key, response_key
            ), "standard"

    def _build_from_oursbench(
        self,
        sample: Dict[str, Any],
        mode: str = "pairwise"
    ) -> List[Dict[str, str]]:
        """从OursBench格式构建prompt"""
        messages = sample.get("messages", [])
        query, history = self.extract_from_messages(messages)

        if mode == "absolute":
            response = sample.get("response", sample.get("pred_plan", sample.get("predict", "")))
            return self.build_absolute_prompt(query=query, response=response, history=history)
        else:
            response_a = sample.get("response_a", sample.get("pred_plan", sample.get("predict", "")))
            response_b = sample.get("response_b", sample.get("gt-plan", ""))
            return self.build_pairwise_prompt(
                query=query, response_a=response_a, response_b=response_b, history=history
            )

    def _build_from_standard(
        self,
        sample: Dict[str, Any],
        mode: str = "pairwise",
        response_a_key: str = "response_a",
        response_b_key: str = "response_b",
        response_key: str = "response"
    ) -> List[Dict[str, str]]:
        """从标准格式构建prompt"""
        query = sample.get("query", "")
        history = sample.get("history", None)

        if mode == "absolute":
            response = sample.get(response_key, "")
            return self.build_absolute_prompt(query=query, response=response, history=history)
        else:
            response_a = sample.get(response_a_key, "")
            response_b = sample.get(response_b_key, "")
            return self.build_pairwise_prompt(
                query=query, response_a=response_a, response_b=response_b, history=history
            )

    def get_dimension_weights(self) -> Dict[str, Any]:
        """获取维度权重配置"""
        return self.dimension_weights


def load_prompts_config(config_path: str) -> Dict[str, Any]:
    """
    从YAML文件加载Prompt配置

    Args:
        config_path: 配置文件路径

    Returns:
        配置字典
    """
    path = Path(config_path)
    if not path.exists():
        logger.warning(f"Prompt配置文件不存在: {config_path}，使用默认配置")
        return get_default_prompts_config()

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logger.info(f"加载Prompt配置: {config_path}")
    return config


def get_default_prompts_config() -> Dict[str, Any]:
    """获取默认Prompt配置（简化版，适用于prompts.yaml缺失时降级使用）"""
    return {
        "system_prompt": (
            "你是一个专业的任务分解评估专家。你的职责是客观公正地评估任务分解方案的质量，"
            "重点关注语义一致性和拆解合理性两个核心维度。\n\n"
            "## 评估维度\n\n"
            "请从以下**两个核心维度**进行综合评估：\n\n"
            "### 一、语义一致性（权重50%）\n"
            "评估分解结果与用户原始意图的语义匹配程度：\n"
            "1. **规范性与保真度**：改写是否简洁规范？操作对象、关键信息是否完整保留？语义是否与用户原始意图完全一致？\n"
            "2. **上下文连贯性**：在多轮对话场景下，是否正确消解了指代、补全了省略信息？是否有效利用了对话历史？\n\n"
            "### 二、拆解合理性（权重50%）\n"
            "评估任务拆解的粒度和质量：\n"
            "1. **原子性**：每个子任务是否是单一、不可再分的原子操作？是否还存在可以进一步拆分的情况？\n"
            "2. **独立性**：子任务之间是否相互独立、无重叠？是否存在一个任务包含了另一个任务的情况？\n"
            "3. **完整性**：所有子任务合在一起是否完整表达了用户的所有需求？拆解后的子任务总数是否合理？"
        ),
        "pairwise_system_prompt": """
## 输出格式（严格JSON）

请严格按照以下JSON格式输出，不要添加任何额外解释：

{{
  "verdict": "A" | "B" | "SAME",
  "reasoning": "综合判断理由（不超过100字）",
  "scores": {{
    "A_semantic_conciseness_fidelity": 1-5,
    "A_semantic_context": 1-5,
    "A_decompose_atomicity": 1-5,
    "A_decompose_independence": 1-5,
    "A_decompose_completeness": 1-5,
    "B_semantic_conciseness_fidelity": 1-5,
    "B_semantic_context": 1-5,
    "B_decompose_atomicity": 1-5,
    "B_decompose_independence": 1-5,
    "B_decompose_completeness": 1-5
  }}
}}

## 评分说明
- verdict: "A"表示方案A综合更优，"B"表示方案B综合更优，"SAME"表示两者相当
- scores: 各维度1-5分评分（1=很差，2=较差，3=一般，4=较好，5=很好）
- 单轮对话场景下，上下文连贯性维度自动设为5分（无历史对话）
""",
        "pairwise_user_prompt": """
## 场景背景

### 对话历史（如有）
{history}

### 用户当前查询
{query}

## 待比较的两个分解方案

### 方案A
{response_a}

### 方案B
{response_b}
""",
        "absolute_system_prompt": """
## 输出格式（严格JSON）

请严格按照以下JSON格式输出，不要添加任何额外解释：

{{
  "overall_score": 1-5,
  "reasoning": "综合评分理由（不超过100字）",
  "scores": {{
    "semantic_conciseness_fidelity": 1-5,
    "semantic_context": 1-5,
    "decompose_atomicity": 1-5,
    "decompose_independence": 1-5,
    "decompose_completeness": 1-5
  }}
}}

## 评分说明
- overall_score: 综合评分（1=很差，2=较差，3=一般，4=较好，5=很好）
- scores: 各维度1-5分独立评分
""",
        "absolute_user_prompt": """
## 场景背景

### 对话历史（如有）
{history}

### 用户当前查询
{query}

## 待评估的分解方案

{response}
""",
        "dimension_weights": {
            "semantic": 0.5,
            "decompose": 0.5,
            "semantic_weights": {
                "conciseness_fidelity": 0.75,
                "context": 0.25
            },
            "decompose_weights": {
                "atomicity": 0.35,
                "independence": 0.30,
                "completeness": 0.35
            }
        }
    }
