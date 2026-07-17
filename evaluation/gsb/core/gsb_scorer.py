"""
GSB评分器 - 解析Judge响应并计算GSB分数
"""

import json
import re
from typing import Dict, List, Any, Optional, Tuple
from collections import Counter
import logging

logger = logging.getLogger(__name__)


class GSBParseError(Exception):
    """GSB解析异常"""
    pass


class GSBScorer:
    """GSB评分器 - 将Judge结果转换为GSB分数"""

    # GSB评分映射
    GSB_MAP = {
        "A": 1,      # Good - A更好
        "SAME": 0,   # Same - 相当
        "B": -1      # Bad - A更差
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化GSB评分器

        Args:
            config: GSB配置字典，可自定义评分映射
        """
        config = config or {}
        gsb_config = config.get("gsb", {})

        self.good_score = gsb_config.get("good_score", 1)
        self.same_score = gsb_config.get("same_score", 0)
        self.bad_score = gsb_config.get("bad_score", -1)

        self.gsb_map = {
            "A": self.good_score,
            "SAME": self.same_score,
            "B": self.bad_score
        }

        logger.info(f"GSB评分器初始化: Good={self.good_score}, Same={self.same_score}, Bad={self.bad_score}")

    @staticmethod
    def _extract_json(raw_response: str) -> str:
        """
        从原始响应中提取JSON内容

        处理常见的大模型输出格式:
        - ```json ... ```
        - ``` ... ```
        - 前后带有说明文字

        Args:
            raw_response: 原始响应文本

        Returns:
            提取出的纯JSON字符串，提取失败返回原字符串
        """
        text = raw_response.strip()

        # 去掉 markdown 代码块标记
        # 匹配 ```json ... ``` 或 ``` ... ```
        md_pattern = r'```(?:json)?\s*\n?(.*?)\n?```'
        match = re.search(md_pattern, text, re.DOTALL)
        if match:
            return match.group(1).strip()

        # 尝试找到第一个 { 和最后一个 } 之间的内容
        first_brace = text.find('{')
        last_brace = text.rfind('}')
        if first_brace != -1 and last_brace > first_brace:
            return text[first_brace:last_brace + 1]

        return text

    def parse_verdict(self, raw_response: str) -> Tuple[str, str, Optional[Dict[str, int]]]:
        """
        从Judge响应中解析verdict

        Args:
            raw_response: 模型的原始响应文本

        Returns:
            (verdict, reasoning, scores) 元组
            - verdict: "A" | "B" | "SAME"
            - reasoning: 判断理由
            - scores: 各维度评数字典（可选）

        Raises:
            GSBParseError: 解析失败时抛出
        """
        # 预处理：提取JSON内容
        json_text = self._extract_json(raw_response)

        try:
            result = json.loads(json_text)

            verdict = result.get("verdict", "").upper()
            reasoning = result.get("reasoning", "")
            scores = result.get("scores", None)

            if verdict not in self.gsb_map:
                raise GSBParseError(f"无效的verdict值: {verdict}")

            return verdict, reasoning, scores

        except json.JSONDecodeError:
            logger.warning("JSON解析失败，尝试正则表达式提取")
            return self._parse_with_regex(raw_response)

    def _parse_with_regex(self, raw_response: str) -> Tuple[str, str, Optional[Dict[str, int]]]:
        """
        使用正则表达式解析响应

        Args:
            raw_response: 原始响应文本

        Returns:
            (verdict, reasoning, scores) 元组
        """
        # 尝试匹配verdict
        verdict_patterns = [
            r'"verdict"\s*:\s*"([^"]+)"',
            r'verdict[:：]\s*["\']?([^"\'\s,}]+)["\']?',
            r'方案\s*([A-B])\s*更优',
            r'判断[：:]\s*([A-B]|SAME)',
        ]

        verdict = None
        for pattern in verdict_patterns:
            match = re.search(pattern, raw_response, re.IGNORECASE)
            if match:
                verdict = match.group(1).upper()
                break

        if verdict not in self.gsb_map:
            # 默认为SAME
            logger.warning(f"无法解析verdict，默认为SAME: {raw_response[:100]}")
            verdict = "SAME"

        # 尝试匹配reasoning
        reasoning_patterns = [
            r'"reasoning"\s*:\s*"([^"]+)"',
            r'理由[：:]\s*([^\n]+)',
        ]

        reasoning = ""
        for pattern in reasoning_patterns:
            match = re.search(pattern, raw_response)
            if match:
                reasoning = match.group(1).strip()
                break

        return verdict, reasoning, None

    def to_gsb_score(self, verdict: str) -> int:
        """
        将verdict转换为GSB分数

        Args:
            verdict: "A" | "B" | "SAME"

        Returns:
            GSB分数 (1, 0, -1)
        """
        return self.gsb_map.get(verdict.upper(), 0)

    def compute_gsb_stats(
        self,
        verdicts: List[str]
    ) -> Dict[str, Any]:
        """
        计算GSB统计结果

        Args:
            verdicts: verdict列表

        Returns:
            统计结果字典，包含:
                - good_count: Good数量
                - same_count: Same数量
                - bad_count: Bad数量
                - total: 总数
                - win_rate: 胜率
                - lose_rate: 负率
                - tie_rate: 平局率
                - avg_gsb_score: 平均GSB分数
        """
        counter = Counter(verdicts)

        good_count = counter.get("A", 0)
        same_count = counter.get("SAME", 0)
        bad_count = counter.get("B", 0)
        total = len(verdicts)

        if total == 0:
            return {
                "good_count": 0,
                "same_count": 0,
                "bad_count": 0,
                "total": 0,
                "win_rate": 0.0,
                "lose_rate": 0.0,
                "tie_rate": 0.0,
                "avg_gsb_score": 0.0
            }

        gsb_scores = [self.to_gsb_score(v) for v in verdicts]
        avg_gsb_score = sum(gsb_scores) / total

        return {
            "good_count": good_count,
            "same_count": same_count,
            "bad_count": bad_count,
            "total": total,
            "win_rate": good_count / total,
            "lose_rate": bad_count / total,
            "tie_rate": same_count / total,
            "avg_gsb_score": avg_gsb_score
        }

    def compute_dimension_scores(
        self,
        all_scores: List[Dict[str, int]]
    ) -> Dict[str, float]:
        """
        计算各维度的平均分数

        Args:
            all_scores: 所有样本的scores列表

        Returns:
            维度平均分数字典
        """
        if not all_scores:
            return {}

        dimension_avgs = {}

        # 获取所有维度名称
        all_dims = set()
        for scores in all_scores:
            if scores:
                all_dims.update(scores.keys())

        # 计算每个维度的平均分
        for dim in all_dims:
            vals = [scores.get(dim) for scores in all_scores if scores and dim in scores]
            if vals:
                dimension_avgs[dim] = sum(vals) / len(vals)

        return dimension_avgs

    def parse_absolute_score(self, raw_response: str) -> Tuple[int, str, Optional[Dict[str, int]]]:
        """
        从absolute模式的Judge响应中解析overall_score

        Args:
            raw_response: 模型的原始响应文本

        Returns:
            (overall_score, reasoning, scores) 元组
            - overall_score: 综合评分 1-5
            - reasoning: 评分理由
            - scores: 各维度评数字典（可选）
        """
        # 预处理：提取JSON内容
        json_text = self._extract_json(raw_response)

        try:
            result = json.loads(json_text)
            overall_score = int(result.get("overall_score", 3))
            reasoning = result.get("reasoning", "")
            scores = result.get("scores", None)
            overall_score = max(1, min(5, overall_score))
            return overall_score, reasoning, scores
        except (json.JSONDecodeError, ValueError):
            match = re.search(r'"overall_score"\s*:\s*(\d)', raw_response)
            if match:
                score = max(1, min(5, int(match.group(1))))
                return score, "", None
            logger.warning(f"无法解析overall_score，默认3分: {raw_response[:100]}")
            return 3, "", None

    def parse_judge_response(
        self,
        raw_response: str,
        model_name: str,
        mode: str = "pairwise"
    ) -> Dict[str, Any]:
        """
        解析Judge模型的完整响应

        Args:
            raw_response: 原始响应文本
            model_name: 模型名称
            mode: 评估模式 "pairwise" | "absolute"

        Returns:
            解析结果字典，包含:
                - model: 模型名称
                - verdict: 判断结果（pairwise模式）
                - overall_score: 综合评分（absolute模式）
                - reasoning: 判断理由
                - scores: 各维度评分
                - gsb_score: GSB分数（pairwise模式）
                - raw_response: 原始响应
        """
        try:
            if mode == "absolute":
                overall_score, reasoning, scores = self.parse_absolute_score(raw_response)
                return {
                    "model": model_name,
                    "overall_score": overall_score,
                    "reasoning": reasoning,
                    "scores": scores,
                    "raw_response": raw_response,
                    "parse_success": True
                }
            else:
                verdict, reasoning, scores = self.parse_verdict(raw_response)
                gsb_score = self.to_gsb_score(verdict)
                return {
                    "model": model_name,
                    "verdict": verdict,
                    "reasoning": reasoning,
                    "scores": scores,
                    "gsb_score": gsb_score,
                    "raw_response": raw_response,
                    "parse_success": True
                }
        except GSBParseError as e:
            logger.error(f"解析失败 ({model_name}): {e}")
            return {
                "model": model_name,
                "verdict": "SAME",
                "overall_score": 3,
                "reasoning": "",
                "scores": None,
                "gsb_score": 0,
                "raw_response": raw_response,
                "parse_success": False,
                "error": str(e)
            }
