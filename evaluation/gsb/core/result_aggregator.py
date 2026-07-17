"""
结果聚合器 - 多模型投票机制
"""

from typing import Dict, List, Any, Optional
from collections import Counter
import logging

logger = logging.getLogger(__name__)


class ResultAggregator:
    """多模型结果聚合器"""

    # 改写质量维度名映射
    REWRITE_DIM_NAMES = {
        "rewrite_conciseness_fidelity": "简明规范性与信息保真度",
        "rewrite_context": "多轮上下文处理",
        "rewrite_multitask": "多任务追问继承",
    }
    # 拆解质量维度名映射
    DECOMPOSE_DIM_NAMES = {
        "decompose_granularity": "粒度合理性",
        "decompose_logic": "逻辑依赖处理",
        "decompose_completeness": "独立性与完整性",
    }

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化结果聚合器

        Args:
            config: 配置字典，包含投票策略等
        """
        config = config or {}
        voting_config = config.get("voting", {})

        self.strategy = voting_config.get("strategy", "majority")
        self.min_agreement = voting_config.get("min_agreement", 2)
        self.weights = voting_config.get("weights", {})

        logger.info(f"结果聚合器初始化: 策略={self.strategy}, 最小一致数={self.min_agreement}")

    def aggregate_single_sample(
        self,
        sample_id: str,
        judge_results: List[Dict[str, Any]],
        mode: str = "pairwise"
    ) -> Dict[str, Any]:
        """
        聚合单个样本的多个Judge结果

        Args:
            sample_id: 样本ID
            judge_results: 多个Judge的评估结果列表
            mode: 评估模式 "pairwise" | "absolute"

        Returns:
            聚合结果字典
        """
        if not judge_results:
            return {
                "sample_id": sample_id,
                "final_verdict": "SAME",
                "final_gsb_score": 0,
                "avg_overall_score": 0,
                "agreement_count": 0,
                "is_consistent": False,
                "error": "无Judge结果"
            }

        valid_results = [r for r in judge_results if r.get("parse_success", True)]

        if mode == "absolute":
            return self._aggregate_absolute(sample_id, valid_results)
        else:
            return self._aggregate_pairwise(sample_id, valid_results)

    def _aggregate_pairwise(
        self,
        sample_id: str,
        judge_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """聚合pairwise模式的单样本结果"""
        # 提取所有verdict
        verdicts = [r["verdict"] for r in judge_results]
        verdict_counter = Counter(verdicts)

        # 根据投票策略确定最终判决
        final_verdict = self._vote(verdict_counter, judge_results)

        # 计算一致率
        agreement_count = verdict_counter.get(final_verdict, 0)
        is_consistent = len(set(verdicts)) == 1

        # 计算平均维度评分
        all_scores = [r["scores"] for r in judge_results if r.get("scores")]
        avg_scores = self._compute_avg_scores(all_scores)

        # 计算平均GSB分数
        gsb_scores = [r["gsb_score"] for r in judge_results]
        avg_gsb_score = sum(gsb_scores) / len(gsb_scores) if gsb_scores else 0

        return {
            "sample_id": sample_id,
            "final_verdict": final_verdict,
            "final_gsb_score": self._verdict_to_gsb(final_verdict),
            "agreement_count": agreement_count,
            "is_consistent": is_consistent,
            "verdict_distribution": dict(verdict_counter),
            "avg_gsb_score": avg_gsb_score,
            "avg_scores": avg_scores,
            "all_judge_results": judge_results
        }

    def _aggregate_absolute(
        self,
        sample_id: str,
        judge_results: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """聚合absolute模式的单样本结果"""
        overall_scores = [r["overall_score"] for r in judge_results]
        avg_overall = sum(overall_scores) / len(overall_scores) if overall_scores else 0

        all_scores = [r["scores"] for r in judge_results if r.get("scores")]
        avg_scores = self._compute_avg_scores(all_scores)

        # 计算Judge间一致性（分数标准差）
        if len(overall_scores) > 1:
            mean = sum(overall_scores) / len(overall_scores)
            variance = sum((s - mean) ** 2 for s in overall_scores) / len(overall_scores)
            score_std = variance ** 0.5
        else:
            score_std = 0

        return {
            "sample_id": sample_id,
            "avg_overall_score": avg_overall,
            "score_std": score_std,
            "individual_scores": overall_scores,
            "avg_scores": avg_scores,
            "all_judge_results": judge_results
        }

    def _vote(
        self,
        verdict_counter: Counter,
        judge_results: List[Dict[str, Any]]
    ) -> str:
        """根据投票策略确定最终判决"""
        if self.strategy == "majority":
            return self._majority_vote(verdict_counter)
        elif self.strategy == "unanimous":
            return self._unanimous_vote(verdict_counter)
        elif self.strategy == "weighted":
            return self._weighted_vote(judge_results)
        else:
            logger.warning(f"未知投票策略: {self.strategy}，使用majority")
            return self._majority_vote(verdict_counter)

    def _majority_vote(self, verdict_counter: Counter) -> str:
        """多数投票"""
        most_common = verdict_counter.most_common(1)
        if not most_common:
            return "SAME"

        top_verdict, top_count = most_common[0]

        if top_count >= self.min_agreement:
            return top_verdict

        return "SAME"

    def _unanimous_vote(self, verdict_counter: Counter) -> str:
        """一致投票 - 所有模型一致才生效"""
        if len(verdict_counter) == 1:
            return list(verdict_counter.keys())[0]
        else:
            return "SAME"

    def _weighted_vote(self, judge_results: List[Dict[str, Any]]) -> str:
        """加权投票"""
        verdict_weights = {"A": 0.0, "B": 0.0, "SAME": 0.0}

        for result in judge_results:
            verdict = result["verdict"]
            model = result["model"]
            weight = self.weights.get(model, 1.0)
            verdict_weights[verdict] += weight

        return max(verdict_weights.keys(), key=lambda v: verdict_weights[v])

    def _verdict_to_gsb(self, verdict: str) -> int:
        """将verdict转换为GSB分数"""
        gsb_map = {"A": 1, "SAME": 0, "B": -1}
        return gsb_map.get(verdict, 0)

    def _compute_avg_scores(self, all_scores: List[Dict[str, int]]) -> Dict[str, float]:
        """计算平均维度评分"""
        if not all_scores:
            return {}

        dimension_avgs = {}
        all_dims = set()
        for scores in all_scores:
            all_dims.update(scores.keys())

        for dim in all_dims:
            vals = [scores.get(dim) for scores in all_scores if dim in scores]
            if vals:
                dimension_avgs[dim] = sum(vals) / len(vals)

        return dimension_avgs

    def aggregate_all_samples(
        self,
        all_results: List[Dict[str, Any]],
        mode: str = "pairwise"
    ) -> Dict[str, Any]:
        """
        聚合所有样本的评估结果

        Args:
            all_results: 所有样本的聚合结果列表
            mode: 评估模式 "pairwise" | "absolute"

        Returns:
            整体统计结果字典
        """
        if not all_results:
            return {}

        if mode == "absolute":
            return self._aggregate_all_absolute(all_results)
        else:
            return self._aggregate_all_pairwise(all_results)

    def _aggregate_all_pairwise(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """聚合pairwise模式的全部样本"""
        final_verdicts = [r["final_verdict"] for r in all_results]
        verdict_counter = Counter(final_verdicts)

        good_count = verdict_counter.get("A", 0)
        same_count = verdict_counter.get("SAME", 0)
        bad_count = verdict_counter.get("B", 0)
        total = len(all_results)

        consistent_count = sum(1 for r in all_results if r.get("is_consistent", False))
        consistent_rate = consistent_count / total if total > 0 else 0

        gsb_scores = [r["final_gsb_score"] for r in all_results]
        avg_gsb_score = sum(gsb_scores) / total if total > 0 else 0

        all_avg_scores = [r.get("avg_scores", {}) for r in all_results]
        dimension_avgs = self._compute_avg_scores(all_avg_scores)

        return {
            "total_samples": total,
            "good_count": good_count,
            "same_count": same_count,
            "bad_count": bad_count,
            "win_rate": good_count / total if total > 0 else 0,
            "lose_rate": bad_count / total if total > 0 else 0,
            "tie_rate": same_count / total if total > 0 else 0,
            "avg_gsb_score": avg_gsb_score,
            "consistent_count": consistent_count,
            "consistent_rate": consistent_rate,
            "dimension_scores": dimension_avgs,
            "verdict_distribution": dict(verdict_counter)
        }

    def _aggregate_all_absolute(self, all_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """聚合absolute模式的全部样本"""
        total = len(all_results)
        overall_scores = [r["avg_overall_score"] for r in all_results]
        avg_overall = sum(overall_scores) / total if total > 0 else 0

        all_avg_scores = [r.get("avg_scores", {}) for r in all_results]
        dimension_avgs = self._compute_avg_scores(all_avg_scores)

        # 分数分布统计
        score_distribution = Counter(round(s) for s in overall_scores)

        # 计算一致率（Judge间标准差 < 0.5 视为一致）
        consistent_count = sum(1 for r in all_results if r.get("score_std", 1.0) < 0.5)
        consistent_rate = consistent_count / total if total > 0 else 0

        return {
            "total_samples": total,
            "avg_overall_score": avg_overall,
            "min_score": min(overall_scores) if overall_scores else 0,
            "max_score": max(overall_scores) if overall_scores else 0,
            "score_distribution": {str(k): v for k, v in sorted(score_distribution.items())},
            "consistent_rate": consistent_rate,
            "dimension_scores": dimension_avgs,
        }

    def generate_report(
        self,
        aggregated_results: Dict[str, Any],
        model_names: List[str],
        mode: str = "pairwise"
    ) -> str:
        """
        生成评估报告

        Args:
            aggregated_results: 聚合结果
            model_names: Judge模型名称列表
            mode: 评估模式 "pairwise" | "absolute"

        Returns:
            报告文本
        """
        if mode == "absolute":
            return self._generate_absolute_report(aggregated_results, model_names)
        else:
            return self._generate_pairwise_report(aggregated_results, model_names)

    def _generate_pairwise_report(
        self,
        aggregated_results: Dict[str, Any],
        model_names: List[str]
    ) -> str:
        """生成pairwise模式报告"""
        report_lines = []

        report_lines.append("=" * 60)
        report_lines.append("LLM as Judge Pairwise 评估报告")
        report_lines.append("=" * 60)
        report_lines.append("")

        report_lines.append(f"评估样本数: {aggregated_results['total_samples']}")
        report_lines.append(f"Judge模型数: {len(model_names)}")
        report_lines.append(f"Judge模型: {', '.join(model_names)}")
        report_lines.append(f"评估维度: 改写质量 + 拆解质量")
        report_lines.append("")

        report_lines.append("整体指标:")
        report_lines.append(f"- Win Rate:  {aggregated_results['win_rate']:.1%} ({aggregated_results['good_count']}/{aggregated_results['total_samples']})")
        report_lines.append(f"- Lose Rate: {aggregated_results['lose_rate']:.1%} ({aggregated_results['bad_count']}/{aggregated_results['total_samples']})")
        report_lines.append(f"- Tie Rate:  {aggregated_results['tie_rate']:.1%} ({aggregated_results['same_count']}/{aggregated_results['total_samples']})")
        report_lines.append(f"- Avg GSB Score: {aggregated_results['avg_gsb_score']:.3f}")
        report_lines.append(f"- Consistent Rate: {aggregated_results['consistent_rate']:.1%}")
        report_lines.append("")

        # 维度评分
        self._append_dimension_scores(report_lines, aggregated_results)

        report_lines.append("")
        report_lines.append("=" * 60)

        return "\n".join(report_lines)

    def _generate_absolute_report(
        self,
        aggregated_results: Dict[str, Any],
        model_names: List[str]
    ) -> str:
        """生成absolute模式报告"""
        report_lines = []

        report_lines.append("=" * 60)
        report_lines.append("LLM as Judge Absolute 评估报告")
        report_lines.append("=" * 60)
        report_lines.append("")

        report_lines.append(f"评估样本数: {aggregated_results['total_samples']}")
        report_lines.append(f"Judge模型数: {len(model_names)}")
        report_lines.append(f"Judge模型: {', '.join(model_names)}")
        report_lines.append(f"评估维度: 改写质量 + 拆解质量")
        report_lines.append("")

        report_lines.append("整体指标:")
        report_lines.append(f"- 平均综合分: {aggregated_results['avg_overall_score']:.2f}/5")
        report_lines.append(f"- 最低分: {aggregated_results['min_score']:.2f}/5")
        report_lines.append(f"- 最高分: {aggregated_results['max_score']:.2f}/5")
        report_lines.append(f"- Judge一致率: {aggregated_results['consistent_rate']:.1%}")
        report_lines.append("")

        # 分数分布
        score_dist = aggregated_results.get("score_distribution", {})
        if score_dist:
            report_lines.append("分数分布:")
            for score, count in sorted(score_dist.items(), key=lambda x: int(x[0])):
                bar = "=" * count
                report_lines.append(f"  {score}分: {bar} ({count})")
            report_lines.append("")

        # 维度评分
        self._append_dimension_scores(report_lines, aggregated_results)

        report_lines.append("")
        report_lines.append("=" * 60)

        return "\n".join(report_lines)

    def _append_dimension_scores(
        self,
        report_lines: List[str],
        aggregated_results: Dict[str, Any]
    ):
        """追加维度评分到报告"""
        dimension_scores = aggregated_results.get("dimension_scores", {})
        if not dimension_scores:
            return

        report_lines.append("维度评分统计:")

        # 改写质量维度
        report_lines.append("  改写质量:")
        for dim_key, dim_name in self.REWRITE_DIM_NAMES.items():
            # 尝试pairwise格式 (A_rewrite_xx / B_rewrite_xx) 和 absolute格式 (rewrite_xx)
            key_a = f"A_{dim_key}"
            key_b = f"B_{dim_key}"
            if key_a in dimension_scores and key_b in dimension_scores:
                avg = (dimension_scores[key_a] + dimension_scores[key_b]) / 2
                report_lines.append(f"    - {dim_name}: {avg:.2f}/5 (A: {dimension_scores[key_a]:.2f}, B: {dimension_scores[key_b]:.2f})")
            elif dim_key in dimension_scores:
                report_lines.append(f"    - {dim_name}: {dimension_scores[dim_key]:.2f}/5")

        # 拆解质量维度
        report_lines.append("  拆解质量:")
        for dim_key, dim_name in self.DECOMPOSE_DIM_NAMES.items():
            key_a = f"A_{dim_key}"
            key_b = f"B_{dim_key}"
            if key_a in dimension_scores and key_b in dimension_scores:
                avg = (dimension_scores[key_a] + dimension_scores[key_b]) / 2
                report_lines.append(f"    - {dim_name}: {avg:.2f}/5 (A: {dimension_scores[key_a]:.2f}, B: {dimension_scores[key_b]:.2f})")
            elif dim_key in dimension_scores:
                report_lines.append(f"    - {dim_name}: {dimension_scores[dim_key]:.2f}/5")
