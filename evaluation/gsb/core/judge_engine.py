"""
评估引擎主类 - 串联所有组件执行评估流程
"""

import json
import time
import yaml
import logging
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional, Set
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

from .model_client import ModelClient, create_model_clients
from .prompt_builder import PromptBuilder, load_prompts_config
from .gsb_scorer import GSBScorer
from .result_aggregator import ResultAggregator

logger = logging.getLogger(__name__)


class JudgeEngine:
    """LLM as Judge评估引擎"""

    def __init__(self, config_dir: str, mode: Optional[str] = None,
                 pred_field: Optional[str] = None, gt_field: Optional[str] = None):
        """
        初始化评估引擎

        Args:
            config_dir: 配置文件目录路径
            mode: 评估模式覆盖（可选），"pairwise" 或 "absolute"
            pred_field: 预测结果字段名覆盖（可选），如 "pred_plan"、"predict"
            gt_field: ground truth字段名覆盖（可选），如 "gt-plan"
        """
        self.config_dir = Path(config_dir)

        # 加载配置
        self.config = self._load_configs()

        # 确定评估模式：命令行参数 > 配置文件 > 默认pairwise
        if mode:
            self.mode = mode
        else:
            self.mode = self.config.get("evaluation", {}).get("comparison", {}).get("mode", "pairwise")

        # 确定pred_field：命令行参数 > 配置文件 > 默认pred_plan
        if pred_field:
            raw_pred_field = pred_field
        else:
            raw_pred_field = self.config.get("evaluation", {}).get("comparison", {}).get("pred_field", "pred_plan")

        # 解析多字段：支持逗号分隔的字段列表
        self.pred_fields = self._parse_pred_fields(raw_pred_field)
        if not self.pred_fields:
            self.pred_fields = ["pred_plan"]
        self.pred_field = self.pred_fields[0]  # 保持向后兼容

        # 确定gt_field：命令行参数 > 配置文件 > 默认gt-plan
        if gt_field:
            self.gt_field = gt_field
        else:
            self.gt_field = self.config.get("evaluation", {}).get("comparison", {}).get("gt_field", "gt-plan")

        # 用于文件命名的安全后缀（替换路径不合法字符）
        self._pred_field_safe = self.pred_field.replace("/", "_").replace("\\", "_")
        self._gt_field_safe = self.gt_field.replace("/", "_").replace("\\", "_") if self.gt_field else ""

        # 文件后缀：pairwise模式为 pred_vs_gt，absolute模式为 pred
        if self.mode == "pairwise":
            self._file_suffix = f"{self._pred_field_safe}_vs_{self._gt_field_safe}"
        else:
            self._file_suffix = self._pred_field_safe

        logger.info(f"评估模式: {self.mode}, pred_fields: {self.pred_fields}, gt_field: {self.gt_field}")

        # 初始化组件
        self.model_clients = create_model_clients(self.config["judge_models"])
        self.prompt_builder = PromptBuilder(self.config["prompts"])
        self.gsb_scorer = GSBScorer(self.config.get("evaluation", {}))
        self.result_aggregator = ResultAggregator(self.config.get("judge_models", {}))

        # 获取并发配置
        eval_config = self.config.get("evaluation", {}).get("concurrency", {})
        self.max_workers = eval_config.get("max_workers", 5)
        self.retry_times = eval_config.get("retry_times", 3)
        self.retry_delay = eval_config.get("retry_delay", 2.0)
        self.save_interval = eval_config.get("save_interval", 10)

        # 是否打印评估prompt
        output_config = self.config.get("evaluation", {}).get("output", {})
        self.print_prompt = output_config.get("print_prompt", False)

        # 运行时选项（由CLI通过 set_runtime_options() 覆盖）
        self._resume = True        # 是否启用断点续跑
        self._no_resume = False    # 是否强制禁用断点续跑
        self._retry_errors = False # 是否重试错误数据
        self._parallel_tasks = False  # 是否多任务并行

        logger.info(f"评估引擎初始化完成，加载 {len(self.model_clients)} 个Judge模型")

    def _load_configs(self) -> Dict[str, Any]:
        """加载所有配置文件"""
        config = {}

        # 加载judge_models.yaml
        judge_models_path = self.config_dir / "judge_models.yaml"
        if judge_models_path.exists():
            with open(judge_models_path, "r", encoding="utf-8") as f:
                config["judge_models"] = yaml.safe_load(f)
        else:
            logger.warning(f"配置文件不存在: {judge_models_path}")
            config["judge_models"] = {"judge_models": [], "voting": {}}

        # 加载prompts.yaml
        prompts_path = self.config_dir / "prompts.yaml"
        if prompts_path.exists():
            config["prompts"] = load_prompts_config(str(prompts_path))
        else:
            config["prompts"] = {}

        # 加载evaluation.yaml
        evaluation_path = self.config_dir / "evaluation.yaml"
        if evaluation_path.exists():
            with open(evaluation_path, "r", encoding="utf-8") as f:
                config["evaluation"] = yaml.safe_load(f)
        else:
            config["evaluation"] = {}

        return config

    @staticmethod
    def _parse_pred_fields(raw: Optional[str]) -> List[str]:
        """
        解析逗号分隔的pred_field字符串为字段列表

        Args:
            raw: 原始pred_field字符串（如 "field1,field2,field3"）

        Returns:
            字段名列表
        """
        if not raw:
            return []
        return [f.strip() for f in raw.split(",") if f.strip()]

    def set_runtime_options(
        self,
        resume: Optional[bool] = None,
        no_resume: bool = False,
        retry_errors: bool = False,
        parallel_tasks: bool = False
    ):
        """
        设置运行时选项（由CLI在 engine.evaluate() 之前调用）

        Args:
            resume: 是否启用断点续跑（None表示使用配置文件控制）
            no_resume: 是否强制禁用断点续跑
            retry_errors: 是否重试错误数据
            parallel_tasks: 是否多任务并行执行
        """
        if no_resume:
            self._resume = False
            self._no_resume = True
        elif resume is not None:
            self._resume = resume

        self._retry_errors = retry_errors
        self._parallel_tasks = parallel_tasks

        logger.debug(
            f"运行时选项: resume={self._resume}, no_resume={self._no_resume}, "
            f"retry_errors={self._retry_errors}, parallel_tasks={self._parallel_tasks}"
        )

    @staticmethod
    def _safe_field_name(field: str) -> str:
        """将字段名转为文件名安全格式"""
        return field.replace("/", "_").replace("\\", "_")

    def _compute_tasks(self) -> List[Dict[str, str]]:
        """
        根据模式计算所有评估任务

        Returns:
            任务列表，每个任务包含 pred_field / gt_field / suffix / label
        """
        tasks = []
        if self.mode == "absolute":
            # Absolute模式：每个pred_field独立评估
            for pf in self.pred_fields:
                pf_safe = self._safe_field_name(pf)
                tasks.append({
                    "pred_field": pf,
                    "gt_field": "",
                    "suffix": pf_safe,
                    "label": f"[absolute] {pf}"
                })
        else:  # pairwise
            if self.gt_field:
                # 有gt_field：每个pred_field vs gt_field
                gt_safe = self._safe_field_name(self.gt_field)
                for pf in self.pred_fields:
                    pf_safe = self._safe_field_name(pf)
                    tasks.append({
                        "pred_field": pf,
                        "gt_field": self.gt_field,
                        "suffix": f"{pf_safe}_vs_{gt_safe}",
                        "label": f"[pairwise] {pf} vs {self.gt_field}"
                    })
            else:
                # 无gt_field：pred_fields两两PK
                from itertools import combinations
                for pf_a, pf_b in combinations(self.pred_fields, 2):
                    a_safe = self._safe_field_name(pf_a)
                    b_safe = self._safe_field_name(pf_b)
                    tasks.append({
                        "pred_field": pf_a,
                        "gt_field": pf_b,
                        "suffix": f"{a_safe}_vs_{b_safe}",
                        "label": f"[pairwise] {pf_a} vs {pf_b}"
                    })

        return tasks

    def _prepare_samples(self, data: List[Dict], pred_field: Optional[str] = None,
                          gt_field: Optional[str] = None) -> List[Dict]:
        """
        预处理样本数据，支持OursBench格式自动转换

        如果数据是OursBench格式（包含messages + gt-plan），
        自动转换为标准评估格式（query + history + response_a + response_b）。

        OursBench格式自动使用 gt-plan 作为方案B（ground truth），
        pred_plan 或 predict 作为方案A（预测结果）。

        Args:
            data: 原始数据列表
            pred_field: 当前任务的预测结果字段名（可选，默认使用self.pred_field）
            gt_field: 当前任务的ground truth字段名（可选，默认使用self.gt_field）

        Returns:
            预处理后的样本列表（已添加构建prompt所需的字段）
        """
        # 使用传入的字段名或实例默认值
        pf = pred_field if pred_field is not None else self.pred_field
        gf = gt_field if gt_field is not None else self.gt_field
        prepared = []
        for sample in data:
            new_sample = dict(sample)  # 浅拷贝

            # 自动检测OursBench格式
            if "messages" in sample:
                from .prompt_builder import PromptBuilder
                query, history = PromptBuilder.extract_from_messages(sample["messages"])
                new_sample["_query"] = query
                new_sample["_history"] = history

                # 映射字段
                if self.mode == "absolute":
                    # absolute模式：评估预测结果
                    response = sample.get(pf, sample.get("predict", ""))
                    new_sample["_response"] = response
                else:
                    # pairwise模式：预测结果 vs ground truth
                    new_sample["_response_a"] = sample.get(pf, sample.get("predict", ""))
                    new_sample["_response_b"] = sample.get(gf, "")

            prepared.append(new_sample)

        return prepared

    def _load_checkpoint(self, output_dir: str, suffix: Optional[str] = None) -> tuple:
        """
        加载断点文件

        Args:
            output_dir: 输出目录
            suffix: 文件后缀（可选，默认使用self._file_suffix）

        Returns:
            (all_results, completed_ids, sample_ids) 元组
            - all_results: 已完成的评估结果列表
            - completed_ids: 已完成的样本ID集合
            - sample_ids: 原始采样的ID集合（None表示未采样）
        """
        if not output_dir:
            return [], set(), None

        file_suffix = suffix if suffix is not None else self._file_suffix
        checkpoint_path = Path(output_dir) / f"intermediate_results_{file_suffix}.json"
        if not checkpoint_path.exists():
            return [], set(), None

        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)

            results = ckpt.get("results", [])
            completed_ids = set(ckpt.get("completed_ids", []))
            sample_ids_raw = ckpt.get("sample_ids")
            sample_ids = set(sample_ids_raw) if sample_ids_raw else None

            logger.info(
                f"发现断点文件，已评估 {len(completed_ids)} 个样本，"
                f"将跳过继续评估剩余样本"
            )
            return results, completed_ids, sample_ids

        except (json.JSONDecodeError, KeyError) as e:
            logger.warning(f"断点文件损坏，将从头开始: {e}")
            return [], set(), None

    def _save_checkpoint(
        self,
        output_dir: str,
        completed_ids: Set[str],
        results: List[Dict],
        sample_ids: Optional[List[str]] = None,
        suffix: Optional[str] = None
    ):
        """
        保存断点文件（线程安全）

        Args:
            output_dir: 输出目录
            completed_ids: 已完成的样本ID集合
            results: 已完成的评估结果列表
            sample_ids: 采样ID列表（如果有采样）
            suffix: 文件后缀（可选，默认使用self._file_suffix）
        """
        if not output_dir:
            return

        file_suffix = suffix if suffix is not None else self._file_suffix
        checkpoint_path = Path(output_dir) / f"intermediate_results_{file_suffix}.json"
        try:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump({
                    "completed_ids": list(completed_ids),
                    "results": results,
                    "mode": self.mode,
                    "sample_ids": sample_ids,
                }, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"保存断点失败: {e}")

    def _evaluate_task(
        self,
        data: List[Dict],
        output_dir: Optional[str],
        task: Dict[str, str],
        sample_ids_for_ckpt: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        评估单个任务（一个 pred_field 与 gt_field 的组合）

        包含：预处理 → 断点恢复 → 并行评估 → 聚合 → 保存文件

        Args:
            data: 原始数据列表（已采样的）
            output_dir: 输出目录
            task: 任务字典，含 pred_field / gt_field / suffix / label
            sample_ids_for_ckpt: 采样ID列表（用于断点续评）

        Returns:
            任务结果字典 {"aggregated": ..., "detailed_results": ..., "report": ..., "elapsed": ...}
        """
        task_start = time.time()
        logger.info(f"开始评估任务 [{task['label']}], {len(data)} 个样本")

        # 读取配置
        output_config = self.config.get("evaluation", {}).get("output", {})
        save_intermediate = output_config.get("save_intermediate", False)
        enable_resume = save_intermediate and self._resume and not self._no_resume

        # 错误重试（在断点恢复之前执行）
        if self._retry_errors and output_dir:
            self.retry_error_samples(
                data, output_dir, task, sample_ids_for_ckpt
            )

        # 预处理样本（使用任务特定的字段名）
        prepared_data = self._prepare_samples(
            data,
            pred_field=task["pred_field"],
            gt_field=task["gt_field"] if task["gt_field"] else None
        )

        # 加载断点
        all_results = []
        completed_ids = set()
        ckpt_sample_ids = None

        if enable_resume and output_dir:
            all_results, completed_ids, ckpt_sample_ids = self._load_checkpoint(
                output_dir, suffix=task["suffix"]
            )

        # 确定评估范围：断点恢复 or 重新采样
        if ckpt_sample_ids is not None:
            prepared_data = [s for s in prepared_data if s.get("id") in ckpt_sample_ids]
            logger.info(f"断点续评: 恢复原始采样 {len(prepared_data)} 个样本")
        elif sample_ids_for_ckpt is not None:
            prepared_data = [s for s in prepared_data if s.get("id") in sample_ids_for_ckpt]

        # 过滤已完成样本
        remaining = [s for s in prepared_data if s.get("id", str(s.get("id"))) not in completed_ids]
        skipped = len(prepared_data) - len(remaining)
        if skipped > 0:
            logger.info(f"[{task['label']}] 跳过已完成 {skipped} 个样本，剩余 {len(remaining)} 个待评估")
        prepared_data = remaining

        if len(prepared_data) == 0:
            logger.info(f"[{task['label']}] 所有样本已完成，无需评估")
        else:
            # 线程安全锁，保护断点文件写入
            ckpt_lock = threading.Lock()

            # 建立 sample_id -> sample 映射，用于错误时提取上下文
            sample_map = {}
            for s in prepared_data:
                sid = s.get("id", "")
                sample_map[sid] = s

            with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
                futures = {}
                for idx, sample in enumerate(prepared_data):
                    sample_id = sample.get("id", str(idx))
                    future = executor.submit(
                        self._evaluate_single_sample,
                        sample_id,
                        sample
                    )
                    futures[future] = sample_id

                completed_in_loop = 0
                for future in tqdm(
                    as_completed(futures), total=len(futures),
                    desc=f"评估 [{task['label']}]"
                ):
                    sample_id = futures[future]
                    try:
                        result = future.result()
                        all_results.append(result)
                    except Exception as e:
                        logger.error(f"样本 {sample_id} 评估失败: {e}")
                        error_result = {
                            "sample_id": sample_id,
                            "error": str(e)
                        }
                        if sample_id in sample_map:
                            error_result["context"] = self._extract_sample_context(sample_map[sample_id])
                        all_results.append(error_result)

                    # 批量保存断点（每 save_interval 个样本保存一次）
                    completed_in_loop += 1
                    if save_intermediate and output_dir:
                        with ckpt_lock:
                            completed_ids.add(sample_id)
                            if completed_in_loop % self.save_interval == 0:
                                self._save_checkpoint(
                                    output_dir, completed_ids, all_results,
                                    sample_ids_for_ckpt, suffix=task["suffix"]
                                )

                # 最后保存一次确保所有数据写入
                if save_intermediate and output_dir and completed_in_loop % self.save_interval != 0:
                    with ckpt_lock:
                        self._save_checkpoint(
                            output_dir, completed_ids, all_results,
                            sample_ids_for_ckpt, suffix=task["suffix"]
                        )

        # 聚合结果
        aggregated = self.result_aggregator.aggregate_all_samples(all_results, mode=self.mode)

        # 生成报告
        model_names = [client.name for client in self.model_clients]
        report = self.result_aggregator.generate_report(aggregated, model_names, mode=self.mode)

        # 保存最终结果并清理断点
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            results_file = output_path / f"evaluation_results_{task['suffix']}.json"
            with open(results_file, "w", encoding="utf-8") as f:
                json.dump({
                    "mode": self.mode,
                    "pred_field": task["pred_field"],
                    "gt_field": task.get("gt_field", ""),
                    "label": task["label"],
                    "aggregated": aggregated,
                    "detailed_results": all_results
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"详细结果已保存: {results_file}")

            report_file = output_path / f"evaluation_report_{task['suffix']}.txt"
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(report)
            logger.info(f"评估报告已保存: {report_file}")

            # 清理断点文件（全部完成后）
            checkpoint_path = output_path / f"intermediate_results_{task['suffix']}.json"
            if checkpoint_path.exists():
                checkpoint_path.unlink()
                logger.info("断点文件已清理")

        # 任务耗时
        task_elapsed = time.time() - task_start
        hours, rem = divmod(task_elapsed, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours > 0:
            elapsed_str = f"{int(hours)}h {int(minutes)}m {seconds:.1f}s"
        elif minutes > 0:
            elapsed_str = f"{int(minutes)}m {seconds:.1f}s"
        else:
            elapsed_str = f"{seconds:.1f}s"

        logger.info(f"任务 [{task['label']}] 完成, 耗时 {elapsed_str}")
        if self.mode == "pairwise":
            logger.info(
                f"  [{task['label']}] Win Rate: {aggregated.get('win_rate', 0):.1%}, "
                f"Lose Rate: {aggregated.get('lose_rate', 0):.1%}, "
                f"Tie Rate: {aggregated.get('tie_rate', 0):.1%}"
            )
        else:
            logger.info(
                f"  [{task['label']}] 平均综合分: {aggregated.get('avg_overall_score', 0):.2f}/5"
            )

        # 打印报告
        print(f"\n--- [{task['label']}] ---")
        print(report)

        return {
            "aggregated": aggregated,
            "detailed_results": all_results,
            "report": report,
            "elapsed": task_elapsed
        }

    @staticmethod
    def _format_elapsed(seconds: float) -> str:
        """格式化耗时"""
        hours, rem = divmod(seconds, 3600)
        minutes, secs = divmod(rem, 60)
        if hours > 0:
            return f"{int(hours)}h {int(minutes)}m {secs:.1f}s"
        elif minutes > 0:
            return f"{int(minutes)}m {secs:.1f}s"
        else:
            return f"{secs:.1f}s"

    def _generate_summary_report(self, task_results: Dict[str, Dict[str, Any]]) -> str:
        """
        生成多任务合并报告

        Args:
            task_results: 各任务的结果字典 {label: {aggregated, report, elapsed, ...}}

        Returns:
            合并报告文本
        """
        lines = []
        lines.append("=" * 60)
        lines.append("LLM as Judge 多任务评估汇总报告")
        lines.append("=" * 60)
        lines.append("")
        lines.append(f"评估模式: {self.mode}")
        lines.append(f"任务数: {len(task_results)}")
        lines.append(f"Judge模型: {', '.join(client.name for client in self.model_clients)}")
        lines.append("")

        if self.mode == "pairwise":
            lines.append(f"{'任务':<50} {'Win Rate':>10} {'Lose Rate':>11} {'Tie Rate':>10} {'Avg GSB':>9} {'耗时':>12}")
            lines.append("-" * 102)
            for label, tr in task_results.items():
                agg = tr.get("aggregated", {})
                elapsed = self._format_elapsed(tr.get("elapsed", 0))
                lines.append(
                    f"{label:<50} {agg.get('win_rate', 0):>9.1%} "
                    f"{agg.get('lose_rate', 0):>10.1%} {agg.get('tie_rate', 0):>9.1%} "
                    f"{agg.get('avg_gsb_score', 0):>9.3f} {elapsed:>12}"
                )
        else:
            lines.append(f"{'任务':<50} {'平均分':>8} {'最低分':>8} {'最高分':>8} {'一致率':>9} {'耗时':>12}")
            lines.append("-" * 95)
            for label, tr in task_results.items():
                agg = tr.get("aggregated", {})
                elapsed = self._format_elapsed(tr.get("elapsed", 0))
                lines.append(
                    f"{label:<50} {agg.get('avg_overall_score', 0):>7.2f}/5 "
                    f"{agg.get('min_score', 0):>7.2f} {agg.get('max_score', 0):>7.2f} "
                    f"{agg.get('consistent_rate', 0):>8.1%} {elapsed:>12}"
                )

        lines.append("")
        lines.append("=" * 60)
        return "\n".join(lines)

    def evaluate(
        self,
        data: List[Dict],
        output_dir: Optional[str] = None,
        sample_size: Optional[int] = None,
        mode: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行评估流程（支持多字段pred_field）

        计算所有评估任务，逐个执行，每个任务产出独立的结果文件。
        最后生成合并报告。

        Args:
            data: 测试数据列表
            output_dir: 输出目录（可选）
            sample_size: 采样数量（可选）
            mode: 评估模式覆盖（可选）

        Returns:
            评估结果字典，含 task_results / mode / pred_fields / summary_report
        """
        if mode:
            self.mode = mode

        total_start = time.time()

        # 采样（只采样一次，所有任务共用同一批样本）
        if sample_size and sample_size < len(data):
            import random
            data = random.sample(data, sample_size)
            sample_ids_for_ckpt = [s.get("id", str(i)) for i, s in enumerate(data)]
            logger.info(f"采样 {sample_size} 个样本进行评估（所有任务共用）")
        else:
            sample_ids_for_ckpt = None

        # 计算所有评估任务
        tasks = self._compute_tasks()

        logger.info(f"共 {len(tasks)} 个评估任务:")
        for t in tasks:
            logger.info(f"  - {t['label']}")

        # 执行任务（支持并行）
        task_results = {}
        if self._parallel_tasks and len(tasks) > 1:
            logger.info(f"启用多任务并行执行，{len(tasks)} 个任务同时运行")
            with ThreadPoolExecutor(max_workers=len(tasks)) as task_executor:
                future_to_task = {}
                for task in tasks:
                    future = task_executor.submit(
                        self._evaluate_task,
                        data, output_dir, task, sample_ids_for_ckpt
                    )
                    future_to_task[future] = task

                for future in as_completed(future_to_task):
                    task = future_to_task[future]
                    try:
                        tr = future.result()
                        task_results[task["label"]] = tr
                    except Exception as e:
                        logger.error(f"任务 [{task['label']}] 执行失败: {e}", exc_info=True)
                        task_results[task["label"]] = {
                            "aggregated": {},
                            "detailed_results": [],
                            "report": f"任务执行失败: {e}",
                            "elapsed": 0,
                            "error": str(e)
                        }
        else:
            # 原有串行逻辑
            for task in tasks:
                logger.info(f"{'='*60}")
                logger.info(f"执行任务: {task['label']}")
                logger.info(f"{'='*60}")
                try:
                    tr = self._evaluate_task(data, output_dir, task, sample_ids_for_ckpt)
                    task_results[task["label"]] = tr
                except Exception as e:
                    logger.error(f"任务 [{task['label']}] 执行失败: {e}", exc_info=True)
                    task_results[task["label"]] = {
                        "aggregated": {},
                        "detailed_results": [],
                        "report": f"任务执行失败: {e}",
                        "elapsed": 0,
                        "error": str(e)
                    }

        # 生成合并报告
        summary_report = self._generate_summary_report(task_results)
        print("\n" + summary_report)

        # 保存合并结果
        if output_dir:
            output_path = Path(output_dir)
            output_path.mkdir(parents=True, exist_ok=True)

            all_results_file = output_path / "all_tasks_results.json"
            with open(all_results_file, "w", encoding="utf-8") as f:
                json.dump({
                    "mode": self.mode,
                    "pred_fields": self.pred_fields,
                    "gt_field": self.gt_field,
                    "task_results": {
                        label: {
                            "aggregated": tr["aggregated"],
                            "elapsed": tr["elapsed"]
                        }
                        for label, tr in task_results.items()
                    }
                }, f, ensure_ascii=False, indent=2)
            logger.info(f"合并结果已保存: {all_results_file}")

            all_report_file = output_path / "all_tasks_report.txt"
            with open(all_report_file, "w", encoding="utf-8") as f:
                f.write(summary_report)
                f.write("\n\n")
                # 附加每个任务的详细报告
                for label, tr in task_results.items():
                    f.write(f"\n{'='*60}\n")
                    f.write(f"任务: {label}\n")
                    f.write(f"{'='*60}\n")
                    f.write(tr.get("report", ""))
                    f.write("\n")
            logger.info(f"合并报告已保存: {all_report_file}")

        # 总耗时
        total_elapsed = time.time() - total_start
        elapsed_str = self._format_elapsed(total_elapsed)
        logger.info(f"全部任务完成，总耗时: {elapsed_str}")
        print(f"\n总耗时: {elapsed_str}")

        return {
            "task_results": task_results,
            "mode": self.mode,
            "pred_fields": self.pred_fields,
            "gt_field": self.gt_field,
            "summary_report": summary_report
        }

    @staticmethod
    def _print_evaluation_prompt(sample_id: str, messages: List[Dict[str, str]]):
        """
        打印评估prompt到控制台（调试用）

        Args:
            sample_id: 样本ID
            messages: 消息列表
        """
        sep = "=" * 70
        print(f"\n{sep}")
        print(f"[DEBUG] 样本 {sample_id} 的评估Prompt")
        print(sep)
        for i, msg in enumerate(messages):
            role = msg.get("role", "unknown").upper()
            content = msg.get("content", "")
            print(f"\n--- {role} ---")
            print(content)
        print(f"{sep}\n")

    @staticmethod
    def _extract_sample_context(sample: Dict[str, Any]) -> Dict[str, Any]:
        """
        从样本中提取原始数据字段，用于保存到结果中

        Args:
            sample: 样本数据（可能已预处理）

        Returns:
            原始数据上下文字典
        """
        context = {}

        # query
        if "_query" in sample:
            context["query"] = sample["_query"]
        elif "query" in sample:
            context["query"] = sample["query"]

        # history
        if "_history" in sample:
            context["history"] = sample["_history"]
        elif "history" in sample:
            context["history"] = sample["history"]

        # response（absolute模式要评估的字段）
        for key in ("_response", "response"):
            if key in sample and sample[key]:
                context["response"] = sample[key]
                break

        # response_a（pairwise模式，含OursBench的pred_plan/predict）
        for key in ("_response_a", "response_a", "pred_plan", "predict"):
            if key in sample and sample[key]:
                context["response_a"] = sample[key]
                break

        # response_b（pairwise模式，含OursBench的gt-plan）
        for key in ("_response_b", "response_b", "gt-plan"):
            if key in sample and sample[key]:
                context["response_b"] = sample[key]
                break

        # 原始输入中的gt-plan和gt-tools（如果有）
        if "gt-plan" in sample and sample["gt-plan"]:
            context["gt_plan"] = sample["gt-plan"]
        if "gt-tools" in sample and sample["gt-tools"]:
            context["gt_tools"] = sample["gt-tools"]

        return context

    def _call_single_judge(
        self,
        client: "ModelClient",
        messages: List[Dict[str, str]],
        sample_id: str
    ) -> Dict[str, Any]:
        """
        在线程池中并行安全地调用单个Judge模型

        每个调用包含 chat_with_retry（带线性退避重试）和结果解析。
        此方法被 _evaluate_single_sample 和 retry_error_samples 在线程池中并发调用。

        Args:
            client: 模型客户端
            messages: 构建好的评估messages
            sample_id: 样本ID（仅用于日志）

        Returns:
            gsb_scorer.parse_judge_response 的结果字典

        Raises:
            Exception: 调用/解析失败时抛出（由上层统一处理）
        """
        response = client.chat_with_retry(
            messages=messages,
            retry_times=self.retry_times,
            retry_delay=self.retry_delay,
            use_backoff=True
        )
        return self.gsb_scorer.parse_judge_response(
            response,
            client.name,
            mode=self.mode
        )

    def _evaluate_single_sample(
        self,
        sample_id: str,
        sample: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        评估单个样本（多Judge模型并行调用）

        Args:
            sample_id: 样本ID
            sample: 样本数据（可能已预处理）

        Returns:
            评估结果字典（含原始数据上下文）
        """
        # 提取原始数据上下文
        context = self._extract_sample_context(sample)

        # 根据模式构建prompt
        if self.mode == "absolute":
            messages, data_format = self._build_absolute_messages(sample)
        else:
            messages, data_format = self._build_pairwise_messages(sample)

        # 打印评估prompt（调试用）
        if self.print_prompt:
            self._print_evaluation_prompt(sample_id, messages)

        # 并行调用多个Judge模型
        judge_results = []
        model_count = len(self.model_clients)

        with ThreadPoolExecutor(max_workers=model_count) as judge_executor:
            future_to_client = {}
            for client in self.model_clients:
                future = judge_executor.submit(
                    self._call_single_judge,
                    client, messages, sample_id
                )
                future_to_client[future] = client

            for future in as_completed(future_to_client):
                client = future_to_client[future]
                try:
                    result = future.result()
                except Exception as e:
                    logger.error(f"模型 {client.name} 评估样本 {sample_id} 失败: {e}")
                    result = {
                        "model": client.name,
                        "verdict": "SAME",
                        "overall_score": 3,
                        "reasoning": "",
                        "scores": None,
                        "gsb_score": 0,
                        "parse_success": False,
                        "error": str(e)
                    }
                judge_results.append(result)

        # 聚合多模型结果
        aggregated = self.result_aggregator.aggregate_single_sample(
            sample_id,
            judge_results,
            mode=self.mode
        )

        # 附带原始数据上下文
        aggregated["context"] = context

        return aggregated

    def collect_error_samples(
        self,
        output_dir: str,
        task: Dict[str, str]
    ) -> List[tuple]:
        """
        扫描已有评估结果文件，找出需要重试的错误条目

        Args:
            output_dir: 输出目录
            task: 任务字典，含 suffix 等

        Returns:
            list of (sample_id, [failed_model_names]) 元组
            每个元组表示该样本的哪些Judge模型调用需要重试
        """
        results_path = Path(output_dir) / f"evaluation_results_{task['suffix']}.json"
        if not results_path.exists():
            logger.info(f"结果文件不存在，无需重试: {results_path}")
            return []

        with open(results_path, "r", encoding="utf-8") as f:
            existing = json.load(f)

        detailed_results = existing.get("detailed_results", [])
        error_items = []

        for item in detailed_results:
            sample_id = item.get("sample_id", "")
            all_judges = item.get("all_judge_results", [])

            # 找出 parse_success=False 或有 error 的 judge
            failed_judges = [
                jr.get("model", "unknown")
                for jr in all_judges
                if not jr.get("parse_success", True) or "error" in jr
            ]

            if failed_judges:
                error_items.append((sample_id, failed_judges))

        logger.info(
            f"扫描到 {len(error_items)} 个错误样本（来自 [{task['label']}]）"
        )
        return error_items

    def retry_error_samples(
        self,
        data: List[Dict],
        output_dir: str,
        task: Dict[str, str],
        sample_ids_for_ckpt: Optional[List[str]] = None
    ):
        """
        重试任务中的错误样本

        流程:
        1. 扫描已有结果文件找出错误条目
        2. 为每个错误样本重新构建prompt
        3. 仅对出错的Judge模型并行重新调用
        4. 用新结果更新原结果文件（包括重新聚合）

        Args:
            data: 原始数据列表（已采样的）
            output_dir: 输出目录
            task: 任务字典
            sample_ids_for_ckpt: 采样ID列表
        """
        error_items = self.collect_error_samples(output_dir, task)
        if not error_items:
            logger.info(f"[{task['label']}] 没有错误数据需要重试")
            return

        total_errors = len(error_items)
        total_calls = sum(len(models) for _, models in error_items)
        logger.info(
            f"[{task['label']}] 开始重试 {total_errors} 个样本"
            f"中的 {total_calls} 个失败调用"
        )

        # 读取现有结果文件
        results_path = Path(output_dir) / f"evaluation_results_{task['suffix']}.json"
        with open(results_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        detailed_results = existing.get("detailed_results", [])

        # 构建 sample_id -> detailed_result 索引
        result_index = {r.get("sample_id", ""): r for r in detailed_results}

        # 构建 sample_id -> sample 映射
        prepared_data = self._prepare_samples(
            data,
            pred_field=task["pred_field"],
            gt_field=task["gt_field"] if task["gt_field"] else None
        )
        if sample_ids_for_ckpt:
            sample_ids_set = set(sample_ids_for_ckpt)
            prepared_data = [s for s in prepared_data if s.get("id") in sample_ids_set]
        sample_map = {s.get("id", ""): s for s in prepared_data}

        # 构建 model_name -> client 映射
        client_map = {c.name: c for c in self.model_clients}

        retry_success = 0
        retry_failed = 0

        pbar = tqdm(total=total_errors, desc=f"重试错误 [{task['label']}]")
        for batch_idx, (sample_id, failed_models) in enumerate(error_items):
            sample = sample_map.get(sample_id)
            if not sample:
                tqdm.write(f"  样本 {sample_id} 在源数据中找不到，跳过")
                pbar.update(1)
                continue

            # 重建prompt
            if self.mode == "absolute":
                messages, _ = self._build_absolute_messages(sample)
            else:
                messages, _ = self._build_pairwise_messages(sample)

            # 只获取出错的client
            clients_to_retry = [
                client_map[m] for m in failed_models if m in client_map
            ]

            # 并行调用出错的模型
            new_judge_results = {}
            with ThreadPoolExecutor(max_workers=max(len(clients_to_retry), 1)) as executor:
                future_to_model = {}
                for client in clients_to_retry:
                    future = executor.submit(
                        self._call_single_judge,
                        client, messages, sample_id
                    )
                    future_to_model[future] = client.name

                for future in as_completed(future_to_model):
                    model_name = future_to_model[future]
                    try:
                        result = future.result()
                        new_judge_results[model_name] = result
                    except Exception as e:
                        new_judge_results[model_name] = {
                            "model": model_name,
                            "verdict": "SAME",
                            "overall_score": 3,
                            "reasoning": "",
                            "scores": None,
                            "gsb_score": 0,
                            "parse_success": False,
                            "error": str(e)
                        }

            # 更新结果文件中的条目
            if sample_id in result_index:
                existing_entry = result_index[sample_id]
                all_judge_results = existing_entry.get("all_judge_results", [])

                # 替换出错的 judge_result
                updated_results = []
                for jr in all_judge_results:
                    model_name = jr.get("model", "")
                    if model_name in new_judge_results:
                        updated_results.append(new_judge_results[model_name])
                        if new_judge_results[model_name].get("parse_success", True):
                            retry_success += 1
                        else:
                            retry_failed += 1
                    else:
                        updated_results.append(jr)

                # 重新聚合
                aggregated = self.result_aggregator.aggregate_single_sample(
                    sample_id, updated_results, mode=self.mode
                )
                # 保留 context
                aggregated["context"] = existing_entry.get("context", {})
                result_index[sample_id] = aggregated

            # 定期保存
            if (batch_idx + 1) % self.save_interval == 0 or batch_idx == total_errors - 1:
                updated_results_list = list(result_index.values())
                # 重新计算整体聚合
                new_aggregated = self.result_aggregator.aggregate_all_samples(
                    updated_results_list, mode=self.mode
                )
                existing["detailed_results"] = updated_results_list
                existing["aggregated"] = new_aggregated

                with open(results_path, "w", encoding="utf-8") as f:
                    json.dump(existing, f, ensure_ascii=False, indent=2)
                tqdm.write(
                    f"  [保存] 已更新 {batch_idx + 1}/{total_errors}"
                    f" 条错误数据到 {results_path}"
                )

            pbar.update(1)
        pbar.close()

        logger.info(
            f"[{task['label']}] 错误重试完成: "
            f"成功 {retry_success}, 仍失败 {retry_failed}"
        )

    def _build_pairwise_messages(self, sample: Dict[str, Any]) -> tuple:
        """构建pairwise模式的messages"""
        # 优先使用预处理字段
        if "_query" in sample:
            return self.prompt_builder.build_pairwise_prompt(
                query=sample["_query"],
                response_a=sample.get("_response_a", ""),
                response_b=sample.get("_response_b", ""),
                history=sample.get("_history")
            ), "oursbench"

        # 标准格式
        return self.prompt_builder.build_pairwise_prompt(
            query=sample.get("query", ""),
            response_a=sample.get("response_a", ""),
            response_b=sample.get("response_b", ""),
            history=sample.get("history")
        ), "standard"

    def _build_absolute_messages(self, sample: Dict[str, Any]) -> tuple:
        """构建absolute模式的messages"""
        if "_query" in sample:
            return self.prompt_builder.build_absolute_prompt(
                query=sample["_query"],
                response=sample.get("_response", ""),
                history=sample.get("_history")
            ), "oursbench"

        return self.prompt_builder.build_absolute_prompt(
            query=sample.get("query", ""),
            response=sample.get("response", ""),
            history=sample.get("history")
        ), "standard"

    def validate_connections(self) -> Dict[str, bool]:
        """验证所有模型连接"""
        results = {}
        for client in self.model_clients:
            results[client.name] = client.validate_connection()
        return results


def load_test_data(data_path: str) -> List[Dict[str, Any]]:
    """
    加载测试数据

    Args:
        data_path: 数据文件路径（JSON格式）

    Returns:
        测试数据列表
    """
    path = Path(data_path)

    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在: {data_path}")

    with open(path, "r", encoding="utf-8") as f:
        if path.suffix == ".json":
            data = json.load(f)
        elif path.suffix == ".jsonl":
            data = [json.loads(line) for line in f]
        else:
            raise ValueError(f"不支持的数据格式: {path.suffix}")

    logger.info(f"加载 {len(data)} 条测试数据")
    return data
