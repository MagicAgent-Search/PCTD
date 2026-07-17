"""
主评估脚本 - LLM as Judge评估入口
"""

import argparse
import logging
import sys
from pathlib import Path

# 添加项目根目录到sys.path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from evaluation.gsb.core import JudgeEngine
from evaluation.gsb.core.judge_engine import load_test_data


def setup_logging(log_level: str = "INFO", log_file: str = None):
    """配置日志"""
    level = getattr(logging, log_level.upper(), logging.INFO)

    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers
    )


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="LLM as Judge评估系统")

    parser.add_argument(
        "--config_dir",
        type=str,
        default="./evaluation/gsb/config",
        help="配置文件目录路径"
    )
    parser.add_argument(
        "--input_file",
        type=str,
        required=True,
        help="测试数据文件路径（JSON格式）"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./evaluation/gsb/outputs",
        help="输出目录路径"
    )
    parser.add_argument(
        "--sample_size",
        type=int,
        default=None,
        help="采样数量（默认评估全部）"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default=None,
        choices=["pairwise", "absolute"],
        help="评估模式: pairwise（两两比较）| absolute（绝对评分），默认使用配置文件设置"
    )
    parser.add_argument(
        "--data_format",
        type=str,
        default="auto",
        choices=["auto", "oursbench", "standard"],
        help="输入数据格式: auto（自动检测）| oursbench | standard"
    )
    parser.add_argument(
        "--pred_field",
        type=str,
        default=None,
        help="预测结果字段名，支持逗号分隔多个字段（如 --pred_field 'field1,field2,field3'），覆盖配置文件中的设置"
    )
    parser.add_argument(
        "--gt_field",
        type=str,
        default=None,
        help="ground truth字段名（如 gt-plan），覆盖配置文件中的设置"
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别"
    )
    parser.add_argument(
        "--validate",
        action="store_true",
        help="仅验证模型连接，不执行评估"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=None,
        help="启用断点续跑（从上次中断处继续评估）"
    )
    parser.add_argument(
        "--no_resume",
        action="store_true",
        default=False,
        help="禁用断点续跑，强制重新评估所有样本"
    )
    parser.add_argument(
        "--retry_errors",
        action="store_true",
        default=False,
        help="扫描已有结果文件中的错误条目并重新评估"
    )
    parser.add_argument(
        "--parallel_tasks",
        action="store_true",
        default=False,
        help="启用多任务并行执行（当有多个pred_field时生效）"
    )

    args = parser.parse_args()

    # 配置日志
    setup_logging(args.log_level)
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("LLM as Judge评估系统启动")
    logger.info(f"评估模式: {args.mode or '(使用配置文件)'}, pred_field: {args.pred_field or '(使用配置文件)'}, gt_field: {args.gt_field or '(使用配置文件)'}")
    logger.info(f"数据格式: {args.data_format}")
    logger.info("=" * 60)

    try:
        # 初始化评估引擎
        logger.info(f"加载配置: {args.config_dir}")
        engine = JudgeEngine(config_dir=args.config_dir, mode=args.mode, pred_field=args.pred_field, gt_field=args.gt_field)

        # 验证模式
        if args.validate:
            logger.info("验证模型连接...")
            results = engine.validate_connections()
            for model_name, is_valid in results.items():
                status = "连接正常" if is_valid else "连接失败"
                logger.info(f"  {model_name}: {status}")

            all_valid = all(results.values())
            if all_valid:
                logger.info("所有模型连接正常")
                sys.exit(0)
            else:
                logger.error("部分模型连接失败")
                sys.exit(1)

        # 参数冲突校验
        if args.no_resume and args.resume:
            logger.error("--resume 和 --no_resume 不能同时使用")
            sys.exit(1)

        # --retry_errors 模式下自动启用 --resume
        if args.retry_errors and not args.resume and not args.no_resume:
            logger.info("--retry_errors 已指定，自动启用断点续跑")
            args.resume = True

        # 设置运行时选项
        engine.set_runtime_options(
            resume=args.resume,
            no_resume=args.no_resume,
            retry_errors=args.retry_errors,
            parallel_tasks=args.parallel_tasks
        )

        # 加载测试数据
        logger.info(f"加载测试数据: {args.input_file}")
        data = load_test_data(args.input_file)

        # 执行评估
        logger.info(f"开始评估（{engine.mode}模式）...")
        results = engine.evaluate(
            data=data,
            output_dir=args.output_dir,
            sample_size=args.sample_size
        )

        logger.info("评估完成")
        task_results = results.get("task_results", {})
        for label, tr in task_results.items():
            agg = tr.get("aggregated", {})
            if engine.mode == "pairwise":
                logger.info(
                    f"[{label}] Win Rate: {agg.get('win_rate', 0):.1%}, "
                    f"Lose Rate: {agg.get('lose_rate', 0):.1%}, "
                    f"Tie Rate: {agg.get('tie_rate', 0):.1%}"
                )
            else:
                logger.info(
                    f"[{label}] 平均综合分: {agg.get('avg_overall_score', 0):.2f}/5"
                )

    except FileNotFoundError as e:
        logger.error(f"文件不存在: {e}")
        sys.exit(1)
    except Exception as e:
        logger.error(f"评估失败: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
