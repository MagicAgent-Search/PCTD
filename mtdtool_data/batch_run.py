"""
批量运行脚本 - 遍历不同的 num_groups 和 num_rounds 组合
"""
import os
import sys
import json
import subprocess
import time
from datetime import datetime

# 批量配置 - 为每个 num_rounds 指定对应的 num_groups 列表
# 格式: {num_rounds: [num_groups列表]}
ROUNDS_GROUPS_CONFIG = {
    2: [30],
    3: [30],



}

# 其他固定配置
BASE_CONFIG = {
    "reuse_first_round_prob": 0,
    "max_pool_size": 100,
    "min_tools": 1,
    "max_tools": 3,
    "sampling_strategy": "RANDOM",
    "scene_id": None,
    "enable_rule_injection": True,
    "enable_tool_generalization": True,
    "decomposition_enabled": True,
    "force_first_round_states": False,
}

# 路径
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(BASE_DIR, "data", "generation_config.json")
DIALOG_GENERATOR = os.path.join(BASE_DIR, "01_dialog_generator.py")


def run_single_config(num_groups, num_rounds, run_id):
    """运行单个配置"""
    # 生成配置
    config = BASE_CONFIG.copy()
    config["num_groups"] = num_groups
    config["num_rounds"] = num_rounds

    # 保存配置文件
    with open(CONFIG_FILE, 'w', encoding='utf-8') as f:
        json.dump(config, f, indent=4, ensure_ascii=False)

    # 输出文件名带配置信息
    output_file = os.path.join(BASE_DIR, f"dialog_dataset_g{num_groups}_r{num_rounds}.xlsx")

    print(f"\n{'='*60}")
    print(f"[{run_id}] 运行配置: num_groups={num_groups}, num_rounds={num_rounds}")
    print(f"输出文件: {output_file}")
    print(f"{'='*60}")

    # 运行 dialog_generator.py (使用当前 Python 解释器)
    start_time = time.time()
    try:
        result = subprocess.run(
            [sys.executable, DIALOG_GENERATOR],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore',
            timeout=18000  # 1小时超时
        )

        elapsed = time.time() - start_time

        if result.returncode == 0:
            print(f"✓ 完成! 耗时: {elapsed:.1f}秒")

            # 重命名输出文件
            default_output = os.path.join(BASE_DIR, "dialog_dataset.xlsx")
            if os.path.exists(default_output):
                if os.path.exists(output_file):
                    os.remove(output_file)
                os.rename(default_output, output_file)
                print(f"✓ 输出已保存: {output_file}")
        else:
            print(f"✗ 失败! 错误信息:")
            print(result.stderr)

        return result.returncode == 0

    except subprocess.TimeoutExpired:
        print(f"✗ 超时! (超过1小时)")
        return False
    except Exception as e:
        print(f"✗ 异常: {e}")
        return False


def main():
    """批量运行主函数"""
    # 计算总组合数
    total_combinations = sum(len(groups) for groups in ROUNDS_GROUPS_CONFIG.values())

    print("="*60)
    print("批量运行对话数据生成")
    print("配置:")
    for num_rounds, groups_list in sorted(ROUNDS_GROUPS_CONFIG.items()):
        print(f"  num_rounds={num_rounds} -> num_groups={groups_list}")
    print(f"总组合数: {total_combinations}")
    print("="*60)

    start_time = time.time()
    results = []
    run_id = 1

    for num_rounds, groups_list in sorted(ROUNDS_GROUPS_CONFIG.items()):
        for num_groups in groups_list:
            success = run_single_config(num_groups, num_rounds, run_id)
            results.append({
                "run_id": run_id,
                "num_groups": num_groups,
                "num_rounds": num_rounds,
                "success": success
            })
            run_id += 1

    # 汇总统计
    total_elapsed = time.time() - start_time
    success_count = sum(1 for r in results if r["success"])
    fail_count = len(results) - success_count

    print("\n" + "="*60)
    print("批量运行完成!")
    print(f"总耗时: {total_elapsed/60:.1f} 分钟")
    print(f"成功: {success_count}, 失败: {fail_count}")
    print("="*60)

    # 保存运行记录
    log_file = os.path.join(BASE_DIR, f"batch_run_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(log_file, 'w', encoding='utf-8') as f:
        json.dump({
            "start_time": datetime.now().isoformat(),
            "total_elapsed_seconds": total_elapsed,
            "success_count": success_count,
            "fail_count": fail_count,
            "config": ROUNDS_GROUPS_CONFIG,
            "results": results
        }, f, indent=2, ensure_ascii=False)
    print(f"运行记录已保存: {log_file}")


if __name__ == "__main__":
    main()
