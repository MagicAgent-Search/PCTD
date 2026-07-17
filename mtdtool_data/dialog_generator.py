"""
对话数据生成器 - 主流程编排
支持多种采样策略、任务类型、场景标签分类
支持动态场景生成和任务分解
"""
import os
import random
import json
import logging
import asyncio
from llm_api_client import call_llm_async
from state_machine import ToolStateManager
from constants import STATUS_NONE, STATUS_ASK_DETAIL, STATUS_CANCEL, STATUS_EXECUTING, STATUS_FAILED, STATUS_RETRY, STATUS_REVOKE, STATUS_SELECT, STATUS_SILENT, STATUS_SUCCESS
from prompt_generator import (
    first_query_prompt, first_assistant_prompt,
    next_query_prompt, next_assistant_prompt
)
from data_loader import (
    generate_tools_data, generate_scenario_label,
    sample_tools_by_strategy, determine_task_type
)
from data_saver import save_to_excel
from config import (
    SamplingConfig, SamplingStrategy, GenerationConfig,
    PromptConfig, TaskType, ScenarioDimension
)
from task_splitter import decompose_query, process_decomposition_for_dialog

# 配置日志：同时输出到终端和文件
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(BASE_DIR, "dialog_generator.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.StreamHandler(),  # 终端输出
        logging.FileHandler(LOG_FILE, encoding='utf-8', mode='a'),  # 文件输出
    ]
)
logger = logging.getLogger(__name__)


# ================= 配置参数 =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EXCEL_FILE_PATH = os.path.join(BASE_DIR, "data", "tool_reference.xlsx")
EXCEL_FILE_WITH_FOLLOWUP = os.path.join(BASE_DIR, "data", "tool_reference_with_followup.xlsx")
OUTPUT_EXCEL_PATH = os.path.join(BASE_DIR, "dialog_dataset.xlsx")
CONFIG_FILE_PATH = os.path.join(BASE_DIR, "data", "generation_config.json")


def load_config_from_file():
    """从配置文件加载参数"""
    try:
        with open(CONFIG_FILE_PATH, 'r', encoding='utf-8') as f:
            config = json.load(f)
        logger.info(f"从配置文件加载参数: {CONFIG_FILE_PATH}")
        return config
    except FileNotFoundError:
        logger.warning(f"配置文件不存在: {CONFIG_FILE_PATH}，使用默认配置")
        return None
    except Exception as e:
        logger.warning(f"加载配置文件失败: {e}，使用默认配置")
        return None


# 加载外部配置
_external_config = load_config_from_file() or {}

# 采样策略配置
_strategy_str = _external_config.get("sampling_strategy", "RANDOM")
_strategy_map = {
    "RANDOM": SamplingStrategy.RANDOM,
    "SCENE": SamplingStrategy.SCENE,
    "GRAPH": SamplingStrategy.GRAPH
}

SAMPLING_CONFIG = SamplingConfig(
    strategy=_strategy_map.get(_strategy_str, SamplingStrategy.RANDOM),
    num_tools=0,
    min_tools=_external_config.get("min_tools", 2),
    max_tools=_external_config.get("max_tools", 4),
    scene_id=_external_config.get("scene_id"),
    scene_tools=_external_config.get("scene_tools")
)

# 生成配置
GENERATION_CONFIG = GenerationConfig(
    num_groups=_external_config.get("num_groups", 3),
    num_rounds=_external_config.get("num_rounds", 3),
    reuse_first_round_prob=_external_config.get("reuse_first_round_prob", 0),
    max_pool_size=_external_config.get("max_pool_size", 100),
    task_type_probs={
        TaskType.SINGLE_TASK_SINGLE_TOOL: 0.2,
        TaskType.SINGLE_TASK_MULTI_TOOL: 0.3,
        TaskType.MULTI_TASK_MULTI_TOOL: 0.5
    }
)

# Prompt 配置
PROMPT_CONFIG = PromptConfig(
    enable_rule_injection=_external_config.get("enable_rule_injection", True),
    enable_tool_generalization=_external_config.get("enable_tool_generalization", True),
    decomposition_enabled=_external_config.get("decomposition_enabled", True),
    candidate_set_size=3
)

# 首轮状态强制配置
FORCE_FIRST_ROUND_STATES = _external_config.get("force_first_round_states", True)  # 开关
# 开启后：最后一个工具强制静默，前面至少一个追问细节

# 输出当前配置信息
logger.info(f"当前配置: num_groups={GENERATION_CONFIG.num_groups}, num_rounds={GENERATION_CONFIG.num_rounds}, "
            f"min_tools={SAMPLING_CONFIG.min_tools}, max_tools={SAMPLING_CONFIG.max_tools}, "
            f"strategy={SAMPLING_CONFIG.strategy.value}, force_first_round_states={FORCE_FIRST_ROUND_STATES}")

# 并发控制
CONCURRENCY = 20          # 同时并发的组数
SAVE_INTERVAL = 100        # 每 N 组保存一次


def sample_task_type(task_type_probs: dict) -> TaskType:
    """根据概率分布采样任务类型"""
    types = list(task_type_probs.keys())
    weights = list(task_type_probs.values())
    return random.choices(types, weights=weights, k=1)[0]


async def generate_first_round_async(manager: ToolStateManager, excel_path: str, first_round_pool: list, tool_usage: dict = None):
    """
    生成首轮对话数据（异步版）
    
    Returns:
        dict: 首轮数据字典
    """
    # 采样工具（覆盖度感知）
    available_tools, tools = sample_tools_by_strategy(
        excel_path, SAMPLING_CONFIG, is_first_round=True, tool_usage=tool_usage
    )
    
    if not tools:
        return None
    
    # 更新工具使用计数
    if tool_usage is not None:
        for t in tools:
            tool_usage[t] = tool_usage.get(t, 0) + 1
    
    # 采样任务类型
    task_type = sample_task_type(GENERATION_CONFIG.task_type_probs)
    logger.info(f"任务类型: {task_type.value}, 工具数: {len(tools)}")
    
    # 生成初始状态
    first_task = manager.generate_initial_results(tools)

    # 首轮状态强制约束（如果开启）
    if FORCE_FIRST_ROUND_STATES and len(first_task) >= 2:
        first_task[-1] = STATUS_SILENT
        has_ask_detail = any(status == STATUS_ASK_DETAIL for status in first_task[:-1])
        if not has_ask_detail:
            ask_detail_idx = random.randint(0, len(first_task) - 2)
            first_task[ask_detail_idx] = STATUS_ASK_DETAIL
        logger.info(f"首轮状态强制约束已生效: 最后工具=静默, 存在追问细节, 状态列表={first_task}")
    
    # 生成首轮 query
    prompt_q1 = first_query_prompt(
        first_available_tools=available_tools,
        task_result=first_task,
        task_type=task_type.value,
        enable_rule_injection=PROMPT_CONFIG.enable_rule_injection,
        enable_tool_generalization=PROMPT_CONFIG.enable_tool_generalization,
        enable_decomposition=PROMPT_CONFIG.decomposition_enabled
    )
    logger.info(f"首轮 query prompt:\n{prompt_q1}")
    mock_first_query = await call_llm_async(prompt_q1)

    # 任务分解（如果启用，用 to_thread 避免阻塞事件循环）
    plan = ""
    if PROMPT_CONFIG.decomposition_enabled:
        decomp_result = await asyncio.to_thread(
            process_decomposition_for_dialog,
            query=mock_first_query,
            tools=tools,
            available_tools=available_tools
        )
        plan = decomp_result.get("raw_result", "")
    
    # 生成首轮 assistant 回复
    prompt_a1 = first_assistant_prompt(mock_first_query, available_tools, first_task)
    logger.info(f"首轮 assistant prompt:\n{prompt_a1}")
    mock_first_assistant = await call_llm_async(prompt_a1)
    
    scenario_label = ""

    return {
        "tools": tools,
        "available_tools": available_tools,
        "task_result": first_task,
        "query": mock_first_query,
        "output": mock_first_assistant,
        "task_type": task_type.value,
        "scenario_label": scenario_label,
        "plan": plan
    }


async def generate_next_round(
    manager: ToolStateManager,
    prev_data: dict,
    excel_path: str,
    round_id: int = 1
) -> dict:
    """
    生成次轮对话数据（异步版）
    """
    prev_tools = prev_data["tools"]
    prev_available_tools = prev_data["available_tools"]
    prev_task = prev_data["task_result"]
    prev_query = prev_data["query"]
    prev_assistant = prev_data["output"]
    
    current_tools, current_available_tools, todo_list, task_result, preserved_tools_info = manager.map_history_states(
        prev_tools, prev_available_tools, prev_task
    )
    
    context, final_tools, final_available_tools, final_todo, final_task, supplemented = manager.handle_context_and_supplement(
        current_tools, current_available_tools, todo_list, task_result, excel_path, round_id=round_id
    )
    
    query_instruction_states = []
    for todo, task in zip(final_todo, final_task):
        if todo == STATUS_NONE and task == STATUS_SILENT:
            query_instruction_states.append(STATUS_SUCCESS)
        else:
            query_instruction_states.append(todo)
    
    # 生成次轮 query
    prompt_q2 = next_query_prompt(
        context, final_available_tools, query_instruction_states,
        history_query=prev_query, history_answer=prev_assistant
    )
    logger.info(f"次轮 query prompt:\n{prompt_q2}")
    mock_next_query = await call_llm_async(prompt_q2)

    plan = ""
    if PROMPT_CONFIG.decomposition_enabled:
        decomp_result = await asyncio.to_thread(
            process_decomposition_for_dialog,
            query=mock_next_query, tools=final_tools, available_tools=final_available_tools,
            history_query=prev_query, history_answer=prev_assistant
        )
        plan = decomp_result.get("raw_result", "")

    # 生成次轮 assistant 回复
    prompt_a2 = next_assistant_prompt(mock_next_query, final_available_tools, final_task)
    logger.info(f"次轮 assistant prompt:\n{prompt_a2}")
    mock_next_assistant = await call_llm_async(prompt_a2)

    scenario_label = generate_scenario_label(
        prev_task, context=context,
        dimensions=GENERATION_CONFIG.scenario_dimensions, supplemented=supplemented
    )

    return {
        "tools": final_tools, "available_tools": final_available_tools,
        "task_result": final_task, "query": mock_next_query,
        "output": mock_next_assistant, "context": context,
        "scenario_label": scenario_label, "todo_list": todo_list,
        "plan": plan, "preserved_tools_info": preserved_tools_info
    }


async def generate_one_group(
    group_id: int, manager: ToolStateManager, tool_usage: dict,
    first_round_pool: list, pool_lock: asyncio.Lock, sem: asyncio.Semaphore
) -> list:
    """异步生成一组完整对话（所有轮次），返回该组所有 round data"""
    async with sem:
        dialog_id = group_id
        group_rounds = []
        reuse = False

        # 尝试复用历史首轮（需要加锁）
        if first_round_pool and random.random() < GENERATION_CONFIG.reuse_first_round_prob:
            async with pool_lock:
                if first_round_pool:
                    cached_data = random.choice(first_round_pool)
                    reuse = True
        
        if reuse:
            logger.info(f"[Group {group_id}] 复用首轮数据")
            first_tools = list(cached_data["tools"])
            first_available_tools = list(cached_data["available_tools"])
            first_task = list(cached_data["task_result"])
            mock_first_query = cached_data["query"]
            mock_first_assistant = cached_data["output"]
            task_type = cached_data.get("task_type", "未知")
            scenario_label = cached_data.get("scenario_label", "")
            plan = cached_data.get("plan", "")
        else:
            logger.info(f"[Group {group_id}] 生成全新首轮")
            # 加锁更新 tool_usage 和 first_round_pool
            async with pool_lock:
                first_round_data = await generate_first_round_async(
                    manager, EXCEL_FILE_PATH, first_round_pool, tool_usage
                )
                if first_round_data is None:
                    logger.warning(f"[Group {group_id}] 首轮生成失败，跳过")
                    return []
                if len(first_round_pool) < GENERATION_CONFIG.max_pool_size:
                    first_round_pool.append(first_round_data)
            
            first_tools = first_round_data["tools"]
            first_available_tools = first_round_data["available_tools"]
            first_task = first_round_data["task_result"]
            mock_first_query = first_round_data["query"]
            mock_first_assistant = first_round_data["output"]
            task_type = first_round_data["task_type"]
            scenario_label = first_round_data["scenario_label"]
            plan = first_round_data.get("plan", "")

        # 采样策略标签
        if SAMPLING_CONFIG.strategy == SamplingStrategy.SCENE:
            strategy_label = SAMPLING_CONFIG.scene_id or "场景采样"
        elif SAMPLING_CONFIG.strategy == SamplingStrategy.GRAPH:
            strategy_label = "图采样"
        else:
            strategy_label = "随机采样"

        # 首轮数据
        first_round_todo_list = ["null"] * len(first_task)
        first_preserved = [
            {"tool": first_tools[i], "available_tool": first_available_tools[i],
             "todo": "null", "task": first_task[i]}
            for i in range(len(first_tools))
        ]
        r0 = {
            "dialog_id": dialog_id, "round_id": 0, "context": "首轮",
            "scenario_label": scenario_label, "sampling_strategy": strategy_label,
            "query": mock_first_query, "tools": json.dumps(first_tools, ensure_ascii=False),
            "task_result": json.dumps(first_task, ensure_ascii=False),
            "available_tools": json.dumps(first_available_tools, ensure_ascii=False),
            "todo_list": json.dumps(first_round_todo_list, ensure_ascii=False),
            "task2todo": json.dumps([], ensure_ascii=False),
            "preserved_tools_info": json.dumps(first_preserved, ensure_ascii=False),
            "output": mock_first_assistant
        }
        if plan:
            r0["plan"] = plan
        group_rounds.append(r0)

        prev_data = {
            "tools": first_tools, "available_tools": first_available_tools,
            "task_result": first_task, "query": mock_first_query,
            "output": mock_first_assistant
        }

        # 次轮循环
        for round_id in range(1, GENERATION_CONFIG.num_rounds):
            logger.info(f"[Group {group_id}] 次轮 {round_id}")
            next_rd = await generate_next_round(manager, prev_data, EXCEL_FILE_PATH, round_id)
            next_plan = next_rd.get("plan", "")
            preserved_info = next_rd["preserved_tools_info"]
            task2todo = [
                {"task": prev_data["task_result"][i], "todo": item["todo"]}
                for i, item in enumerate(preserved_info)
            ]
            r = {
                "dialog_id": dialog_id, "round_id": round_id,
                "context": next_rd["context"], "scenario_label": next_rd["scenario_label"],
                "sampling_strategy": strategy_label, "query": next_rd["query"],
                "tools": json.dumps(next_rd["tools"], ensure_ascii=False),
                "task_result": json.dumps(next_rd["task_result"], ensure_ascii=False),
                "available_tools": json.dumps(next_rd["available_tools"], ensure_ascii=False),
                "todo_list": json.dumps(next_rd["todo_list"], ensure_ascii=False),
                "task2todo": json.dumps(task2todo, ensure_ascii=False),
                "preserved_tools_info": json.dumps(preserved_info, ensure_ascii=False),
                "output": next_rd["output"]
            }
            if next_plan:
                r["plan"] = next_plan
            group_rounds.append(r)
            prev_data = {
                "tools": next_rd["tools"], "available_tools": next_rd["available_tools"],
                "task_result": next_rd["task_result"], "query": next_rd["query"],
                "output": next_rd["output"]
            }

        return group_rounds


async def main_async():
    """异步主流程：多组并发生成对话数据集"""
    total = GENERATION_CONFIG.num_groups
    print(f"\n{'='*60}")
    print(f"对话语料生成器 - 异步并发版")
    print(f"总组数: {total} | 每组轮数: {GENERATION_CONFIG.num_rounds} | 并发数: {CONCURRENCY}")
    print(f"工具文件: {EXCEL_FILE_PATH}")
    print(f"{'='*60}\n")

    all_data = []
    first_round_pool = []
    tool_usage = {}
    pool_lock = asyncio.Lock()
    sem = asyncio.Semaphore(CONCURRENCY)

    for batch_start in range(1, total + 1, CONCURRENCY):
        batch_end = min(batch_start + CONCURRENCY - 1, total)
        logger.info(f"\n{'='*50}")
        logger.info(f"批次: Group {batch_start} ~ {batch_end}")
        logger.info(f"{'='*50}")

        tasks = []
        for gid in range(batch_start, batch_end + 1):
            mgr = ToolStateManager()
            tasks.append(generate_one_group(gid, mgr, tool_usage, first_round_pool, pool_lock, sem))

        batch_results = await asyncio.gather(*tasks)
        for group_rounds in batch_results:
            all_data.extend(group_rounds)

        # 每批结束时保存检查点
        temp_path = OUTPUT_EXCEL_PATH.replace(".xlsx", f"_checkpoint.xlsx")
        save_to_excel(all_data, temp_path)
        logger.info(f"[保存检查点] {len(all_data)} 条 -> {temp_path}")

        # 打印覆盖度统计
        used = len([v for v in tool_usage.values() if v > 0])
        total_tools = len(tool_usage)
        logger.info(f"工具覆盖度: {used}/{total_tools} ({100*used/max(total_tools,1):.1f}%)")

    # 最终保存
    logger.info(f"\n保存数据到 {OUTPUT_EXCEL_PATH}...")
    save_to_excel(all_data, OUTPUT_EXCEL_PATH)
    logger.info(f"保存完成！共 {len(all_data)} 条对话数据")

    # 最终覆盖度
    used = len([v for v in tool_usage.values() if v > 0])
    total_tools = len(tool_usage)
    logger.info(f"最终工具覆盖度: {used}/{total_tools} ({100*used/max(total_tools,1):.1f}%)")


def main():
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
