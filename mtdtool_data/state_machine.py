import random
import os
import pandas as pd
from typing import Dict, List, Tuple
from constants import (
    STATUS_SUCCESS, STATUS_EXECUTING, STATUS_FAILED,
    STATUS_ASK_DETAIL, STATUS_SELECT, STATUS_SILENT,
    STATUS_CANCEL, STATUS_REVOKE, STATUS_RETRY,
    STATUS_SUPPLEMENT_DETAIL, STATUS_NONE
)

# Excel 文件路径
EXCEL_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tool_status_reference.xlsx")


def load_tool_possible_statuses(excel_path: str = EXCEL_FILE_PATH) -> Dict[str, List[str]]:
    """
    加载工具的 possible_statuses 映射

    Args:
        excel_path: Excel 文件路径

    Returns:
        字典: {tool_name: [status1, status2, ...]}
    """
    try:
        df = pd.read_excel(excel_path)
        result = {}
        for _, row in df.iterrows():
            tool_name = str(row.get("tool_name", "")).strip()
            possible_statuses = row.get("possible_statuses", "")
            if pd.notna(possible_statuses) and possible_statuses:
                # 解析状态列表（逗号分隔）
                statuses = [s.strip() for s in str(possible_statuses).split(",") if s.strip()]
                result[tool_name] = statuses
        return result
    except Exception as e:
        print(f"加载工具状态信息失败: {e}")
        return {}


class ToolStateManager:
    """工具状态管理器：负责任务状态生成、状态转移、上下文管理"""

    def __init__(self, excel_path: str = EXCEL_FILE_PATH):
        # 加载工具状态映射
        self.tool_possible_statuses = load_tool_possible_statuses(excel_path)

        # 默认初始概率分布
        self.default_initial_probs = {
            STATUS_SUCCESS: 0.4, STATUS_EXECUTING: 0.05, STATUS_FAILED: 0.05,
            STATUS_ASK_DETAIL: 0.2, STATUS_SELECT: 0.15, STATUS_SILENT: 0.15
        }

        # 状态转移概率矩阵
        self.transition_probs = {
            STATUS_SUCCESS: {"todo_probs": {STATUS_REVOKE: 0.05, STATUS_NONE: 0.95}},
            STATUS_CANCEL: {"todo_probs": {STATUS_NONE: 1}, "task_probs": {STATUS_CANCEL: 1}},
            STATUS_FAILED: {"todo_probs": {STATUS_CANCEL: 0.05, STATUS_RETRY: 0.95}},
            STATUS_EXECUTING: {
                "todo_probs": {
                    STATUS_CANCEL: 0.2,
                    STATUS_SUPPLEMENT_DETAIL: 0.4,
                    STATUS_SILENT: 0.4
                }
            },
            STATUS_SILENT: {
                "todo_probs": {STATUS_SILENT: 0.9, STATUS_CANCEL: 0.05, STATUS_SUPPLEMENT_DETAIL: 0.05},
                "task_probs": {STATUS_SUCCESS: 0.7, STATUS_FAILED: 0.05, STATUS_ASK_DETAIL: 0.05, STATUS_SELECT: 0.1,
                               STATUS_SILENT: 0.1}
            },
            STATUS_ASK_DETAIL: {"todo_probs": {STATUS_SUPPLEMENT_DETAIL: 1}},
            STATUS_SELECT: {"todo_probs": {STATUS_SELECT: 1}, "task_probs": {STATUS_SUCCESS: 0.95, STATUS_FAILED: 0.05}},
            STATUS_RETRY: {"task_probs": {STATUS_SUCCESS: 0.95, STATUS_FAILED: 0.05}},
            STATUS_SUPPLEMENT_DETAIL: {"task_probs": {STATUS_SUCCESS: 0.9, STATUS_FAILED: 0.05, STATUS_ASK_DETAIL: 0.05}},
            STATUS_REVOKE: {"task_probs": {STATUS_SUCCESS: 0.95, STATUS_FAILED: 0.05}},
        }

        # 上下文管理配置
        self.context_config = {
            "switch_domain_prob": 0.1,  # 初始切域概率
            "switch_domain_decay": 0.85,  # 切域概率衰减系数（每轮乘以此值）
            "switch_domain_min": 0.01,  # 切域概率最小值
            "supplement_threshold": 1,  # 补充阈值
            "supplement_num_weights": {  # 补充数量比例（4:3:2:1）
                0: 4,
                1: 3,
                2: 2,
                3: 1
            }
        }

    def _choose(self, prob_dict):
        """根据概率字典随机选择一个状态"""
        choices = list(prob_dict.keys())
        weights = list(prob_dict.values())
        return random.choices(choices, weights=weights, k=1)[0]

    def _choose_supplement_num(self, must_add_at_least_one=False):
        """
        根据权重选择补充任务数量
        
        Args:
            must_add_at_least_one: 是否必须至少补充1个任务
            
        Returns:
            补充数量（0-3）
        """
        weights = self.context_config["supplement_num_weights"]
        
        if must_add_at_least_one:
            # 必须至少补充1个，从1,2,3中选择（权重比例保持3:2:1）
            choices = [1, 2, 3]
            adjusted_weights = [weights[1], weights[2], weights[3]]
            return random.choices(choices, weights=adjusted_weights, k=1)[0]
        else:
            # 正常按权重选择
            choices = list(weights.keys())
            w = list(weights.values())
            return random.choices(choices, weights=w, k=1)[0]

    def generate_initial_results(self, tools, custom_probs_list=None):
        """
        生成工具的初始执行状态，确保状态在工具的 possible_statuses 中

        Args:
            tools: 工具列表
            custom_probs_list: 自定义概率分布列表（可选）

        Returns:
            task_result: 各工具的执行状态列表
        """
        task_result = []
        is_single_tool = len(tools) == 1

        for i, tool in enumerate(tools):
            # 获取工具名
            tool_name = tool if isinstance(tool, str) else tool.get("tool_name", "")
            tool_name = str(tool_name).strip()

            # 获取该工具允许的状态列表
            allowed_statuses = self.tool_possible_statuses.get(tool_name, [])

            probs = self.default_initial_probs.copy()
            if custom_probs_list and i < len(custom_probs_list) and custom_probs_list[i]:
                probs = custom_probs_list[i].copy()

            # 单工具场景不生成静默状态
            if is_single_tool:
                probs[STATUS_SILENT] = 0.0

            # 如果前面全是静默，最后一个工具不能静默
            if i == len(tools) - 1 and all(status == STATUS_SILENT for status in task_result):
                probs[STATUS_SILENT] = 0.0

            # 防止概率全为0的情况
            if sum(probs.values()) == 0:
                probs[STATUS_SUCCESS] = 1.0

            chosen_status = self._choose(probs)

            # 验证状态是否在工具的 possible_statuses 中
            if allowed_statuses and chosen_status not in allowed_statuses:
                # 状态不在允许列表中，从允许状态中按概率重新选择
                valid_probs = {s: probs.get(s, 0.1) for s in allowed_statuses if s in probs}
                if valid_probs and sum(valid_probs.values()) > 0:
                    # 归一化概率
                    total = sum(valid_probs.values())
                    valid_probs = {k: v / total for k, v in valid_probs.items()}
                    chosen_status = self._choose(valid_probs)
                else:
                    # 没有交集，从允许状态中随机选一个
                    chosen_status = random.choice(allowed_statuses)

            task_result.append(chosen_status)

        return task_result

    def map_history_states(self, old_tools, old_available_tools, old_task_result):
        """
        将上一轮的状态映射为当前轮的待办状态
        
        Args:
            old_tools: 上一轮工具列表
            old_available_tools: 上一轮可用工具列表
            old_task_result: 上一轮任务执行结果
            
        Returns:
            current_tools: 当前工具列表（用于实际逻辑，过滤掉 STATUS_NONE）
            current_available_tools: 当前可用工具列表
            todo_list: 待办状态列表
            task_result: 任务执行结果列表
            preserved_tools_info: 保留的工具信息列表（用于 Excel 输出，包含 STATUS_NONE）
        """
        current_tools = []
        current_available_tools = []
        todo_list = []
        task_result = []
        preserved_tools_info = []  # 用于 Excel 保存，保留所有工具

        for i, (tool, avail_tool, old_status) in enumerate(zip(old_tools, old_available_tools, old_task_result)):
            cfg = self.transition_probs.get(old_status, {})

            # 静默状态（非最后一个）按成功处理
            if old_status == STATUS_SILENT and i < len(old_tools) - 1:
                cfg = self.transition_probs.get(STATUS_SUCCESS, {})

            # 生成待办状态
            if "todo_probs" in cfg:
                todo = self._choose(cfg["todo_probs"])
            else:
                todo = old_status

            # 生成任务执行状态
            todo_cfg = self.transition_probs.get(todo, {})
            if "task_probs" in todo_cfg:
                task = self._choose(todo_cfg["task_probs"])
            else:
                task = todo

            # 保存到 preserved_tools_info（包含 STATUS_NONE）
            preserved_tools_info.append({
                "tool": tool,
                "available_tool": avail_tool,
                "todo": todo,
                "task": task
            })

            # 过滤掉完全为空的状态（用于实际逻辑）
            if todo == STATUS_NONE and task == STATUS_NONE:
                continue

            current_tools.append(tool)
            current_available_tools.append(avail_tool)
            todo_list.append(todo)
            task_result.append(task)

        return current_tools, current_available_tools, todo_list, task_result, preserved_tools_info

    def handle_context_and_supplement(self, current_tools, current_available_tools, todo_list, task_result, excel_path, round_id=1):
        """
        处理上下文继承/切域决策，以及任务补充

        Args:
            current_tools: 当前工具列表
            current_available_tools: 当前可用工具列表
            todo_list: 待办状态列表
            task_result: 任务执行结果列表
            excel_path: 工具数据 Excel 路径
            round_id: 当前轮次（从1开始）

        Returns:
            context: 上下文类型（继承/切域）
            current_tools: 更新后的工具列表
            current_available_tools: 更新后的可用工具列表
            todo_list: 更新后的待办状态列表
            task_result: 更新后的任务执行结果列表
            supplemented: 是否发生了补充任务
        """
        # 延迟导入避免循环依赖
        from data_loader import generate_tools_data

        valid_todos = [t for t in todo_list if t not in (STATUS_SILENT, STATUS_NONE)]
        context = "继承"
        supplemented = False

        # 计算动态切域概率（随轮数指数衰减）
        base_prob = self.context_config["switch_domain_prob"]
        decay = self.context_config["switch_domain_decay"]
        min_prob = self.context_config["switch_domain_min"]
        dynamic_switch_prob = max(min_prob, base_prob * (decay ** (round_id - 1)))

        # 判断是否为空状态（todo_list为空或全部为null/none/silent）
        is_empty_state = len(todo_list) == 0 or all(
            t in (STATUS_SILENT, STATUS_NONE, None) for t in todo_list
        )

        # 决策是否切域
        if len(valid_todos) > 0:
            if random.random() < dynamic_switch_prob:
                context = "切域"
                current_tools.clear()
                current_available_tools.clear()
                todo_list.clear()
                task_result.clear()

                # 切域时必须补充至少1个任务
                num_to_add = self._choose_supplement_num(must_add_at_least_one=True)
                new_avail, new_tools = generate_tools_data(excel_path, num_to_add)
                current_tools.extend(new_tools)
                current_available_tools.extend(new_avail)
                task_result.extend(self.generate_initial_results(new_tools))
                todo_list.extend([STATUS_NONE] * len(new_tools))

                supplemented = True
                return context, current_tools, current_available_tools, todo_list, task_result, supplemented

        # 补充新任务
        if len(valid_todos) <= self.context_config["supplement_threshold"]:
            # 空状态时必须补充至少1个任务
            num_to_add = self._choose_supplement_num(must_add_at_least_one=is_empty_state)

            if num_to_add > 0:
                supplemented = True
                new_avail, new_tools = generate_tools_data(excel_path, num_to_add)

                current_tools.extend(new_tools)
                current_available_tools.extend(new_avail)

                supplement_tasks = self.generate_initial_results(new_tools)
                todo_list.extend([STATUS_NONE] * num_to_add)
                task_result.extend(supplement_tasks)

        return context, current_tools, current_available_tools, todo_list, task_result, supplemented
