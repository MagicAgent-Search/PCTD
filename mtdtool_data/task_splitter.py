"""
任务分解模块
参考 split_builder.py 的 call_model 实现，将用户指令拆解为单轮单任务
"""
import os
import time
import json
import requests
import hmac
import hashlib
import base64
import re
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


# ================= API 认证配置（请替换为实际值）=================
AK = "YOUR_AK"
SK = "YOUR_SK"

# 任务分解系统提示词
TASK_SPLIT_SYSTEM_PROMPT = """你是一个多轮改写与任务拆解专家，根据用户指令对单轮、多轮、多任务进行改写和拆解，目标是分解成单轮单任务。

【任务定义】
- 你需要结合用户的上下文对话历史来改写成单轮对话
- 你需要把多任务拆解为单任务

【改写任务定义】
- 无需改写场景： 单轮或者上下文无关任务， 示例: (Q1: 打开蓝牙) (A1: 好的已打开) (Q2: 打开微信) -> 输出: 打开微信
- 需要改写场景： 支持单轮和多轮对话，包含指代消解，关键信息补充等场景。
 -- 指代消解：解析代词（如"它"、"这个"）或省略信息，结合历史对话补全当前任务的完整信息；示例: (Q1: 打开蓝牙)(A1: 好的已打开) (Q2: 关闭它) -> 输出: 关闭蓝牙
 -- 关键信息补充：根据对话上下文补充缺失的必要信息; 示例:(Q1: 你能帮我查一下明天的天气吗？) (A1: 请问你想查询哪个城市的天气？) (Q2: 北京) ->输出: 查询北京明天的天气

【多任务拆解定义】
- 一句话多任务： 一句话中包含多个任务指令； 示例1: (Q: 对比杭州、上海、南京三个城市的天气) -> 输出：查询杭州的天气<br>查询上海的天气<br>查询南京的天气<br>对比三个城市的天气; 示例2: (Q: 打开wifi、蓝牙和深色模式) -> 输出：打开wifi<br>打开蓝牙<br>打开深色模式
- 多句话多任务： 多句话中包含多个任务指令； 示例1: (Q:打开蓝牙，关闭微信) -> 输出：打开蓝牙<br>关闭微信; 示例2: (Q:查一下我爸爸的生日，再查一下我妈妈的) -> 输出：查一下我爸爸的生日<br>再查一下我妈妈的生日

【输出范式】
任务1<br>任务2<br>任务3<br>任务4；任务之间用`<br>`分隔。"""


def _generate_sign() -> tuple:
    """生成 API 签名"""
    ts = str(int(time.time() * 1000))
    message = (ts + AK).encode('utf-8')
    secret = SK.encode('utf-8')
    hmac_hex_upper = hmac.new(secret, message, hashlib.sha256).hexdigest().upper()
    sign = base64.b64encode(hmac_hex_upper.encode('utf-8')).decode('utf-8')
    return ts, sign


def call_task_split_model(messages: List[Dict[str, str]], model_name: str = "your-model") -> Optional[str]:
    """
    调用任务分解模型

    Args:
        messages: 消息列表，格式 [{"role": "user/assistant/system", "content": "..."}]
        model_name: 模型名称

    Returns:
        模型返回的任务分解结果
    """
    url = "https://your-internal-api.example.com/v1/chat/completions"
    ts, sign = _generate_sign()

    headers = {
        'accessKey': AK,
        'ts': ts,
        'sign': sign,
        'Content-Type': 'application/json'
    }

    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1,
        "top_k": 1,
        "max_tokens": 1000
    }

    try:
        response = requests.post(
            url,
            headers=headers,
            data=json.dumps(payload, ensure_ascii=False),
            timeout=60
        )
        response.raise_for_status()

        result = response.json()
        return result["choices"][0]["message"]["content"]

    except requests.exceptions.RequestException as e:
        logger.error(f"任务分解 API 调用失败: {e}")
        return None
    except (KeyError, IndexError) as e:
        logger.error(f"任务分解结果解析失败: {e}")
        return None


def split_tasks(result_text: str) -> List[str]:
    """
    解析任务分解结果

    Args:
        result_text: 模型返回的文本，任务之间用 <br> 分隔

    Returns:
        任务列表
    """
    if not result_text:
        return []

    # 按 <br> 分割
    tasks = re.split(r'<br\s*/?>', result_text)

    # 清理空白和无效任务
    tasks = [t.strip() for t in tasks if t.strip()]

    return tasks


def build_decomposition_messages(
    current_query: str,
    history: List[Dict[str, str]] = None,
    available_tools: List[Dict] = None
) -> List[Dict[str, str]]:
    """
    构建任务分解的 messages

    Args:
        current_query: 当前用户指令
        history: 历史对话列表 [{"role": "user/assistant", "content": "..."}]
        available_tools: 可用工具列表（可选，用于增强分解准确性）

    Returns:
        messages 列表
    """
    messages = [{"role": "system", "content": TASK_SPLIT_SYSTEM_PROMPT}]

    # 添加历史对话
    if history:
        messages.extend(history)

    # 添加当前查询
    messages.append({"role": "user", "content": current_query})

    return messages


def decompose_query(
    query: str,
    history_query: str = None,
    history_answer: str = None,
    tools: List[str] = None
) -> Dict:
    """
    分解用户指令为多个子任务

    Args:
        query: 用户指令
        history_query: 历史用户指令（可选）
        history_answer: 历史 AI 回复（可选）
        tools: 工具名称列表（可选）

    Returns:
        {
            "raw_result": "原始分解结果",
            "tasks": ["任务1", "任务2", ...],
            "tool_mapping": {"任务1": "tool_name", ...}  # 可选
        }
    """
    # 构建历史对话
    history = []
    if history_query and history_answer:
        history.append({"role": "user", "content": history_query})
        history.append({"role": "assistant", "content": history_answer})

    # 构建 messages
    messages = build_decomposition_messages(query, history)

    # 调用模型
    raw_result = call_task_split_model(messages)

    if not raw_result:
        return {
            "raw_result": "",
            "tasks": [query],  # 降级为原查询
        }

    # 解析任务列表
    tasks = split_tasks(raw_result)

    return {
        "raw_result": raw_result,
        "tasks": tasks if tasks else [query],
    }


def generate_tool_task_mapping(
    tasks: List[str],
    tools: List[str],
    tool_descriptions: List[Dict] = None
) -> Dict[str, str]:
    """
    将分解的任务映射到对应工具

    Args:
        tasks: 任务列表
        tools: 工具名称列表
        tool_descriptions: 工具描述列表（可选）

    Returns:
        {任务: 工具名} 映射
    """
    if not tasks or not tools:
        return {}

    mapping = {}

    # 简单映射：按顺序或关键词匹配
    # 实际应用中可以使用更复杂的语义匹配
    tool_desc_map = {}
    if tool_descriptions:
        for t in tool_descriptions:
            tool_desc_map[t.get("tool_name", "")] = {
                "description": t.get("description", ""),
                "actions": t.get("actions", []),
                "objects": t.get("objects", [])
            }

    for i, task in enumerate(tasks):
        if i < len(tools):
            mapping[task] = tools[i]
        else:
            # 尝试关键词匹配
            for tool_name, desc in tool_desc_map.items():
                actions = desc.get("actions", [])
                objects = desc.get("objects", [])

                # 检查任务是否包含动作或对象关键词
                task_lower = task.lower()
                for action in (actions if isinstance(actions, list) else [actions]):
                    if action and action in task:
                        mapping[task] = tool_name
                        break

                if task in mapping:
                    break

                for obj in (objects if isinstance(objects, list) else [objects]):
                    if obj and obj in task:
                        mapping[task] = tool_name
                        break

    return mapping


# ================= 集成到对话生成流程 =================

def process_decomposition_for_dialog(
    query: str,
    tools: List[str],
    available_tools: List[Dict],
    history_query: str = None,
    history_answer: str = None
) -> Dict:
    """
    为对话生成流程处理任务分解

    Args:
        query: 用户指令
        tools: 工具名称列表
        available_tools: 工具描述列表
        history_query: 历史用户指令
        history_answer: 历史 AI 回复

    Returns:
        分解结果字典，适合保存到 Excel
    """
    # 执行任务分解
    decomp_result = decompose_query(query, history_query, history_answer, tools)

    # 生成任务-工具映射
    tool_mapping = generate_tool_task_mapping(
        decomp_result["tasks"],
        tools,
        available_tools
    )

    # 构建输出格式
    decomposed_query = {}
    candidate_set = {}

    for i, task in enumerate(decomp_result["tasks"]):
        if i < len(tools):
            tool_name = tools[i]
            decomposed_query[tool_name] = task

            # 生成候选表达（基于任务生成变体）
            candidates = _generate_candidates(task, available_tools[i] if i < len(available_tools) else None)
            candidate_set[tool_name] = candidates

    return {
        "raw_result": decomp_result["raw_result"],
        "tasks": decomp_result["tasks"],
        "decomposed_query": decomposed_query,
        "candidate_set": candidate_set,
        "tool_mapping": tool_mapping
    }


def _generate_candidates(task: str, tool_desc: Dict = None, num_candidates: int = 3) -> List[str]:
    """
    为任务生成候选表达

    Args:
        task: 任务描述
        tool_desc: 工具描述
        num_candidates: 候选数量

    Returns:
        候选表达列表
    """
    candidates = [task]  # 原任务作为第一个候选

    # 基于工具描述生成变体
    if tool_desc:
        actions = tool_desc.get("actions", [])
        objects = tool_desc.get("objects", [])

        if isinstance(actions, str):
            actions = [a.strip() for a in actions.replace("，", ",").split(",") if a.strip()]
        if isinstance(objects, str):
            objects = [o.strip() for o in objects.replace("，", ",").split(",") if o.strip()]

        # 简单变体：添加口语化前缀
        prefixes = ["帮我", "请", "我想", "能不能"]
        for prefix in prefixes[:num_candidates - 1]:
            candidate = f"{prefix}{task}"
            if candidate not in candidates:
                candidates.append(candidate)
                if len(candidates) >= num_candidates:
                    break

    # 如果候选不足，添加原任务变体
    while len(candidates) < num_candidates:
        candidates.append(task)

    return candidates[:num_candidates]


# ================= 测试 =================
if __name__ == "__main__":
    # 测试任务分解
    test_query = "test_query"

    result = decompose_query(test_query)
    print("测试任务分解:")
    print(f"  原始查询: {test_query}")
    print(f"  原始结果: {result['raw_result']}")
    print(f"  分解任务: {result['tasks']}")
