import random
import pandas as pd
import json
import os
import logging
from typing import List, Dict, Tuple, Optional
from config import SamplingConfig, SamplingStrategy, ScenarioDimension, TaskType
from constants import STATUS_SUCCESS, STATUS_SILENT, STATUS_CANCEL

logger = logging.getLogger(__name__)


def generate_scenario_label(
    task_result_list: List,
    context: str = "首轮",
    dimensions: List[ScenarioDimension] = None,
    supplemented: bool = False
) -> str:
    """
    根据 task_result 生成场景标签

    Args:
        task_result_list: 工具执行状态列表
        context: 对话阶段（首轮/继承/切域）
        dimensions: 分类维度列表
        supplemented: 是否在当轮有补充任务工具

    Returns:
        场景标签字符串，格式: {场景类型}_{对话阶段}[_补充任务]
        - 场景类型: 无特点场景 / 单一特殊场景 / 组合场景 / 复杂场景
        - 当轮有补充任务工具时，附加"_补充任务"标签
    """
    if dimensions is None:
        dimensions = [ScenarioDimension.DIALOGUE_STAGE]

    if not task_result_list:
        return ""

    # 过滤掉 None 并去重
    unique_tasks = list(set([t for t in task_result_list if t is not None]))

    # 生成场景类型标签
    scenario_label = _generate_scenario_type_label(unique_tasks)

    # 生成对话阶段标签
    stage_label = _generate_stage_label(context)

    # 拼接标签
    parts = [scenario_label, stage_label]
    if supplemented:
        parts.append("补充任务")

    return "_".join(parts) if parts else ""


# 特殊状态集合（非执行成功）
SPECIAL_STATUSES = [
    "正在执行", "执行失败", "追问细节", "选择",
    "静默", "取消执行", "重新执行", "补充细节", "撤销执行"
]

# 状态名称简化映射
STATUS_NAME_MAP = {
    "正在执行": "正在执行",
    "执行失败": "执行失败",
    "追问细节": "追问细节",
    "选择": "选择",
    "静默": "静默",
    "取消执行": "取消执行",
    "重新执行": "重新执行",
    "补充细节": "补充细节",
    "撤销执行": "撤销执行"
}


def _generate_scenario_type_label(unique_tasks: List[str]) -> str:
    """
    根据状态组合生成场景类型标签

    规则:
    - 只有执行成功 → 无特点场景
    - 1个特殊状态（可能有执行成功）→ 单一特殊场景，如"正在执行"
    - 2个特殊状态（可能有执行成功）→ 组合场景，如"选择与正在执行"
    - 3个及以上特殊状态 → 复杂场景
    """
    # 过滤出特殊状态
    special_tasks = [t for t in unique_tasks if t in SPECIAL_STATUSES]

    if not special_tasks:
        return "无特点场景"

    # 简化状态名称
    simplified = [STATUS_NAME_MAP.get(t, t) for t in special_tasks]
    simplified = list(set(simplified))  # 去重

    special_count = len(simplified)

    if special_count == 1:
        return simplified[0]
    elif special_count == 2:
        return f"{simplified[0]}与{simplified[1]}"
    else:
        return "复杂场景"


def _generate_stage_label(context: str) -> str:
    """生成对话阶段标签"""
    if context == "首轮":
        return "首轮场景"
    elif context == "继承":
        return "次轮继承"
    elif context == "切域":
        return "次轮切域"
    return "未知阶段"


def determine_task_type(num_tools: int, num_intents: int = None) -> TaskType:
    """
    根据工具数量和意图数量判断任务类型
    
    Args:
        num_tools: 工具数量
        num_intents: 意图数量（默认等于工具数）
        
    Returns:
        TaskType 枚举
    """
    if num_intents is None:
        num_intents = num_tools
    
    if num_tools == 1:
        return TaskType.SINGLE_TASK_SINGLE_TOOL
    elif num_intents == 1:
        return TaskType.SINGLE_TASK_MULTI_TOOL
    else:
        return TaskType.MULTI_TASK_MULTI_TOOL


def sample_tools_by_strategy(
    excel_path: str,
    config: SamplingConfig,
    is_first_round: bool = False,
    tool_usage: dict = None
) -> Tuple[List[Dict], List[str]]:
    """
    根据采样策略从工具库中采样工具
    
    Args:
        excel_path: Excel 文件路径
        config: 采样配置
        is_first_round: 是否为首轮采样
        tool_usage: {tool_name: count} 工具使用次数统计
        
    Returns:
        (available_tools, tools): 可用工具列表和工具名称列表
    """
    if config.strategy == SamplingStrategy.RANDOM:
        return _sample_random(excel_path, config, is_first_round, tool_usage)
    elif config.strategy == SamplingStrategy.SCENE:
        return _sample_by_scene(excel_path, config, is_first_round)
    elif config.strategy == SamplingStrategy.GRAPH:
        return _sample_by_graph(excel_path, config, is_first_round)
    else:
        raise ValueError(f"不支持的采样策略: {config.strategy}")


def _sample_random(
    excel_path: str,
    config: SamplingConfig,
    is_first_round: bool,
    tool_usage: dict = None
) -> Tuple[List[Dict], List[str]]:
    """
    随机采样策略（不重复），支持覆盖度感知

    Args:
        excel_path: Excel文件路径
        config: 采样配置
        is_first_round: 是否首轮
        tool_usage: {tool_name: count} 工具使用次数统计

    Returns:
        (available_tools, tools): 工具列表和工具名称列表
    """
    num_samples = config.num_tools if config.num_tools > 0 else random.randint(config.min_tools, config.max_tools)
    return generate_tools_data(excel_path, num_samples, is_first_round, tool_usage=tool_usage)


def _sample_by_scene(
    excel_path: str,
    config: SamplingConfig,
    is_first_round: bool
) -> Tuple[List[Dict], List[str]]:
    """
    场景限定采样策略：从场景工具池中随机抽取 N 个工具（不重复）

    Args:
        excel_path: Excel文件路径
        config: 采样配置
        is_first_round: 是否首轮

    Returns:
        (available_tools, tools): 工具列表和工具名称列表
        - 工具个数 = 任务个数
        - 工具顺序 = 任务顺序
        - 不重复抽取
    """
    from scene_generator import get_or_create_scene

    # 如果没有提供 scene_tools，尝试从 scene.json 获取或自动生成
    if not config.scene_tools and config.scene_id:
        logger.info(f"场景「{config.scene_id}」未配置 scene_tools，尝试从 scene.json 获取或自动生成...")
        scene = get_or_create_scene(
            scene_name=config.scene_id,
            excel_path=excel_path,
            auto_generate=True
        )
        if scene:
            config.scene_tools = scene.get("涉及工具", [])
            logger.info(f"场景「{config.scene_id}」加载成功，工具池大小: {len(config.scene_tools)}")
        else:
            raise ValueError(f"场景「{config.scene_id}」获取/生成失败")

    if not config.scene_tools:
        raise ValueError("场景采样需要提供 scene_tools 配置或有效的 scene_id")

    # 从 Excel 中加载全量工具
    all_tools, _ = generate_tools_data(excel_path, num_samples=9999, is_first_round=is_first_round, use_weights=False)

    # 过滤出场景对应的工具池
    scene_tool_pool = [t for t in all_tools if t["tool_name"] in config.scene_tools]

    if not scene_tool_pool:
        logger.warning(f"未找到场景 {config.scene_id} 对应的工具")
        return [], []

    # 确定采样数量（不能超过工具池大小）
    num_samples = config.num_tools if config.num_tools > 0 else random.randint(config.min_tools, config.max_tools)
    num_samples = min(num_samples, len(scene_tool_pool))

    # 从场景工具池中按 sampling_probability 权重抽取（不重复）
    weights = []
    for t in scene_tool_pool:
        prob = t.get("sampling_probability", 0.5)
        try:
            prob = float(prob)
            prob = max(0.0, min(1.0, prob))
        except (ValueError, TypeError):
            prob = 0.5
        weights.append(prob if prob > 0 else 0.01)

    # 使用加权无重复采样：逐次按权重选择，选中的从池中移除
    sampled_tools = []
    remaining_pool = list(scene_tool_pool)
    remaining_weights = list(weights)

    for _ in range(num_samples):
        if not remaining_pool:
            break
        total_weight = sum(remaining_weights)
        if total_weight <= 0:
            break
        probs = [w / total_weight for w in remaining_weights]
        chosen_idx = random.choices(range(len(remaining_pool)), weights=probs, k=1)[0]
        sampled_tools.append(remaining_pool.pop(chosen_idx))
        remaining_weights.pop(chosen_idx)

    tools = [t["tool_name"] for t in sampled_tools]

    logger.info(f"从场景「{config.scene_id}」的工具池（{len(scene_tool_pool)}个）中按 sampling_probability 抽取了 {len(sampled_tools)} 个工具")

    return sampled_tools, tools


def _sample_by_graph(
    excel_path: str,
    config: SamplingConfig,
    is_first_round: bool
) -> Tuple[List[Dict], List[str]]:
    """有向图采样策略（预留实现）"""
    # TODO: 实现基于有向图的子图采样
    # 1. 构建工具依赖图（节点=工具，边=依赖关系）
    # 2. 从图中随机选择起始节点
    # 3. BFS/DFS 采样子图
    # 4. 返回子图中的工具
    logger.warning("有向图采样策略尚未实现，降级为随机采样")
    return _sample_random(excel_path, config, is_first_round)


def load_tool_config() -> dict:
    """加载工具配置（权重和追问规则）"""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "tool_config.json")
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"加载工具配置失败: {e}")
        return {"tool_sampling_weights": {}, "tool_ask_detail_config": {"can_ask_detail": {}, "cannot_ask_detail": []}}


def generate_tools_data(excel_path, num_samples, is_first_round=False, use_weights=True, tool_usage=None):
    """
    从Excel表格中随机抽取指定数量的不重复行，并生成available_tools和tools列表。
    如果 is_first_round 为 True，则只从首轮数据中抽样。
    
    覆盖度保证：当 tool_usage 不为 None 时，使用次数少的工具获得更高权重，
    确保整个语料集中所有工具都有机会被采样到。

    Args:
        excel_path: Excel 文件路径
        num_samples: 采样数量
        is_first_round: 是否为首轮采样
        use_weights: 是否使用权重采样（高频工具概率更高）
        tool_usage: {tool_name: count} 工具使用次数统计，用于覆盖度感知采样

    Returns:
        (available_tools, tools): 可用工具列表和工具名称列表
    """
    try:
        df = pd.read_excel(excel_path)
        if is_first_round:
            if 'context' in df.columns:
                df = df[df['context'] == '首轮']
            elif 'round_id' in df.columns:
                df = df[df['round_id'] == 0]
    except Exception as e:
        # Excel 加载失败时使用 mock 数据
        mock_db = [
            {
                "tool_name": "browser_service",
                "description": "支持用户在荣耀浏览器中搜索内容的功能。",
                "domain": "浏览器/搜索",
                "actions": ["查找", "搜索", "查询", "搜一下", "找一下", "查一下"],
                "objects": ["内容", "信息", "网页", "图片", "新闻", "视频", "商品"],
                "premises": ["荣耀浏览器"],
                "interference_statements": ["请帮我", "我想", "能不能", "给我", "一下", "麻烦", "可以", "想知道",
                                            "有没有", "的"]
            },
            {
                "tool_name": "calendar_service",
                "description": "支持用户创建、查询或修改日程事件。",
                "domain": "日程管理",
                "actions": ["创建", "添加", "安排", "提醒", "查看", "修改"],
                "objects": ["日程", "会议", "事件", "提醒", "备忘录"],
                "premises": ["[具体时间]", "[具体地点]"],
                "interference_statements": ["请帮我", "我想", "能不能", "给我", "一下", "麻烦", "可以", "想知道",
                                            "有没有", "的"]
            },
            {
                "tool_name": "search_app",
                "description": "该工具用于帮用户在官方应用商城搜索或者推荐APP应用，不涉及下载、安装、打开、升级或任何 App 内部操作。",
                "domain": "应用控制",
                "actions": ["搜索", "推荐", "找", "搜一下", "找一下", "推荐一下"],
                "task_objects_scenarios": ["APP", "应用", "软件", "游戏", "商城"],
                "interference_statements": ["请帮我", "我想", "能不能", "给我", "一下", "麻烦", "可以", "想知道",
                                            "有没有", "的"]
            },
            {
                "tool_name": "call",
                "description": "该API是一个打电话的接口，支持打电话、重拨、回拨已接听来电、回拨未接听来电、回拨电话。",
                "domain": "通信",
                "actions": ["打", "拨打", "重拨", "回拨", "打电话", "拨号"],
                "task_objects_scenarios": ["电话", "来电", "未接听来电", "已接听来电", "联系人", "号码"],
                "interference_statements": ["请帮我", "我想", "能不能", "给我", "一下", "麻烦", "可以", "想知道",
                                            "有没有", "的"]
            }
        ]
        sampled_mock = random.sample(mock_db, min(num_samples, len(mock_db)))
        return sampled_mock, [t["tool_name"] for t in sampled_mock]

    total_rows = len(df)
    if total_rows == 0:
        logger.warning("未找到符合条件的抽样数据！")
        return [], []
    if num_samples > total_rows:
        num_samples = total_rows

    # 权重采样：根据 sampling_probability 列进行加权采样
    if use_weights:
        weights = []
        # 计算覆盖度因子：使用次数少的工具获得更高权重
        max_usage = 0
        if tool_usage:
            usage_values = [v for v in tool_usage.values() if isinstance(v, (int, float))]
            max_usage = max(usage_values) if usage_values else 0
        
        for _, row in df.iterrows():
            prob = row.get("sampling_probability", 0.5)
            try:
                prob = float(prob)
                prob = max(0.0, min(1.0, prob))
            except (ValueError, TypeError):
                prob = 0.5
            prob = prob if prob > 0 else 0.01
            
            # 覆盖度感知：使用次数少的工具权重更高
            if tool_usage and max_usage > 0:
                tool_name = str(row.get("tool_name", ""))
                usage = tool_usage.get(tool_name, 0)
                coverage_boost = 1.0 + (max_usage - usage)  # 未用过的工具 boost 最大
                prob *= coverage_boost
            
            weights.append(prob)

        # 使用权重进行采样
        sampled_df = df.sample(n=num_samples, replace=False, weights=weights)
    else:
        sampled_df = df.sample(n=num_samples, replace=False)

    available_tools = []
    tools = []

    for index, row in sampled_df.iterrows():
        tool_type = str(row.get("type", ""))
        tool_data = {
            "tool_name": str(row.get("tool_name", "")),
            "description": str(row.get("description", "")),
            "domain": str(row.get("domain", tool_type)),  # 新表无 domain，用 type 替代
            "type": tool_type,                             # tool 或 skill
            "actions": str(row.get("actions", "")),
            "objects": str(row.get("objects", "")),
            "premises": str(row.get("premises", "")),
            "parameters": str(row.get("parameters", "")),
            "interference_statements": str(row.get("interference_statements", "")),
            "sampling_probability": row.get("sampling_probability", 0.5),
            "possible_statuses": str(row.get("possible_statuses", "")),
            "status_count": row.get("status_count", 0),
            "reasons": str(row.get("reasons", "")),
            "commonness_reason": str(row.get("commonness_reason", "")),
            "action_status_mapping": str(row.get("action_status_mapping", ""))
        }
        available_tools.append(tool_data)
        tools.append(tool_data["tool_name"])

    return available_tools, tools


def load_json_file(file_path: str) -> list:
    """
    加载 JSON 文件
    
    Args:
        file_path: JSON 文件路径
        
    Returns:
        解析后的数据列表，失败返回空列表
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.warning(f"加载文件 {file_path} 失败: {e}")
        return []


def get_sampled_structure_features(count: int = 2) -> str:
    """
    随机采样句式特征
    
    Args:
        count: 采样数量
        
    Returns:
        格式化后的句式特征字符串
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    structure_features = load_json_file(os.path.join(base_dir, "data", "structure_features.json"))
    if not structure_features:
        return ""
    sampled = random.sample(structure_features, min(count, len(structure_features)))
    result = []
    for item in sampled:
        examples_str = "\n\t".join([f'"{ex}"' for ex in item.get("examples", [])])
        result.append(
            f"\t{item.get('name', '')}（{item.get('structure_type', '')}）\n"
            f"\t{item.get('description', '')}\n"
            f"\t句式特征：{item.get('pattern_features', '')}\n"
            f"\t示例：\n\t{examples_str}"
        )
    return "\n".join(result)


def get_sampled_linguistic_features(count: int = 3) -> str:
    """
    随机采样语言特征
    
    Args:
        count: 采样数量
        
    Returns:
        格式化后的语言特征字符串
    """
    base_dir = os.path.dirname(os.path.abspath(__file__))
    linguistic_features = load_json_file(os.path.join(base_dir, "data", "linguistic_features.json"))
    if not linguistic_features:
        return ""
    sampled = random.sample(linguistic_features, min(count, len(linguistic_features)))
    result = []
    for item in sampled:
        result.append(
            f"- **【{item.get('name', '')}】**：{item.get('feature', '')}\n"
            f"  *示例*：\"{item.get('example', '')}\""
        )
    return "\n\n".join(result)
