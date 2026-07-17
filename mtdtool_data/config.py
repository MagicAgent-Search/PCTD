"""
生成配置管理模块
集中管理采样策略、生成参数、场景配置
"""
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import Enum


class SamplingStrategy(Enum):
    """工具采样策略"""
    RANDOM = "random"          # 从全量工具随机采样N个
    SCENE = "scene"            # 限定场景和场景对应的工具
    GRAPH = "graph"            # 全量工具，构建有向图采样子图


class TaskType(Enum):
    """任务类型"""
    SINGLE_TASK_SINGLE_TOOL = "单任务单工具"
    SINGLE_TASK_MULTI_TOOL = "单任务多工具"
    MULTI_TASK_MULTI_TOOL = "多任务多工具"


class ScenarioDimension(Enum):
    """场景标签分类维度"""
    COMPLETION = "任务完成度"    # 全部成功 / 部分成功 / 未执行
    DIALOGUE_STAGE = "对话阶段"  # 首轮 / 次轮继承 / 次轮切域
    STATE_COMBINATION = "状态组合"  # 纯成功 / 追问+成功 / 失败+追问+选择 等


@dataclass
class SamplingConfig:
    """采样配置"""
    strategy: SamplingStrategy = SamplingStrategy.RANDOM
    num_tools: int = 3                    # 随机采样时的工具数量
    scene_id: Optional[str] = None        # 限定场景ID
    scene_tools: Optional[List[str]] = None  # 场景对应的工具列表
    graph_config: Optional[Dict] = None   # 有向图采样配置
    min_tools: int = 1                    # 最小工具数
    max_tools: int = 4                    # 最大工具数


@dataclass
class GenerationConfig:
    """生成配置"""
    num_groups: int = 20                  # 生成组数
    num_rounds: int = 5                   # 每组对话轮数
    reuse_first_round_prob: float = 0.4   # 复用首轮数据概率
    max_pool_size: int = 100              # 首轮数据池最大容量
    
    # 任务类型分布概率
    task_type_probs: Dict[TaskType, float] = field(default_factory=lambda: {
        TaskType.SINGLE_TASK_SINGLE_TOOL: 0.2,
        TaskType.SINGLE_TASK_MULTI_TOOL: 0.3,
        TaskType.MULTI_TASK_MULTI_TOOL: 0.5
    })
    
    # 多样性控制
    structure_feature_count: int = 2      # 句式特征采样数量
    linguistic_feature_count: int = 3     # 语言特征采样数量
    
    # 场景标签配置
    scenario_dimensions: List[ScenarioDimension] = field(default_factory=lambda: [
        ScenarioDimension.COMPLETION,
        ScenarioDimension.DIALOGUE_STAGE,
        ScenarioDimension.STATE_COMBINATION
    ])


@dataclass
class PromptConfig:
    """Prompt 配置"""
    enable_rule_injection: bool = True    # 是否启用规则注入
    enable_tool_generalization: bool = True  # 是否启用工具描述泛化
    decomposition_enabled: bool = True    # 是否生成任务分解 ground-truth
    candidate_set_size: int = 3           # 候选集大小


# 默认配置实例
DEFAULT_SAMPLING_CONFIG = SamplingConfig()
DEFAULT_GENERATION_CONFIG = GenerationConfig()
DEFAULT_PROMPT_CONFIG = PromptConfig()
