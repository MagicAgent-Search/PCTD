# 对话语料生成系统 — 代码框架说明

多轮多任务对话数据集自动生成工具，用于智能助手（如手机语音助手）的语料生产。
通过 **LLM 驱动 + 状态机编排** 的方式，批量生成高质量多轮对话训练数据。

---

## 目录结构

```
问题生成_整理版/
├── batch_run.py                  ← 批量运行入口（遍历多组配置）
├── dialog_generator.py           ← 主流程编排（核心入口）
├── config.py                     ← 配置管理（dataclass + Enum）
├── constants.py                  ← 11 种执行状态常量
├── data_loader.py                ← 工具采样 + 场景标签 + 特征采样
├── data_saver.py                 ← Excel 输出（追加模式）
├── llm_api_client.py             ← LLM API 客户端（同步 + 异步）
├── prompt_generator.py           ← Prompt 构建（首轮 / 次轮 / query / assistant）
├── state_machine.py              ← 状态机：状态转移 + 上下文管理
├── task_splitter.py              ← 任务分解（HMAC 鉴权 API 调用）
├── build_full_tool_reference.py  ← 工具参考文档生成流水线
├── dialog_generator.log          ← 运行日志
├── dialog_dataset.xlsx           ← 默认输出文件
├── data/
│   ├── generation_config.json           ← 生成参数配置
│   ├── linguistic_features.json         ← 12 种口语化语言特征
│   ├── tool_reference.xlsx              ← 工具主参考表（描述/动作/对象/前提）
│   ├── tool_reference_with_followup.xlsx← 含追问类型的工具参考表
│   └── tool_status_reference.xlsx       ← 工具允许的执行状态映射
```

---

## 核心概念

### 1. 执行状态（11 种）

| 状态 | 含义 | 说明 |
|------|------|------|
| `STATUS_SUCCESS` | 执行成功 | 任务正常完成 |
| `STATUS_EXECUTING` | 正在执行 | 任务处理中 |
| `STATUS_FAILED` | 执行失败 | 任务无法完成 |
| `STATUS_ASK_DETAIL` | 追问细节 | 助手向用户追问缺失参数 |
| `STATUS_SELECT` | 选择 | 助手提供选项供用户选择 |
| `STATUS_SILENT` | 静默 | 用户未提出此需求（完全无视） |
| `STATUS_CANCEL` | 取消执行 | 用户取消任务 |
| `STATUS_REVOKE` | 撤销执行 | 用户撤销已执行任务（反向操作） |
| `STATUS_RETRY` | 重新执行 | 重试失败的任务 |
| `STATUS_SUPPLEMENT_DETAIL` | 补充细节 | 用户补充追问所需的细节 |
| `STATUS_NONE` | 空值 | 无状态 |

### 2. 任务类型（3 种）

| 类型 | 工具数 | 意图数 | 占比 |
|------|--------|--------|------|
| `SINGLE_TASK_SINGLE_TOOL` | 1 | 1 | 20% |
| `SINGLE_TASK_MULTI_TOOL` | ≥2 | 1 | 30% |
| `MULTI_TASK_MULTI_TOOL` | ≥2 | ≥2 | 50% |

### 3. 工具采样策略（3 种）

| 策略 | 说明 |
|------|------|
| `RANDOM` | 从全量工具中按权重随机采样 |
| `SCENE` | 限定场景，从场景工具池中采样 |
| `GRAPH` | 基于有向图子图采样（预留） |

---

## 模块详解

### `config.py` — 配置管理

```python
# 枚举定义
SamplingStrategy  # RANDOM / SCENE / GRAPH
TaskType          # 单任务单工具 / 单任务多工具 / 多任务多工具
ScenarioDimension # 任务完成度 / 对话阶段 / 状态组合

# dataclass 定义
SamplingConfig     # 采样策略、工具数量范围、场景配置
GenerationConfig   # 组数、轮数、复用概率、任务类型分布概率
PromptConfig       # 规则注入开关、工具泛化开关、任务分解开关
```

### `constants.py` — 状态常量

定义 11 种执行状态的字符串常量 + `ALL_STATUSES` 列表，被所有模块引用。

### `data_loader.py` — 数据加载与工具采样

| 函数 | 功能 |
|------|------|
| `sample_tools_by_strategy()` | 根据策略采样工具（RANDOM / SCENE / GRAPH 分发） |
| `generate_tools_data()` | 从 Excel 加权随机采样工具，支持覆盖度感知 |
| `generate_scenario_label()` | 根据任务状态组合生成场景标签 |
| `determine_task_type()` | 根据工具数和意图数判断任务类型 |
| `get_sampled_linguistic_features()` | 从 `linguistic_features.json` 随机采样语言特征 |
| `get_sampled_structure_features()` | 从 `structure_features.json` 随机采样句式特征 |

**覆盖度感知采样**：`tool_usage` 字典记录每个工具被使用次数，采样时给未使用/少使用的工具更高权重，确保全工具覆盖。

### `prompt_generator.py` — Prompt 工程

| 函数 | 功能 |
|------|------|
| `first_query_prompt()` | 构建首轮用户 query 的 Prompt |
| `first_assistant_prompt()` | 构建首轮助手回复的 Prompt |
| `next_query_prompt()` | 构建次轮用户 query 的 Prompt（继承/切域） |
| `next_assistant_prompt()` | 构建次轮助手回复的 Prompt |
| `build_rule_injection_prompt()` | 构建规则注入段（动作/对象/描述三列强制绑定） |
| `load_tool_reasons()` | 加载工具状态 → 原因映射 |
| `load_followup_types()` | 加载工具追问类型映射 |

Prompt 设计要点：
- **三列强制绑定**：每个需求的动作必须来自 `actions`，场景边界来自 `description`，操作对象来自 `objects`
- **语言特征注入**：随机采样 1 个口语化特征融入指令
- **Skill 类工具**：特殊处理 Skill 类型工具的复合场景表达
- **追问/选择状态**：根据 followup_type 指导 LLM 生成缺失参数的追问或选项

### `state_machine.py` — 状态机引擎

`ToolStateManager` 类核心方法：

| 方法 | 功能 |
|------|------|
| `generate_initial_results()` | 生成首轮工具的初始执行状态（按概率分布采样） |
| `map_history_states()` | 将上一轮状态按转移矩阵映射为当前轮状态 |
| `handle_context_and_supplement()` | 上下文继承/切域决策 + 任务补充 |

**状态转移概率矩阵**：预定义了从每种状态到下一状态的转移概率，例如：
- `STATUS_SUCCESS` → 95% 无后续、5% 撤销
- `STATUS_FAILED` → 95% 重试、5% 取消
- `STATUS_EXECUTING` → 20% 取消 / 40% 补充 / 40% 静默

**切域机制**：每轮有一定概率（随轮次指数衰减）切换到全新场景，模拟用户话题跳跃。

### `llm_api_client.py` — LLM API 客户端

```python
call_llm()        # 同步调用（OpenAI 兼容接口）
call_llm_async()  # 异步调用（AsyncOpenAI，支持真并发）
```

特性：
- 基于 OpenAI SDK 的 `OpenAI` / `AsyncOpenAI` 客户端
- 内置重试机制（默认 3 次）
- 支持 `text` / `json` 两种响应格式
- 可配置 `temperature`、`max_tokens`、`timeout`

### `task_splitter.py` — 任务分解模块

将复合用户指令拆解为单轮单任务：

```
输入："对比杭州、上海、南京三个城市的天气"
输出：["查询杭州的天气", "查询上海的天气", "查询南京的天气", "对比三个城市的天气"]
```

| 函数 | 功能 |
|------|------|
| `decompose_query()` | 调用任务分解模型拆解指令 |
| `split_tasks()` | 按 `<br>` 分隔符解析分解结果 |
| `generate_tool_task_mapping()` | 将分解后的任务映射到对应工具 |
| `process_decomposition_for_dialog()` | 集成接口，返回标准化的分解结果 |

### `dialog_generator.py` — 主流程编排

```
generate_one_group() 异步流程：
  ┌──────────────────────────────────────┐
  │ 1. 采样工具 (sample_tools_by_strategy)│
  │ 2. 采样任务类型                       │
  │ 3. 生成初始状态 (state_machine)       │
  │ 4. 构造首轮 query prompt → LLM 生成   │
  │ 5. 任务分解 (task_splitter, 可选)     │
  │ 6. 构造首轮 assistant prompt → LLM    │
  └──────────────┬───────────────────────┘
                 │ 循环 num_rounds-1 次
  ┌──────────────▼───────────────────────┐
  │ 7. 状态转移 (map_history_states)      │
  │ 8. 上下文处理 (handle_context)        │
  │ 9. 构造次轮 query prompt → LLM 生成   │
  │10. 任务分解 (可选)                    │
  │11. 构造次轮 assistant prompt → LLM    │
  └──────────────────────────────────────┘
```

**并发架构**：使用 `asyncio.gather` + `Semaphore` 实现多组并发生成，通过 `asyncio.Lock` 保护共享的 `first_round_pool` 和 `tool_usage`。

**首轮复用池**：成功生成的首轮数据存入池中，后续组有一定概率（`reuse_first_round_prob`）直接复用，加速生成并保持多样性。

### `batch_run.py` — 批量运行

遍历 `ROUNDS_GROUPS_CONFIG` 中定义的不同 `num_rounds` × `num_groups` 组合，依次写入 `generation_config.json` 并调用 `dialog_generator.py`，自动收集结果和运行日志。

### `build_full_tool_reference.py` — 工具参考文档生成流水线

独立脚本，分两个 Phase 生成完整的工具参考文档：

| Phase | 功能 | 并发 |
|-------|------|------|
| Phase 1 | LLM 提取每个工具的 actions/objects/premises | 20 |
| Phase 2 | LLM 分析每个工具的可能执行状态 | 20 |
| 合并 | 合并两阶段结果 + 追问类型标注 | — |

---

## 运行方式

```bash
# 单次运行（使用 generation_config.json 中的参数）
python dialog_generator.py

# 批量运行（遍历多组配置）
python batch_run.py
```

`generation_config.json` 关键参数：

```json
{
    "num_groups": 30,           // 生成组数
    "num_rounds": 3,            // 每组对话轮数
    "min_tools": 1,             // 最少工具数
    "max_tools": 3,             // 最多工具数
    "sampling_strategy": "RANDOM",
    "reuse_first_round_prob": 0,// 首轮复用概率
    "decomposition_enabled": true,
    "force_first_round_states": false
}
```

---

## 数据流图

```
generation_config.json  ─┐
tool_reference.xlsx ─────┤
linguistic_features.json ─┤
                          ├──→ dialog_generator.py ──→ dialog_dataset.xlsx
LLM API ──────────────────┤        │
Task Split API ───────────┘        │
                              并发控制 (Semaphore)
                              首轮复用池 (共享内存)
                              状态转移矩阵 (概率驱动)
```

## 技术栈

- **语言**：Python 3.10+
- **LLM SDK**：OpenAI SDK（异步原生并发）
- **数据**：pandas (Excel I/O)、json
- **异步**：asyncio + httpx
- **架构模式**：状态机 + Prompt Engineering + 配置驱动
