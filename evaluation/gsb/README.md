# LLM as Judge 评估系统

本系统用于评估任务分解（Task Decomposition）系统的输出质量，采用LLM as Judge方法，通过多个大模型进行pairwise comparison或absolute评分，评估改写质量和拆解质量两个核心维度。

## 目录

- [核心特性](#核心特性)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [评估模式详解](#评估模式详解)
- [评估维度](#评估维度)
- [评估指标](#评估指标)
- [配置参数详解](#配置参数详解)
  - [judge_models.yaml](#judge_modelsyaml)
  - [evaluation.yaml](#evaluationyaml)
  - [prompts.yaml](#promptsyaml)
- [命令行参数](#命令行参数)
- [数据格式](#数据格式)
- [输出示例](#输出示例)
- [代码调用示例](#代码调用示例)
- [注意事项](#注意事项)

---

## 核心特性

- **多模型评估**：支持 3-5 个大模型作为 Judge，通过多模型投票降低单一模型的偏差
- **双评估模式**：
  - `pairwise`：两两比较，Judge 判断方案A和方案B哪个更好，输出 GSB 评分
  - `absolute`：绝对评分，Judge 对单个方案独立打分（1-5分）
- **云端 API 集成**：直接使用云端模型，无需本地部署，支持共享全局配置
- **多模型投票**：支持 majority（多数表决）、unanimous（全票一致）、weighted（加权投票）三种策略
- **OursBench适配**：自动识别 OursBench 数据格式，从 `messages` 字段提取 query 和 history

---

## 目录结构

```
evaluation/gsb/
├── config/                           # 配置文件
│   ├── judge_models.yaml            # Judge模型配置（云端API / 本地模型）
│   ├── prompts.yaml                 # Prompt模板（评估维度 + 输出格式）
│   └── evaluation.yaml              # 评估流程配置（并发/重试/输出等）
├── core/                            # 核心模块
│   ├── model_client.py              # 模型客户端（OpenAI SDK封装）
│   ├── prompt_builder.py            # Prompt构建器
│   ├── gsb_scorer.py               # GSB评分器（verdict解析 + 分数计算）
│   ├── result_aggregator.py         # 结果聚合器（多模型投票 + 报告生成）
│   └── judge_engine.py              # 评估引擎（流程总控）
├── runners/                         # 运行脚本
│   └── evaluate.py                  # 命令行评估入口
├── outputs/                         # 输出目录
│   ├── evaluation_results_{suffix}.json   # 每个任务的评估结果
│   ├── evaluation_report_{suffix}.txt     # 每个任务的评估报告
│   ├── all_tasks_results.json             # 多任务合并结果
│   └── all_tasks_report.txt              # 多任务汇总报告
└── README.md
```

---

## 快速开始

### 1. 配置Judge模型

编辑 `config/judge_models.yaml`，云端模型已预配置：

```yaml
cloud_api:
  base_url: ""
  api_key: ""  # 替换为你的API Key
  proxy:
    http://: ""
    https://: ""

judge_models:
  - name: "qwen3.6-plus"
    model_type: "cloud_api"
    temperature: 0.0
    max_tokens: 2048
```

如需使用本地vLLM模型，设置 `model_type: "openai_compatible"` 并指定 `api_base`。

### 2. 准备测试数据

支持**标准格式**和 **OursBench格式**（自动识别），详见[数据格式](#数据格式)。

### 3. 运行评估

```bash
# 验证模型连接是否正常
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx \
    --validate

# Pairwise评估（预测 vs Ground Truth）
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx \
    --output_dir ./evaluation/gsb/outputs \
    --mode pairwise

# Absolute评估（独立评分）
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx \
    --output_dir ./evaluation/gsb/outputs \
    --mode absolute

# 采样评估（只评估100条）
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx \
    --output_dir ./evaluation/gsb/outputs \
    --sample_size 100

# 多字段评估（同时评估多个模型的预测结果）
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx\
    --output_dir ./evaluation/gsb/outputs \
    --pred_field "deepseek-v4_predict,kimi-k2.6_predict" \
    --mode pairwise

# 多字段两两PK（不传gt_field，pred字段之间互相比较）
python -m evaluation.gsb.runners.evaluate \
    --config_dir ./evaluation/gsb/config \
    --input_file ./data/xxxx \
    --output_dir ./evaluation/gsb/outputs \
    --pred_field "model_a_predict,model_b_predict,model_c_predict" \
    --mode pairwise
```

---

## 评估模式详解

### `pairwise` — 两两比较（默认）

同时把**方案A**（预测结果）和**方案B**（Ground Truth）交给 Judge，让 Judge 判断哪个更好。

```
Judge 收到的输入:
  方案A (pred_plan): "关闭拼多多<br>播放林俊杰的《江南》"
  方案B (gt-plan):    "关闭拼多多这个应用<br>播放一首林俊杰的《江南》"

Judge 判断: 方案A更好 → "A"  (Win,  +1)
           方案B更好 → "B"  (Lose, -1)
           差不多   → "SAME" (Tie,  0)
```

- **适用场景**：与 GT 对标看差距、比较两个模型/版本哪个更好
- **最终指标**：Win Rate、Lose Rate、Tie Rate、Avg GSB Score

### `absolute` — 绝对评分

只把**一个方案**（预测结果）交给 Judge，让 Judge 独立打分（1-5分），不与其他方案比较。

```
Judge 收到的输入:
  待评估方案: "关闭拼多多<br>播放林俊杰的《江南》"
  对话历史: 用户: 麻烦帮我关闭这个应用 ...

Judge 评分: 该方案在改写质量、拆解质量上能打几分？
  → overall_score: 1(很差) ~ 5(很好)
```

- **适用场景**：没有 GT 时直接评价输出质量、评估单个模型的绝对水平
- **最终指标**：平均综合分、分数分布、Judge一致率

### 多字段评估（`--pred_field` 支持逗号分隔）

`--pred_field` 支持传入多个字段名（逗号分隔），一次运行即可评估多个模型的预测结果。

| 条件 | 行为 | 示例（pred_field="a,b,c"） |
|------|------|---------------------------|
| **Absolute** + 多字段 | 每个 pred_field 独立评分 | 3个任务：评估a、评估b、评估c |
| **Pairwise** + 有 `gt_field` | 每个 pred 分别与 GT 比较 | 3个任务：a_vs_gt, b_vs_gt, c_vs_gt |
| **Pairwise** + 无 `gt_field` | pred 字段之间两两 PK（C(n,2)组合） | 3个任务：a_vs_b, a_vs_c, b_vs_c |

每个任务独立保存结果文件（`evaluation_results_{suffix}.json`），同时产出合并汇总文件 `all_tasks_results.json` 和 `all_tasks_report.txt`。

---

## 评估维度

### 一、改写质量（权重60%）

评估方案将用户原始指令改写为规范、完整、无歧义意图描述的质量。

| 子维度 | 权重 | 评估内容 |
|--------|------|----------|
| 简明规范性与信息保真度 | 20% | 是否移除口语化冗余？表达是否规范简洁？操作对象、约束条件、关键信息是否完整保留？语义是否与原始意图一致？ |
| 多轮上下文处理 | 40% | 指代消解是否正确？前后轮信息继承是否完整？纠正/取消/切域判断是否准确？ |
| 多任务追问继承 | 40% | 多任务追问场景下，上一轮未完成的任务是否正确继承？已完成的任务是否排除？ |

### 二、拆解质量（权重40%）

评估在改写基础上，任务拆解的粒度和逻辑是否合理。

| 子维度 | 权重 | 评估内容 |
|--------|------|----------|
| 粒度合理性 | 40% | 是否遵循拆解规则？有无「该拆不拆」或「不该拆乱拆」？ |
| 逻辑依赖处理 | 30% | 位置/信息/条件依赖是否被正确识别并拆为前置子任务形成依赖链？ |
| 独立性与完整性 | 30% | 子任务之间是否相互独立、无重叠无嵌套？合在一起是否完整覆盖用户全部意图，无遗漏无多余？ |

---

## 评估指标

### Pairwise模式

| 指标 | 含义 | 计算公式 | 取值范围 |
|------|------|----------|----------|
| Win Rate | 方案A优于方案B的比例 | `good_count / total` | 0 ~ 1 |
| Lose Rate | 方案A劣于方案B的比例 | `bad_count / total` | 0 ~ 1 |
| Tie Rate | 两者相当的比例 | `same_count / total` | 0 ~ 1 |
| Avg GSB Score | 平均GSB分数 | `Σ(verdict→gsb) / total` | -1 ~ 1 |
| Consistent Rate | 所有Judge模型判断一致的比例 | `一致样本数 / total` | 0 ~ 1 |

### Absolute模式

| 指标 | 含义 | 计算公式 | 取值范围 |
|------|------|----------|----------|
| 平均综合分 | 所有样本综合评分的均值 | `Σ(avg_overall_score) / total` | 1 ~ 5 |
| 最低分 / 最高分 | 样本中的极值 | `min / max of avg_overall_score` | 1 ~ 5 |
| 分数分布 | 各分数段的样本数量 | 按1/2/3/4/5分组统计 | — |
| Judge一致率 | Judge间评分标准差 < 0.5 的样本占比 | `一致样本数 / total` | 0 ~ 1 |

---

## 配置参数详解

### judge_models.yaml

#### `cloud_api` — 云端 API 全局配置

所有 `model_type: "cloud_api"` 的模型共享此配置，模型级配置可覆盖全局配置。

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `cloud_api.base_url` | string | 是 | `https://dashscope.aliyuncs.com/compatible-mode/v1` | API 兼容模式地址 |
| `cloud_api.api_key` | string | 是 | — | API Key，从对应云平台控制台获取 |
| `cloud_api.proxy` | map | 否 | — | 代理配置，需代理访问时设置。格式：`{"http://": "url", "https://": "url"}` |

#### `judge_models[]` — 单个Judge模型配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `name` | string | 是 | — | 模型名称，如 `qwen3.6-plus`、`qwen3.7-max`、`deepseek-v4-pro`、`kimi-k2.6`、`MiniMax-M2.5`、`glm-5.1` 等 |
| `model_type` | enum | 否 | `openai_compatible` | 模型类型：`cloud_api`（云端API，走代理）\| `openai_compatible`（本地vLLM，直连） |
| `api_base` | string | 条件必填 | — | API地址。`cloud_api` 类型可选（默认用全局），`openai_compatible` 类型必填，如 `http://localhost:8000/v1` |
| `api_key` | string | 条件必填 | `"EMPTY"` | API密钥。`cloud_api` 类型可选（默认用全局），`openai_compatible` 类型按需填写 |
| `proxy` | map | 否 | — | 代理配置，覆盖全局配置，仅对当前模型生效 |
| `timeout` | int | 否 | `120` | 单次请求超时时间（秒） |
| `temperature` | float | 否 | `0.0` | 生成温度，建议设为 0.0 以获得稳定的评分结果。取值范围 0.0 ~ 2.0，越大随机性越强 |
| `max_tokens` | int | 否 | `2048` | 单次响应的最大 token 数，需要足够容纳 Judge 返回的 JSON |
| `description` | string | 否 | — | 模型描述（仅用于文档，不影响运行） |

#### `voting` — 投票策略配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `voting.strategy` | enum | 否 | `majority` | 投票策略：`majority`（多数表决）\| `unanimous`（全票一致）\| `weighted`（加权投票） |
| `voting.min_agreement` | int | 否 | `2` | 最少一致模型数，仅对 `majority` 策略生效。例如设为 3 表示至少需要 3 个 Judge 模型判断一致才采纳，否则判为 `SAME` |
| `voting.weights` | map | 否 | 所有模型 `1.0` | 模型权重，仅对 `weighted` 策略生效。格式：`{"模型名": 权重}`，权重越大该模型判断越有影响力 |

> **注意**：`voting` 投票策略仅在 **Pairwise 模式**下生效。Absolute 模式是对各 Judge 的连续评分（1-5分）直接取均值，不涉及投票机制。

##### 投票策略对比

| 策略 | 最终判决规则 | 适用场景 |
|------|-------------|----------|
| `majority` | 票数最多的判决，且票数 ≥ `min_agreement`；否则 `SAME` | 一般场景，多数模型一致即可 |
| `unanimous` | 所有模型完全一致才生效；否则 `SAME` | 要求极高一致性 |
| `weighted` | 按配置的权重累加，选权重总和最大的判决 | 对某个模型的判断更有信心 |

---

### evaluation.yaml

#### `dataset` — 数据集配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `dataset.input_file` | string | 否 | `""` | 测试数据文件路径，运行时由 `--input_file` 参数覆盖 |
| `dataset.output_dir` | string | 否 | `"./evaluation/outputs"` | 输出目录，运行时由 `--output_dir` 参数覆盖 |
| `dataset.sample_size` | int / null | 否 | `null` | 采样数量。`null` 表示评估全部样本；数字表示随机采样 N 条 |
| `dataset.format` | enum | 否 | `json` | 数据文件格式：`json`（JSON数组）\| `jsonl`（每行一个JSON对象） |

#### `comparison` — 比较模式配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `comparison.mode` | enum | 否 | `pairwise` | 评估模式：`pairwise` 或 `absolute`，详见[评估模式详解](#评估模式详解)。命令行 `--mode` 参数可覆盖 |
| `comparison.pred_field` | string | 否 | `pred_plan` | 预测结果在 JSON 数据中的字段名。**支持逗号分隔多个字段**（如 `"model_a,model_b"`），运行时 `--pred_field` 参数可覆盖。多字段时每个字段独立评估，详见[多字段评估](#多字段评估-pred_field-支持逗号分隔) |
| `comparison.gt_field` | string | 否 | `gt-plan` | Ground Truth 在 JSON 数据中的字段名。运行时 `--gt_field` 参数可覆盖。Pairwise 模式下：传入时每个 pred 与 GT 比较，不传时 pred 字段之间两两 PK |
| `comparison.data_format` | enum | 否 | `auto` | 输入数据格式：`oursbench`（messages+gt-plan格式）\| `standard`（query+history格式）\| `auto`（自动检测，有 `messages` 字段则按 OursBench 处理） |

##### `data_format` 详解

| 值 | 行为 |
|----|------|
| `auto` | 自动检测：样本中有 `messages` 字段 → 按 OursBench 格式处理；否则按 `standard` 格式处理 |
| `oursbench` | 强制按 OursBench 格式处理，从 `messages` 提取 query/history，从 `pred_field`/`gt_field` 提取方案A/B |
| `standard` | 强制按标准格式处理，直接使用 `query`/`history`/`response_a`/`response_b` 字段 |

#### `gsb` — GSB评分配置（仅 pairwise 模式使用）

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `gsb.good_score` | int | 否 | `1` | Judge 判断方案A更好时的分数 |
| `gsb.same_score` | int | 否 | `0` | Judge 判断两者相当时的分数 |
| `gsb.bad_score` | int | 否 | `-1` | Judge 判断方案B更好时的分数 |

#### `concurrency` — 并发配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `concurrency.max_workers` | int | 否 | `5` | 线程池最大并发数，同时评估的样本数。根据 API 配额和网络带宽调整 |
| `concurrency.retry_times` | int | 否 | `3` | 失败重试次数。单次请求失败后的最大重试次数（不含首次） |
| `concurrency.retry_delay` | float | 否 | `2.0` | 重试间隔（秒），每次重试之间的等待时间 |
| `concurrency.timeout` | int | 否 | `120` | 单次请求超时时间（秒），超过此时间未返回视为失败 |

#### `output` — 输出配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `output.save_detailed_results` | bool | 否 | `true` | 是否保存每个样本的详细评估结果（含每个 Judge 的原始响应） |
| `output.save_aggregated_stats` | bool | 否 | `true` | 是否保存聚合统计结果 |
| `output.save_intermediate` | bool | 否 | `true` | 是否保存中间结果，用于断点续评（当前版本预留） |
| `output.report_format` | list | 否 | `["json", "txt"]` | 报告输出格式：`json`（结构化JSON）\| `txt`（可读文本报告） |

#### `logging` — 日志配置

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `logging.level` | enum | 否 | `INFO` | 日志级别：`DEBUG` \| `INFO` \| `WARNING` \| `ERROR` |
| `logging.file` | string | 否 | `"./evaluation/outputs/evaluation.log"` | 日志文件路径 |
| `logging.console` | bool | 否 | `true` | 是否同时输出到控制台 |

---

### prompts.yaml

Prompt模板采用**分离式设计**：共享评估知识放 `system_prompt`，模式专属的输出格式放 `*_system_prompt`，场景数据放 `*_user_prompt`。

#### 顶层参数

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `system_prompt` | string | 是 | — | 共享系统指令（角色定义 + 评估框架 + 改写/拆解准则 + 评估维度详述 + 评分纪律） |
| `pairwise_system_prompt` | string | 是 | — | Pairwise模式专属系统指令（输出JSON格式 + 评分说明） |
| `absolute_system_prompt` | string | 是 | — | Absolute模式专属系统指令（输出JSON格式 + 评分说明） |
| `pairwise_user_prompt` | string | 是 | — | Pairwise模式用户消息模板（场景背景 + 两个方案对比），使用 `{history}` `{query}` `{response_a}` `{response_b}` 占位符 |
| `absolute_user_prompt` | string | 是 | — | Absolute模式用户消息模板（场景背景 + 待评估方案），使用 `{history}` `{query}` `{response}` 占位符 |
| `dimension_weights` | map | 是 | — | 维度权重配置 |

#### `dimension_weights` — 维度权重

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `rewrite` | float | `0.6` | 改写质量权重 |
| `decompose` | float | `0.4` | 拆解质量权重 |
| `rewrite_weights.conciseness_fidelity` | float | `0.20` | 简明规范性与信息保真度在改写质量中的权重 |
| `rewrite_weights.context` | float | `0.40` | 多轮上下文处理在改写质量中的权重 |
| `rewrite_weights.multitask` | float | `0.40` | 多任务追问继承在改写质量中的权重 |
| `decompose_weights.granularity` | float | `0.40` | 粒度合理性在拆解质量中的权重 |
| `decompose_weights.logic` | float | `0.30` | 逻辑依赖处理在拆解质量中的权重 |
| `decompose_weights.completeness` | float | `0.30` | 独立性与完整性在拆解质量中的权重 |

---

## 命令行参数

```bash
python -m evaluation.gsb.runners.evaluate [选项]
```

| 参数 | 类型 | 必填 | 默认值 | 说明 |
|------|------|------|--------|------|
| `--config_dir` | path | 否 | `./evaluation/gsb/config` | 配置文件目录路径，需包含 `judge_models.yaml`、`prompts.yaml`、`evaluation.yaml` |
| `--input_file` | path | **是** | — | 测试数据文件路径，支持 `.json`（JSON数组）和 `.jsonl`（每行一个JSON） |
| `--output_dir` | path | 否 | `./evaluation/gsb/outputs` | 输出目录，结果文件写入此处 |
| `--sample_size` | int | 否 | `null` | 随机采样数量。不指定则评估全部样本，指定后从全量中随机抽取 N 条 |
| `--mode` | enum | 否 | `null`（配置文件） | 评估模式：`pairwise` \| `absolute`。不指定则使用 `evaluation.yaml` 中的 `comparison.mode` |
| `--data_format` | enum | 否 | `auto` | 数据格式：`auto` \| `oursbench` \| `standard`。详见 [data_format 详解](#data_format-详解) |
| `--pred_field` | string | 否 | `null`（配置文件） | 预测结果字段名，**支持逗号分隔多个字段**（如 `--pred_field "field1,field2"`）。覆盖 `evaluation.yaml` 中的 `comparison.pred_field` |
| `--gt_field` | string | 否 | `null`（配置文件） | Ground Truth 字段名，覆盖 `evaluation.yaml` 中的 `comparison.gt_field`。Pairwise 模式下不传且配置为空时，pred 字段之间两两 PK |
| `--log_level` | enum | 否 | `INFO` | 日志级别：`DEBUG` \| `INFO` \| `WARNING` \| `ERROR` |
| `--validate` | flag | 否 | — | 仅验证所有 Judge 模型连接是否正常，不执行评估。验证成功后退出码 0，失败退出码 1 |

---

## 数据格式

系统支持两种输入数据格式，通过 `data_format` 参数或自动检测切换。

### 标准格式（`standard`）

适用于自定义数据，字段灵活可控：

```json
[
  {
    "id": "sample_001",
    "query": "关闭它，再打开Wi-Fi",
    "history": [
      {"role": "user", "content": "打开蓝牙"},
      {"role": "assistant", "content": "好的，蓝牙已打开。"}
    ],
    "response_a": "关闭蓝牙<br>打开Wi-Fi",
    "response_b": "关闭蓝牙和Wi-Fi"
  }
]
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `id` | string | 是 | 样本唯一标识 |
| `query` | string | 是 | 用户的当前查询（最后一条 user 消息的原始文本） |
| `history` | list | 否 | 对话历史，`[{role, content}]` 格式。空数组或 null 表示单轮对话 |
| `response_a` | string | pairwise必填 | 方案A（待比较的方案一，子任务用 `<br>` 分隔） |
| `response_b` | string | pairwise必填 | 方案B（待比较的方案二） |
| `response` | string | absolute必填 | 待评估的单个方案 |

### OursBench格式（`oursbench`）

项目原始数据集格式，自动从 `messages` 提取 query 和 history：

```json
[
  {
    "id": "场景_0_2",
    "messages": [
      {"role": "user", "content": "麻烦帮我关闭这个应用"},
      {"role": "assistant", "content": "请问您要关闭哪个应用？"},
      {"role": "user", "content": "拼多多，再帮我播放一首林俊杰的《江南》"}
    ],
    "gt-plan": "关闭拼多多这个应用<br>播放一首林俊杰的《江南》",
    "gt-tools": "close_app<br>operate_media",
    "pred_plan": "关闭拼多多<br>播放林俊杰的《江南》",
    "turn": 2,
    "tool_num": 2,
    "domain": "应用控制,影音娱乐",
    "domain_type": "in-domain"
  }
]
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `id` | string | 是 | 样本唯一标识 |
| `messages` | list | 是 | ChatML 格式的多轮对话，系统自动提取**最后一条 user 消息**作为 `query`，之前的所有消息作为 `history` |
| `gt-plan` | string | 是 | 标准答案的任务分解结果，子任务用 `<br>` 分隔。pairwise 模式作为方案B，absolute 模式作为参考（不参与评分） |
| `gt-tools` | string | 否 | 标准答案的工具列表，GSB评估不使用此字段 |
| `pred_plan` | string | 是 | 模型预测的任务分解结果。字段名可通过 `comparison.pred_field` 配置 |
| `turn` | int | 否 | 对话轮次 |
| `tool_num` | int | 否 | 工具数量 |
| `domain` | string | 否 | 所属领域 |
| `domain_type` | string | 否 | 领域类型：`in-domain` / `out-domain` |

> **自动转换逻辑**：当 `data_format: "auto"`（默认）时，系统检测样本是否包含 `messages` 字段。如果有，自动提取 query 和 history，并从 `pred_field`（默认 `pred_plan`）和 `gt_field`（默认 `gt-plan`）读取方案A/B。

---

## 输出示例

### Pairwise模式报告

```
============================================================
LLM as Judge Pairwise 评估报告
============================================================

评估样本数: 500
Judge模型数: 5
Judge模型: qwen3.6-plus, qwen3.7-max, deepseek-v4-pro, kimi-k2.6, MiniMax-M2.5
评估维度: 改写质量 + 拆解质量

整体指标:
- Win Rate:  45.2% (226/500)
- Lose Rate: 12.8% (64/500)
- Tie Rate:  42.0% (210/500)
- Avg GSB Score: 0.324
- Consistent Rate: 78.6%

维度评分统计:
  改写质量:
    - 简明规范性与信息保真度: 4.1/5 (A: 4.0, B: 4.2)
    - 多轮上下文处理: 4.3/5 (A: 4.2, B: 4.4)
    - 多任务追问继承: 4.5/5 (A: 4.5, B: 4.5)
  拆解质量:
    - 粒度合理性: 3.8/5 (A: 3.7, B: 3.9)
    - 逻辑依赖处理: 4.0/5 (A: 3.9, B: 4.1)
    - 独立性与完整性: 4.1/5 (A: 4.0, B: 4.2)
```

### Absolute模式报告

```
============================================================
LLM as Judge Absolute 评估报告
============================================================

评估样本数: 500
Judge模型数: 5
Judge模型: qwen3.6-plus, qwen3.7-max, deepseek-v4-pro, kimi-k2.6, MiniMax-M2.5
评估维度: 改写质量 + 拆解质量

整体指标:
- 平均综合分: 3.85/5
- 最低分: 1.50/5
- 最高分: 5.00/5
- Judge一致率: 82.4%

分数分布:
  1分: = (3)
  2分: ====== (15)
  3分: ================== (120)
  4分: ============================== (260)
  5分: ============== (102)

维度评分统计:
  改写质量:
    - 简明规范性与信息保真度: 4.0/5
    - 多轮上下文处理: 4.2/5
    - 多任务追问继承: 4.3/5
  拆解质量:
    - 粒度合理性: 3.6/5
    - 逻辑依赖处理: 3.8/5
    - 独立性与完整性: 3.9/5
```

---

## 代码调用示例

```python
from evaluation.gsb.core import JudgeEngine
from evaluation.gsb.core.judge_engine import load_test_data

# 初始化引擎（支持多字段pred_field）
engine = JudgeEngine(
    config_dir="./evaluation/gsb/config",
    pred_field="qwen3.7-max_predict,deepseek-v4_predict",  # 逗号分隔多字段
    gt_field="gt-plan"
)

# 加载数据
data = load_test_data("./data/OursBench/xxxx.json")

# Pairwise评估（多字段时每个字段独立vs GT）
results = engine.evaluate(data=data, output_dir="./evaluation/gsb/outputs", mode="pairwise")

# 遍历各任务结果
for label, tr in results["task_results"].items():
    agg = tr["aggregated"]
    print(f"[{label}] Win Rate: {agg.get('win_rate', 0):.1%}")
    print(f"[{label}] Avg GSB Score: {agg.get('avg_gsb_score', 0):.3f}")

# 打印合并汇总报告
print(results["summary_report"])

# Absolute评估（多字段时每个字段独立评分）
engine_abs = JudgeEngine(
    config_dir="./evaluation/gsb/config",
    pred_field="model_a_predict,model_b_predict"
)
results = engine_abs.evaluate(data=data, output_dir="./evaluation/gsb/outputs", mode="absolute")
for label, tr in results["task_results"].items():
    agg = tr["aggregated"]
    print(f"[{label}] 平均综合分: {agg.get('avg_overall_score', 0):.2f}/5")
```

---

## 注意事项

1. **云端 API 密钥**：需在 `config/judge_models.yaml` 的 `cloud_api.api_key` 中配置有效的 API Key
2. **网络代理**：需代理访问时可在 `cloud_api.proxy` 中配置代理地址
3. **并发控制**：`max_workers` 不宜超过 API 并发配额，避免触发限流。多字段评估时每个任务串行执行，不会放大并发
4. **错误处理**：单个 Judge 模型请求失败会自动重试（默认 3 次），全部失败则判为 `SAME`（pairwise）或 3 分（absolute）
5. **位置偏差**：Pairwise 比较存在 position bias（Judge 可能倾向选择 A 或 B），建议交换 A/B 顺序重新评估取平均
6. **评分温度**：建议 `temperature: 0.0` 以获得确定性、可复现的评分结果
7. **中断恢复**：评估过程支持 Ctrl+C 中断，已完成的样本结果可通过 `save_intermediate: true` 保留中间结果
8. **多字段评估**：`--pred_field` 支持逗号分隔多字段。Pairwise 无 GT 场景需将配置中的 `gt_field` 设为空字符串 `""`，否则默认的 `"gt-plan"` 会使系统按"有 GT"模式运行
