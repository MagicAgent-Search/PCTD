# 工具召回评估

评估工具召回服务（`tool_recall_service_multi_gpu.py`）的召回效果。

## 目录结构

```
evaluation/tool_recall/
├── eval_tool_recall.py   # 评估主脚本
├── eval.sh               # 评估启动脚本（环境变量配置）
├── metric.py             # 评估指标：NDCG / CompletionRate
└── wandb/                # wandb 日志目录
```

## 文件说明

### `eval_tool_recall.py`

评估主脚本，负责：
1. **启动工具召回服务** — 若目标端口无服务运行，以子进程方式启动 `tool_recall_service_multi_gpu.py`，等待就绪
2. **批量召回** — 读取 JSON 数据，通过 HTTP 并发调用 `/v1/tool_call/batch_predict` 获取每个样本的 top-k 工具
3. **计算指标** — 对每个 plan 字段分别计算 NDCG、完成率
4. **输出 Excel** — 包含「逐样本结果」「汇总统计」「分域统计」「分轮次统计」四个 sheet
5. **清理服务** — 默认评估结束后杀掉服务进程（可通过 `--keep_service` 保留）

### `eval.sh`

一键启动评估的 shell 脚本，通过环境变量配置所有参数。

### `metric.py`

三个评估指标：

| 指标 | 函数 | 含义 |
|------|------|------|
| NDCG@k | `calc_ndcg` | 归一化折损累计增益，考虑召回的工具与标注工具的顺序匹配程度（二值相关） |
| CompletionRate | `calc_completion_rate` | 标注工具是否全部被召回（允许多余召回），0/1 指标 |

## 参数说明

### 数据相关参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| `--data_path` | `$1` (位置参数) | `data/ToolRet/toolret_in.json` | JSON 数据文件，顶层为数组，每条样本含 plan 和 gt-tools |
| `--plan_field` | `PLAN_FIELD` | `gt-plan,recall_query` | 待评估的 plan 字段名，多个用逗号分隔 |
| `--tools_field` | `TOOLS_FIELD` | `gt-tools` | 标注工具的字段名 |

### 服务相关参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| `--port` | `PORT` | `8020` | 工具召回服务端口 |
| `--emb_model_path` | `EMB_MODEL_PATH` | Qwen3-Embedding-4B 路径 | Embedding 模型路径 |
| `--tool_api_path` | `TOOL_API_PATH` | `data/ToolRet/toolret工具定义.xlsx` | 工具描述 Excel 文件 |
| `--embed_cache_dir` | `EMBED_CACHE_DIR` | (空) | 预计算 embedding 缓存目录，指定后跳过在线生成 |
| `--rerank` | `RERANK` | (空) | 是否启用 rerank 模型 |

### 评估相关参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| `--top_k` | `TOP_K` | `10` | 评估 top-k |
| `--final_top_k` | `FINAL_TOP_K` | `10` | 召回服务的 top-k |
| `--num_concurrent` | `NUM_CONCURRENT` | `8` | HTTP 并发数 |

### 输出相关参数

| 参数 | 环境变量 | 默认值 | 说明 |
|------|----------|--------|------|
| `--output_path` | `OUTPUT_PATH` | 自动（与数据文件同目录） | 输出目录 |
| `--output_filename` | `OUTPUT_FILENAME` | `nofintune_tool_recall_score.xlsx` | 输出 Excel 文件名 |
| `--keep_service` | `KEEP_SERVICE` | `1` | 传 `1` 保留服务不杀掉 |

## 数据格式

输入 JSON 文件格式示例：

```json
[
  {
    "gt-plan": "打开WiFi<br>连接蓝牙设备",
    "recall_query": "打开WiFi<br>连接蓝牙设备",
    "gt-tools": "wifi_manager<br>bluetooth_manager",
    "domain": "设置",
    "turn": "单轮"
  }
]
```

- `gt-tools` 字段中的工具名以 `<br>` 分割
- 工具名 `"not_supported"` 会被自动过滤

## 使用方式

### 离线生成 Embedding 缓存（可选但推荐）

当工具知识库较大时，建议先离线预计算 embedding，后续在线服务直接加载，大幅缩短启动时间：

```bash
python ../common/tool_recall_service/generate_embeddings.py \
    --emb_model_path /path/to/Qwen3-Embedding-4B \
    --tool_api_path /path/to/tool_api.xlsx \
    --output_dir /path/to/cache \
    --gpu_id 0
```

### 方式一：Shell 脚本（推荐）

```bash
# 基础用法
bash eval.sh /path/to/data.json

# 自定义参数
TOP_K=15 FINAL_TOP_K=15 NUM_CONCURRENT=16 bash eval.sh /path/to/data.json

# 启用 rerank
RERANK=1 bash eval.sh /path/to/data.json

# 使用预计算的 embedding 缓存加速启动
EMBED_CACHE_DIR=/path/to/cache bash eval.sh

# 评估后保留服务
KEEP_SERVICE=1 bash eval.sh
```

### 方式一(附)：单独启动/测试服务

```bash
# server 模式（从缓存加载）
EMBED_CACHE_DIR=/path/to/cache bash ../common/tool_recall_service/start_tool_recall_service.sh

# local 模式（单进程调试）
python ../common/tool_recall_service/tool_recall_service_multi_gpu.py --mode local \
    --embed_cache_dir /path/to/cache
```

### 方式二：Python 直接运行

```bash
python eval_tool_recall.py \
    --data_path /path/to/data.json \
    --plan_field "gt-plan,recall_query" \
    --tools_field "gt-tools" \
    --top_k 10 \
    --final_top_k 10 \
    --num_concurrent 8 \
    --port 8020 \
    --emb_model_path /path/to/Qwen3-Embedding-4B \
    --tool_api_path /path/to/tool_api.xlsx \
    --output_filename "tool_recall_score.xlsx"
```

## 输出文件

生成的 Excel 文件包含四个 sheet：

| Sheet | 内容 |
|-------|------|
| 逐样本结果 | 原始数据 + 各 plan_field 的 NDCG/CompletionRate/召回工具列表 |
| 汇总统计 | 各 plan_field 的平均指标 |
| 分域统计 | 按 `domain` 字段分组的统计（如有） |
| 分轮次统计 | 按 `turn` 字段分组的统计（如有） |

## 依赖

- Python 3
- 工具召回服务 `common/tool_recall_service/tool_recall_service_multi_gpu.py`
- 对应 Embedding 模型（默认 Qwen3-Embedding-4B）
