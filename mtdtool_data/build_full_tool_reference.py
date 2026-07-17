# -*- coding: utf-8 -*-
"""
合并流水线：一键生成完整的工具参考文档


"""
import pandas as pd
import json
import time
import re
import asyncio
import os
import sys
import argparse
import requests
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_api_client import call_llm

# ================= 配置 =================
_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INPUT_EXCEL = os.path.join(_BASE_DIR, "data", "tool_input.xlsx")
PHASE1_OUTPUT = os.path.join(_BASE_DIR, "data", "phase1_actions_objects.xlsx")
PHASE2_OUTPUT = os.path.join(_BASE_DIR, "data", "phase2_llm_status.xlsx")
MERGED_OUTPUT = os.path.join(_BASE_DIR, "data", "phase3_merged.xlsx")
FOLLOWUP_OUTPUT = os.path.join(_BASE_DIR, "data", "phase4_followup.xlsx")
FINAL_OUTPUT = os.path.join(_BASE_DIR, "data", "phase5_final.xlsx")

CONCURRENCY_QWEN = 20          # Phase 1 并发数
CONCURRENCY_DSV4 = 20          # Phase 2 并发数
SAVE_INTERVAL = 50             # 每处理 N 条保存一次

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# ================= Phase 1: 提取 actions/objects/premises (test_async) =================
PROMPT_TEMPLATE_PHASE1 = """你好！请帮我分析这个工具的用法，并提取相关信息。

工具名称：{tool_name}
工具描述：{description}
所属领域：{domain}

请帮我提取以下三个字段：
1. actions（动作）：用户调用该工具时可能使用的核心动词或口语化短语。
2. objects（任务对象）：该工具操作的具体实体或内容类别。
3. premises（前提条件）：使用该工具时隐含或明确的特定条件、环境或平台（如无明确前提，可为空）。

【严格边界约束（最高优先级）】
- actions、objects、premises 的提取必须**严格限定在 description 描述的范围内**。
- description 中未提及的动作、对象、前提条件一律**不得编造**。
- 如果 description 说"仅负责跳转到XX页面/不直接执行XX操作"，则 actions 只能是"打开""跳转到""进入"等导航类动词，**绝对不能**提取"校准""调整""执行"等实际操作动词。
- objects 必须是 description 中明确提到的操作对象类别，不得自行扩展。
- premises 必须是 description 中明确提到的使用条件或环境。

示例1（普通工具）：
工具描述：支持用户在荣耀浏览器中搜索内容的功能。
输出：{{
"actions": ["查找", "搜索", "查询", "搜一下"],
"objects": ["知识", "新闻", "网页"],
"premises": ["在浏览器中"]
}}

示例2（跳转类工具）：
工具描述：跳转到流量校准界面，打开对应卡槽的流量校准设置页面。本工具仅负责页面跳转，不直接执行流量校准操作。
输出：{{
"actions": ["打开", "跳转到", "进入"],
"objects": ["流量校准页面", "流量校准设置", "卡槽设置"],
"premises": []
}}

请直接返回一个JSON格式的结果，不要包含任何额外解释，谢谢！"""


def extract_json_from_text(text):
    """从大模型返回的文本中安全提取JSON"""
    if not text:
        return {"actions": [], "objects": [], "premises": []}
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*?\}', text)
        if match:
            try:
                return json.loads(match.group(0))
            except:
                pass
    return {"actions": [], "objects": [], "premises": []}


# ================= Phase 2: 分析工具状态 (analyze_tool_status) =================
STATUS_SUCCESS = "执行成功"
STATUS_EXECUTING = "正在执行"
STATUS_FAILED = "执行失败"
STATUS_ASK_DETAIL = "追问细节"
STATUS_SELECT = "选择"
STATUS_SILENT = "静默"

ALL_STATUSES = [
    STATUS_SUCCESS, STATUS_EXECUTING, STATUS_FAILED,
    STATUS_ASK_DETAIL, STATUS_SELECT, STATUS_SILENT
]


def req_baidu_dsv4(query):
    """调用 LLM 接口"""
    proxies = {
        'http': 'http://your-proxy.example.com:8080',
        'https': 'http://your-proxy.example.com:8080'
    }
    headers = {
        'Content-Type': 'application/json',
        'Authorization': 'Bearer YOUR_BEARER_TOKEN',
    }
    json_data = {
        'model': 'your-model',
        'messages': [{'role': 'user', 'content': query}],
        'temperature': 0.0,
        'top_p': 0.8,
        'stream': False,
        'think': False
    }
    url = 'https://your-api.example.com/v1/chat/completions'
    try:
        response = requests.post(url, headers=headers, proxies=proxies, json=json_data, timeout=120)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content']
    except Exception as e:
        logger.error(f"LLM 调用失败: {e}")
        return None


def build_status_prompt(tool_name, description, parameters, actions, objects, premises):
    """构建分析工具状态的提示词"""
    return f"""你是一个手机助手工具状态分析专家。请分析以下工具的每个动作(action)分别适合哪些状态。

## 工具信息
- 工具名称: {tool_name}
- 工具描述: {description}
- 可执行操作(actions): {actions}
- 操作对象(objects): {objects}
- 前提条件(premises): {premises}

## 可选状态列表
1. 执行成功: 工具成功完成任务
2. 正在执行: 工具正在执行中（适用于耗时操作，如下载、导航、播放等）
3. 执行失败: 工具执行失败
4. 追问细节: 需要向用户追问更多信息才能执行（如参数缺失、信息不完整）
5. 选择: 需要用户从多个选项中选择（如搜索结果、列表选择）
6. 静默: 可以静默执行，不需要用户交互（如查询类操作）

## 分析要求（核心重点）
1. **逐个分析每个 action 分别适合哪些状态**
2. **判断每个 action 适用的状态时，考虑**：
   - 该 action 是否需要用户提供参数？
   - 该 action 是否会产生多个结果供选择？
   - 该 action 是否是耗时操作？
   - 该 action 是否可以静默完成？
3. **reasons 场景描述必须站在用户提问的角度**
4. 根据工具整体判断常用程度和抽取概率

## 输出格式
请以JSON格式输出，不要输出其他内容：
{{
    "analysis": "简要分析该工具的执行流程",
    "possible_statuses": ["状态1", "状态2"],
    "sampling_probability": 0.X,
    "commonness_reason": "判断常用程度的理由",
    "action_status_mapping": {{
        "动作1": {{
            "applicable_statuses": ["执行成功", "执行失败"],
            "reasons": {{
                "执行成功": "用户说'...'",
                "执行失败": "用户说'...'，但由于某种原因失败"
            }}
        }}
    }},
    "reasons": {{
        "执行成功": "用户说'...'或'...'",
        "追问细节": "用户说'...'，但未提供必要参数"
    }}
}}"""


def parse_llm_response(response):
    """解析大模型返回的JSON结果"""
    if not response:
        return None
    try:
        return json.loads(response)
    except json.JSONDecodeError:
        match = re.search(r'\{[\s\S]*\}', response)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
    return None


# ================= Phase 4: 添加 followup_type (add_followup_type) =================
def analyze_followup_scenarios(tool_name, description, objects):
    """分析工具适合的追问场景（根据 objects 推断）"""
    objects = str(objects)

    if not objects or str(objects) == 'nan':
        return ""

    object_list = [obj.strip() for obj in str(objects).split(',')]
    followup_objects = {
        'APP应用': '应用名称', '应用程序': '应用名称', '应用': '应用名称',
        '联系人': '联系人', '电话号码': '电话号码', '短信': '短信内容',
        '时间': '时间', '地点': '地点', '目的地': '目的地', '出发地': '出发地',
        '文件': '文件选择', '图片': '图片选择', '视频': '视频选择', '音频': '音频选择',
        '日程': '日程信息', '闹钟': '闹钟信息', '提醒': '提醒信息', '笔记': '笔记信息',
    }
    inferred = []
    for obj in object_list:
        if obj in followup_objects:
            inferred.append(followup_objects[obj])
    return ', '.join(list(set(inferred))[:3]) if inferred else ""


# ================= Phase 5: 添加 选择类型 (add_selection_type) =================
def normalize_name(name: str) -> str:
    return str(name).strip().replace('\n', '').replace(' ', '').lower()


def determine_selection_type(tool_name: str, description: str) -> str:
    """根据工具描述关键词推断选择类型（不依赖具体工具名）"""
    name = normalize_name(tool_name)
    desc = str(description).strip()
    desc_lower = desc.lower()

    # 描述关键词 → 选择类型的映射规则
    keyword_rules = [
        # (关键词模式, 选择类型), 按优先级排列
        (r'打开.*应用|关闭.*应用|下载.*应用|卸载.*应用|锁定.*应用|管理.*应用', '应用名称'),
        (r'搜索.*应用|查找.*应用', '应用名称或关键词'),
        (r'打电话|拨号|呼叫|通话', '联系人或电话号码'),
        (r'发短信|发送消息|发消息|短信', '联系人或电话号码, 短信内容'),
        (r'添加.*联系|保存.*联系|新建.*联系|查询.*联系', '联系人姓名, 电话号码'),
        (r'创建.*提醒|设置.*提醒', '提醒内容, 时间'),
        (r'创建.*闹钟|设置.*闹钟', '闹钟时间, 重复规则'),
        (r'修改.*闹钟|删除.*闹钟|选择.*闹钟|管理.*闹钟', '闹钟选择'),
        (r'创建.*日程|添加.*日程|新建.*日程', '日程标题, 时间'),
        (r'修改.*日程|删除.*日程|取消.*日程|查看.*日程', '日程选择'),
        (r'创建.*任务|添加.*任务|新建.*任务', '任务标题, 内容'),
        (r'修改.*任务|删除.*任务|查看.*任务|取消.*任务', '任务选择'),
        (r'创建.*笔记|新建.*笔记|添加.*笔记', '笔记标题, 笔记内容'),
        (r'查看.*笔记|修改.*笔记|删除.*笔记', '笔记选择'),
        (r'打印', '文件选择, 打印参数'),
        (r'发送.*文件|分享.*文件', '文件选择, 接收对象'),
        (r'蓝牙.*配对|连接.*蓝牙|蓝牙.*设备', '设备名称'),
        (r'编辑.*图片|裁剪|修图|图片.*处理', '图片选择, 编辑操作'),
        (r'导航|出行|路线|地图', '目的地, 出行方式'),
        (r'查.*天气|天气.*查', '城市或地区'),
        (r'翻译', '翻译内容, 目标语言'),
        (r'计算|运算|求解|数学', '计算表达式'),
        (r'搜索|查找|查询', '搜索内容'),
        (r'倒计时|计时器|计时', '倒计时时长'),
        (r'酒店|住宿|预订.*房', '目的地, 入住日期'),
        (r'航班|机票|飞机', '出发地, 目的地'),
        (r'火车|高铁|动车|列车', '出发地, 目的地'),
        (r'快递|物流', '快递单号'),
        (r'转账', '收款人, 转账金额'),
        (r'电影|演出|演唱会|赛事', '电影/演出名称, 场次'),
        (r'购物|下单|购买|商品|订单', '商品名称'),
        (r'支付|收款|付款', '支付方式'),
        (r'充值|缴费|续费|账单', '账单类型'),
        (r'拍照|摄像|拍摄|相机', '拍照模式'),
        (r'截屏|截图', '截图方式'),
        (r'录屏|录制', '录屏设置'),
        (r'生成.*图片|创作.*图片|画.*图|AI.*图', '创作要求'),
        (r'练习.*口语|口语.*对话', '口语主题'),
        (r'扫码|扫描', '扫码类型'),
        (r'媒体.*播放|播放.*媒体|音乐|视频', '媒体名称'),
    ]

    for pattern, selection_type in keyword_rules:
        if re.search(pattern, desc_lower):
            return selection_type

    # 开关/设置/调节类工具通常不需要选择类型
    switch_keywords = [r'开启.*关闭|打开.*关闭|开关', r'设置|调整|调节|切换|修改', r'模式|亮度|音量|字体|壁纸|主题|铃声']
    for pat in switch_keywords:
        if re.search(pat, desc_lower):
            return ""

    # 问答/聊天类不需要选择类型
    if any(kw in desc_lower for kw in ['问答', '聊天', '对话', '咨询']):
        return ""

    # 兜底：描述含"选择"等关键词
    if any(kw in desc_lower for kw in ['选择', '挑选', '选取']):
        return "待确定的选择对象"
    if '指定' in desc_lower and '应用' in desc_lower:
        return "应用名称"
    if '指定' in desc_lower and '文件' in desc_lower:
        return "文件选择"

    return ""


# ================= Async 调用辅助 =================
async def call_qwen_async(prompt: str, sem: asyncio.Semaphore, max_retries: int = 3):
    """异步调用 LLM（带并发控制）"""
    async with sem:
        for attempt in range(max_retries):
            try:
                result = await asyncio.to_thread(call_llm, prompt, temperature=0.3)
                if result:
                    return result
            except Exception as e:
                logger.warning(f"LLM attempt {attempt + 1}/{max_retries}: {e}")
                await asyncio.sleep(2 * (attempt + 1))
        return None


async def call_dsv4_async(prompt: str, sem: asyncio.Semaphore, max_retries: int = 5):
    """异步调用 LLM（带并发控制）"""
    async with sem:
        for attempt in range(max_retries):
            try:
                result = await asyncio.to_thread(req_baidu_dsv4, prompt)
                if result:
                    return result
                logger.warning(f"LLM empty response (attempt {attempt + 1}/{max_retries})")
                await asyncio.sleep(2)
            except Exception as e:
                logger.error(f"LLM error (attempt {attempt + 1}/{max_retries}): {e}")
                await asyncio.sleep(min(5 * (attempt + 1), 30))
        return None


# ================= Phase 1 核心逻辑 =================
async def run_phase1(df):
    """Phase 1: 使用 LLM 提取 actions/objects/premises"""
    total = len(df)
    actions_list = [""] * total
    objects_list = [""] * total
    premises_list = [""] * total
    sem = asyncio.Semaphore(CONCURRENCY_QWEN)

    for batch_start in range(0, total, SAVE_INTERVAL):
        batch_end = min(batch_start + SAVE_INTERVAL, total)
        logger.info(f"Phase 1 批次: {batch_start + 1} ~ {batch_end} / {total}")

        tasks = []
        for idx in range(batch_start, batch_end):
            row = df.iloc[idx]
            tool_type = str(row.get('type', ''))
            desc = str(row.get('description', ''))
            params_str = str(row.get('parameters', ''))
            parts = []
            if tool_type and tool_type != 'nan':
                parts.append(f"类型: {tool_type}")
            parts.append(desc)
            if params_str and params_str != 'nan':
                parts.append(f"参数说明: {params_str}")
            enhanced_desc = "\n".join(parts)
            prompt = PROMPT_TEMPLATE_PHASE1.format(
                tool_name=str(row.get('tool_name', '')),
                description=enhanced_desc,
                domain=tool_type
            )
            tasks.append(call_qwen_async(prompt, sem))

        responses = await asyncio.gather(*tasks)
        for offset, resp in enumerate(responses):
            idx = batch_start + offset
            parsed = extract_json_from_text(resp) if resp else {"actions": [], "objects": [], "premises": []}
            actions_list[idx] = ", ".join(parsed.get("actions", []))
            objects_list[idx] = ", ".join(parsed.get("objects", []))
            premises_list[idx] = ", ".join(parsed.get("premises", []))
            tool_name = str(df.iloc[idx].get('tool_name', ''))
            logger.info(f"  Phase1 [{idx+1}/{total}] {tool_name}: actions={len(parsed.get('actions',[]))}, "
                        f"objects={len(parsed.get('objects',[]))}, premises={len(parsed.get('premises',[]))}")

        # 保存检查点
        temp_df = df.iloc[:batch_end].copy()
        temp_df['actions'] = actions_list[:batch_end]
        temp_df['objects'] = objects_list[:batch_end]
        temp_df['premises'] = premises_list[:batch_end]
        temp_df.to_excel(PHASE1_OUTPUT, index=False)
        logger.info(f"  [Phase1 保存] {batch_end}/{total} -> {PHASE1_OUTPUT}")

    df['actions'] = actions_list
    df['objects'] = objects_list
    df['premises'] = premises_list
    df.to_excel(PHASE1_OUTPUT, index=False)
    logger.info(f"Phase 1 完成！保存至: {PHASE1_OUTPUT}")
    return df


# ================= Phase 2 核心逻辑 =================
async def run_phase2(df):
    """Phase 2: 使用 LLM 分析工具状态"""
    total = len(df)
    results = [None] * total
    sem = asyncio.Semaphore(CONCURRENCY_DSV4)

    for batch_start in range(0, total, SAVE_INTERVAL):
        batch_end = min(batch_start + SAVE_INTERVAL, total)
        logger.info(f"Phase 2 批次: {batch_start + 1} ~ {batch_end} / {total}")

        tasks = []
        for idx in range(batch_start, batch_end):
            row = df.iloc[idx]
            prompt = build_status_prompt(
                str(row.get('tool_name', f'tool_{idx}')),
                str(row.get('description', '')),
                str(row.get('parameters', '')),
                str(row.get('actions', '')),
                str(row.get('objects', '')),
                str(row.get('premises', ''))
            )
            tasks.append(call_dsv4_async(prompt, sem))

        llm_responses = await asyncio.gather(*tasks)
        for offset, resp in enumerate(llm_responses):
            idx = batch_start + offset
            row = df.iloc[idx]
            tool_name = str(row.get('tool_name', f'tool_{idx}'))
            llm_result = parse_llm_response(resp) if resp else None
            result_row = build_status_result(row, llm_result)
            results[idx] = result_row
            logger.info(f"  Phase2 [{idx+1}/{total}] {tool_name}: {result_row['possible_statuses']}")

        # 保存检查点
        valid = [r for r in results[:batch_end] if r is not None]
        pd.DataFrame(valid).to_excel(PHASE2_OUTPUT, index=False)
        logger.info(f"  [Phase2 保存] {batch_end}/{total} -> {PHASE2_OUTPUT}")

    valid_results = [r for r in results if r is not None]
    result_df = pd.DataFrame(valid_results)
    result_df.to_excel(PHASE2_OUTPUT, index=False)
    logger.info(f"Phase 2 完成！保存至: {PHASE2_OUTPUT}")
    return result_df


def build_status_result(row, llm_result):
    """根据 LLM 返回结果构建一行状态记录"""
    tool_name = str(row.get('tool_name', ''))
    description = str(row.get('description', ''))
    parameters = str(row.get('parameters', ''))
    actions = str(row.get('actions', ''))
    objects = str(row.get('objects', ''))
    premises = str(row.get('premises', ''))

    if llm_result:
        possible_statuses = llm_result.get('possible_statuses', [])
        analysis = llm_result.get('analysis', '')
        sampling_probability = llm_result.get('sampling_probability', 0.5)
        commonness_reason = llm_result.get('commonness_reason', '')
        action_status_mapping = llm_result.get('action_status_mapping', {})
        reasons = llm_result.get('reasons', {})
        try:
            sampling_probability = max(0.0, min(1.0, float(sampling_probability)))
        except (ValueError, TypeError):
            sampling_probability = 0.5
        valid_statuses = [s for s in possible_statuses if s in ALL_STATUSES]
        return {
            'tool_name': tool_name,
            'description': str(description)[:100] + '...' if len(str(description)) > 100 else str(description),
            'actions': str(actions)[:100] + '...' if len(str(actions)) > 100 else str(actions),
            'objects': str(objects)[:100] + '...' if len(str(objects)) > 100 else str(objects),
            'premises': str(premises)[:100] + '...' if len(str(premises)) > 100 else str(premises),
            'parameters': str(parameters)[:200] + '...' if len(str(parameters)) > 200 else str(parameters),
            'analysis': analysis,
            'possible_statuses': ', '.join(valid_statuses),
            'status_count': len(valid_statuses),
            'sampling_probability': sampling_probability,
            'commonness_reason': commonness_reason,
            'action_status_mapping': json.dumps(action_status_mapping, ensure_ascii=False),
            'reasons': json.dumps(reasons, ensure_ascii=False)
        }
    else:
        return {
            'tool_name': tool_name,
            'description': str(description)[:100] + '...' if len(str(description)) > 100 else str(description),
            'actions': str(actions)[:100] + '...' if len(str(actions)) > 100 else str(actions),
            'objects': str(objects)[:100] + '...' if len(str(objects)) > 100 else str(objects),
            'premises': str(premises)[:100] + '...' if len(str(premises)) > 100 else str(premises),
            'parameters': str(parameters)[:200] + '...' if len(str(parameters)) > 200 else str(parameters),
            'analysis': 'LLM分析失败',
            'possible_statuses': f'{STATUS_SUCCESS}, {STATUS_FAILED}',
            'status_count': 2,
            'sampling_probability': 0.5,
            'commonness_reason': '',
            'action_status_mapping': '{}',
            'reasons': '{}'
        }


# ================= Phase 3: 自动合并 =================
def run_phase3():
    """Phase 3: 将 Phase 2 结果合并到 Phase 1 DataFrame"""
    logger.info("Phase 3: 合并 Phase 1 和 Phase 2 结果...")
    df_main = pd.read_excel(PHASE1_OUTPUT)
    df_llm = pd.read_excel(PHASE2_OUTPUT)

    merge_cols = ['analysis', 'possible_statuses', 'status_count', 'sampling_probability',
                  'commonness_reason', 'action_status_mapping', 'reasons']
    existing_cols = [c for c in merge_cols if c in df_llm.columns]

    # 按 tool_name 对齐合并
    # 先确保两端 tool_name 一致
    for i, row in df_llm.iterrows():
        llm_tool = str(row.get('tool_name', '')).strip().replace('\n', '')
        if i < len(df_main):
            df_main_tool = str(df_main.iloc[i].get('tool_name', '')).strip().replace('\n', '')
            if llm_tool != df_main_tool:
                logger.warning(f"Phase3 对齐警告: 第{i}行 tool_name 不匹配: '{llm_tool}' vs '{df_main_tool}'")

    for col in existing_cols:
        df_main[col] = df_llm[col].values[:len(df_main)]

    df_main.to_excel(MERGED_OUTPUT, index=False)
    logger.info(f"Phase 3 完成！合并后共 {len(df_main.columns)} 列，保存至: {MERGED_OUTPUT}")
    return df_main


# ================= Phase 4: 添加 followup_type =================
def run_phase4(df):
    """Phase 4: 添加 followup_type 列"""
    logger.info("Phase 4: 添加 followup_type...")
    followup_types = []
    for _, row in df.iterrows():
        fu = analyze_followup_scenarios(
            row.get('tool_name', ''),
            row.get('description', ''),
            row.get('objects', '')
        )
        followup_types.append(fu)
    df['followup_type'] = followup_types
    df.to_excel(FOLLOWUP_OUTPUT, index=False)
    with_fu = sum(1 for f in followup_types if f)
    logger.info(f"Phase 4 完成！总工具: {len(df)}, 需追问: {with_fu}, 保存至: {FOLLOWUP_OUTPUT}")
    return df


# ================= Phase 5: 添加 选择类型 =================
def run_phase5(df):
    """Phase 5: 添加 选择类型 列"""
    logger.info("Phase 5: 添加 选择类型...")
    selection_types = []
    for _, row in df.iterrows():
        st = determine_selection_type(
            str(row.get('tool_name', '')).strip().replace('\n', ''),
            str(row.get('description', ''))
        )
        selection_types.append(st)
    df['选择类型'] = selection_types
    df.to_excel(FINAL_OUTPUT, index=False)
    with_st = sum(1 for s in selection_types if s)
    logger.info(f"Phase 5 完成！总工具: {len(df)}, 有选择类型: {with_st}, 保存至: {FINAL_OUTPUT}")
    return df


# ================= 主流程 =================
async def main_async(start_phase=1):
    logger.info(f"{'='*60}")
    logger.info(f"全自动工具参考文档构建流水线")
    logger.info(f"输入: {INPUT_EXCEL}")
    logger.info(f"输出: {FINAL_OUTPUT}")
    logger.info(f"起始阶段: Phase {start_phase}")
    logger.info(f"{'='*60}")

    # Phase 1
    if start_phase <= 1:
        logger.info("\n>>> Phase 1: 提取 actions/objects/premises（LLM）")
        df = pd.read_excel(INPUT_EXCEL)
        logger.info(f"读取 {len(df)} 条工具")
        df = await run_phase1(df)
    else:
        if not os.path.exists(PHASE1_OUTPUT):
            logger.error(f"Phase 1 输出文件不存在: {PHASE1_OUTPUT}，无法从 Phase {start_phase} 开始")
            return
        df = pd.read_excel(PHASE1_OUTPUT)
        logger.info(f"跳过 Phase 1，加载已有结果: {PHASE1_OUTPUT} ({len(df)} 条)")

    # Phase 2
    if start_phase <= 2:
        logger.info("\n>>> Phase 2: 分析工具状态（LLM）")
        await run_phase2(df)
    else:
        logger.info(f"跳过 Phase 2")

    # Phase 3: 合并
    if start_phase <= 3:
        logger.info("\n>>> Phase 3: 合并 Phase 1 + Phase 2 结果")
        if not os.path.exists(PHASE2_OUTPUT):
            logger.error(f"Phase 2 输出文件不存在: {PHASE2_OUTPUT}，无法合并")
            return
        df = run_phase3()
    else:
        if not os.path.exists(MERGED_OUTPUT):
            logger.error(f"合并文件不存在: {MERGED_OUTPUT}，无法继续")
            return
        df = pd.read_excel(MERGED_OUTPUT)
        logger.info(f"跳过 Phase 2-3，加载已有合并结果: {MERGED_OUTPUT} ({len(df)} 条)")

    # Phase 4: followup_type
    logger.info("\n>>> Phase 4: 添加 followup_type")
    df = run_phase4(df)

    # Phase 5: 选择类型
    logger.info("\n>>> Phase 5: 添加 选择类型")
    df = run_phase5(df)

    logger.info(f"\n{'='*60}")
    logger.info(f"全流水线完成！最终文件: {FINAL_OUTPUT}")
    logger.info(f"{'='*60}")


def main():
    parser = argparse.ArgumentParser(description='全自动工具参考文档构建流水线')
    parser.add_argument('--phase', type=int, default=1,
                        help='起始阶段 (1-5)，默认为1从头开始')
    args = parser.parse_args()
    asyncio.run(main_async(start_phase=args.phase))


if __name__ == "__main__":
    main()