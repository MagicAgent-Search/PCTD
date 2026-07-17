import json
import os
import random
import pandas as pd
from typing import Dict, List, Tuple
from constants import (
    STATUS_SUCCESS, STATUS_EXECUTING, STATUS_FAILED,
    STATUS_ASK_DETAIL, STATUS_SELECT, STATUS_SILENT,
    STATUS_CANCEL, STATUS_REVOKE, STATUS_RETRY,
    STATUS_SUPPLEMENT_DETAIL
)
from data_loader import (
    load_json_file,
    get_sampled_structure_features,
    get_sampled_linguistic_features
)

base_dir = os.path.dirname(os.path.abspath(__file__))
EXCEL_FILE_PATH = os.path.join(base_dir, "data", "tool_reference.xlsx")
EXCEL_FILE_WITH_FOLLOWUP = os.path.join(base_dir, "data", "tool_reference_with_followup.xlsx")


def load_tool_reasons(excel_path: str = EXCEL_FILE_PATH) -> Dict[str, Dict[str, str]]:
    """
    加载工具的 reasons 映射

    Args:
        excel_path: Excel 文件路径

    Returns:
        字典: {tool_name: {status: reason, ...}, ...}
    """
    try:
        df = pd.read_excel(excel_path)
        result = {}
        for _, row in df.iterrows():
            tool_name = str(row.get("tool_name", "")).strip()
            reasons_str = row.get("reasons", "")
            if pd.notna(reasons_str) and reasons_str:
                try:
                    reasons_dict = json.loads(str(reasons_str))
                    result[tool_name] = reasons_dict
                except json.JSONDecodeError:
                    pass
        return result
    except Exception as e:
        print(f"加载工具 reasons 失败: {e}")
        return {}


def get_reason_for_status(tool_name: str, status: str, tool_reasons_cache: Dict[str, Dict[str, str]] = None) -> str:
    """
    获取工具在特定状态下的 reason

    Args:
        tool_name: 工具名称
        status: 状态
        tool_reasons_cache: 工具 reasons 缓存（可选）

    Returns:
        reason 字符串，如果不存在则返回空字符串
    """
    if tool_reasons_cache is None:
        tool_reasons_cache = load_tool_reasons()

    tool_name = str(tool_name).strip()
    reasons = tool_reasons_cache.get(tool_name, {})
    return reasons.get(status, "")

def load_followup_types(excel_path: str = EXCEL_FILE_WITH_FOLLOWUP) -> Dict[str, str]:
    """
    加载工具的追问类型映射

    Args:
        excel_path: Excel 文件路径

    Returns:
        字典: {tool_name: followup_type}
    """
    try:
        df = pd.read_excel(excel_path)
        result = {}
        for _, row in df.iterrows():
            tool_name = str(row.get("tool_name", "")).strip().replace('\n', '')
            followup_type = row.get("followup_type", "")
            if pd.notna(followup_type) and followup_type:
                result[tool_name] = str(followup_type)
        return result
    except Exception as e:
        print(f"加载追问类型失败: {e}")
        return {}


def get_followup_type(tool_name: str, followup_cache: Dict[str, str] = None) -> str:
    """
    获取工具的追问类型

    Args:
        tool_name: 工具名称
        followup_cache: 追问类型缓存（可选）

    Returns:
        追问类型字符串，如果不存在则返回空字符串
    """
    if followup_cache is None:
        followup_cache = load_followup_types()

    tool_name = str(tool_name).strip().replace('\n', '')
    return followup_cache.get(tool_name, "")


def build_rule_injection_prompt(
    task_type: str = None,
    enable_generalization: bool = True,
    available_tools: list = None
) -> str:
    """构建规则注入 Prompt"""
    rules = []

    # 工具数量
    tool_count = len(available_tools) if available_tools else 0

    # 基础规则
    rules.append("1. **严格遵循顺序**：你必须严格按照上述列表中工具的排列顺序来组织你的语言逻辑。即先表达第一个工具对应的需求，接着表达第二个，以此类推，确保话语中需求的先后顺序与列表完全一一对应。")
    rules.append("2. **三列强制绑定生成需求（最高优先级约束）**：每个工具的需求必须同时基于以下三列，缺一条即不合格：\n    - **动作来源（actions）**：需求的动作（做什么）必须来自该工具的 actions 列中定义的可用操作，不得自行编造 actions 中没有的动作\n    - **边界来源（description）**：需求的触发场景必须完全落在 description 列描述的适用范围之内，description 中未提及的使用方式或附加条件一律不得采用\n    - **对象来源（objects）**：需求的操作对象（对谁/什么操作）必须来自该工具的 objects 列中定义的槽位范围，不得超出 objects 列定义的对象\n    - **特别提醒——跳转类工具**：若 description 明确说明\"本工具仅负责页面跳转/打开设置页面/跳转到XX界面\"，则 actions 就是页面跳转而非执行具体操作。此时 query 的动作必须是\"打开\"\"跳转到\"\"进入\"等导航类表达，**绝对不能**写成执行校准、调整、修改等实际操作动词\n    - **负例1**：若 description 写\"当用户询问XX报道时使用\"，则不能生成\"查屏幕上那篇文章提到的XX报道\"——多出了\"屏幕上\"\"那篇文章\"等 description/actions/objects 均未覆盖的额外场景\n    - **负例2**：工具 `toAdjustRemainingMobileDataActivity` 的 description 写明\"仅负责跳转到流量校准界面，不直接执行流量校准操作\"，则 query 应为\"帮我打开流量校准页面\"或\"跳转到流量校准设置\"，**不能**写成\"帮我校准流量\"或\"校准本月流量\"")

    # 强化一工具一需求约束
    if tool_count > 0:
        rules.append(f"3. **一工具一需求（强制约束）**：【严格】当前有{tool_count}个工具，你的话语必须正好包含{tool_count}个需求！每个工具对应且仅对应一个需求。禁止为一个工具生成多个需求（指只能有一个指令）。当一个工具被触发时：只能生成 一个 action + object 组合 的需求。")
    else:
        rules.append("3. **一工具一需求（强制约束）**：【严格】每个工具对应且仅对应一个需求！禁止为一个工具生成多个需求。当一个工具被触发时：只能生成 一个 action + object 组合 的需求。")

    rules.append("4. **拒绝长句堆砌**：不要把所有需求生硬地揉在一个超长的句子里。请用符合人类日常说话习惯的方式，可以说两三句连贯的话。")
    rules.append("5. **工具词汇自然化规则**：当根据工具 description 生成用户需求时：不要直接复用 description、actions、objects 中的官方词汇。应转换为 日常口语表达。")

    # Skill 类型工具的特殊场景引导
    skill_tools = [t for t in available_tools if t.get("type", "") == "skill"] if available_tools else []
    if skill_tools:
        skill_rules = """6. **Skill 类工具的场景化表达**：以下工具类型为 skill（综合能力/技能），生成需求时：
    - 将 skill 能力融入具体生活场景，用自然口语表达需求
    - 如果需要在话术中用到类似"用XXXskill干什么"的表达，XXX 必须是完整的 skill 名称（即必须带 _skill 后缀），不能省略 skill 这个单词
    - 绝对禁止在话语中直接说出非 skill 类型的英文工具名"""
        rules.append(skill_rules)

        # 反馈/纠错类 skill 特别说明：用户纠正模型的错误，不是模型自我学习
        correction_keywords = ["improvement", "feedback", "correction", "feedback", "纠错", "纠正"]
        has_correction_skill = any(
            any(kw in t.get("tool_name", "").lower() for kw in correction_keywords)
            for t in skill_tools
        )
        if has_correction_skill:
            rules.append("""7. **反馈/纠错类 skill 特别说明**：self-improvement / 纠错 / 反馈类 skill 的语义是**用户对助手已有回答的指错与修正**（如"你说错了，应该是XX""不对，重新来""刚才那个结果不对，换个方式"），**不是**助手自己去记录错误、学习并持续改进。生成的 query 必须体现用户在纠正助手的行为或结果，不得出现"记录""学习""持续改进"等助手侧的自我提升表达。""")


    # 添加工具使用示例
    if available_tools:
        tool_examples = []
        for tool in available_tools[:3]:
            tool_name = tool.get("tool_name", "")
            description = tool.get("description", "")
            actions = tool.get("actions", [])
            objects = tool.get("objects", [])

            # 构建示例
            example_parts = []
            if description:
                example_parts.append(f"描述: {description[:50]}...")
            if actions:
                action_str = actions[0] if isinstance(actions, list) and actions else actions
                example_parts.append(f"操作: {action_str}")
            if objects:
                obj_str = objects[0] if isinstance(objects, list) and objects else objects
                example_parts.append(f"对象: {obj_str}")

            if example_parts:
                tool_examples.append(f"   - {tool_name}: {' | '.join(example_parts)}")

    return "\n".join(rules)


def first_query_prompt(
    first_available_tools: list,
    task_result: list = None,
    task_type: str = None,
    enable_rule_injection: bool = True,
    enable_tool_generalization: bool = True,
    enable_decomposition: bool = False,  # 已废弃，任务分解通过 task_splitter.py 单独完成
) -> str:
    """
    生成首轮用户指令的 Prompt

    Args:
        first_available_tools: 可用工具列表
        task_result: 任务状态列表（与工具列表一一对应）
        task_type: 任务类型
        enable_rule_injection: 是否启用规则注入
        enable_tool_generalization: 是否启用工具泛化
        enable_decomposition: 是否启用任务分解

    Returns:
        Prompt 字符串
    """
    # 加载工具 reasons
    tool_reasons = load_tool_reasons()

    # 格式化工具信息（保留原始description、actions、objects）
    if enable_tool_generalization:
        tools_with_formatted_info = []
        for tool in first_available_tools:
            tool_copy = tool.copy()
            tools_with_formatted_info.append(tool_copy)
        avail_tools_str = json.dumps(tools_with_formatted_info, ensure_ascii=False, indent=2)
    else:
        avail_tools_str = json.dumps(first_available_tools, ensure_ascii=False, indent=2)

    # 加载追问类型
    followup_types = load_followup_types()

    # 构建状态场景参考（针对追问细节和选择状态）
    status_scene_guidance = ""
    if task_result:
        guidance_parts = []
        for tool, status in zip(first_available_tools, task_result):
            tool_name = tool.get("tool_name", "")
            if status in (STATUS_ASK_DETAIL, STATUS_SELECT):
                reason = get_reason_for_status(tool_name, status, tool_reasons)
                if reason:
                    guidance_parts.append(f"- 工具【{tool_name}】状态【{status}】场景参考：{reason}")
        if guidance_parts:
            status_scene_guidance = f"""
【状态场景参考（追问细节/选择）】
以下是追问细节和选择状态的助手状态可能的场景描述，请参考这些场景生成符合用户需求的表达：
**注意**：这些状态为助手的状态，不是用户的状态，请不要将这些状态用作用户的状态。

{chr(10).join(guidance_parts)}
"""

    # 构建追问类型指导（用于追问细节状态）
    followup_guidance = ""
    if task_result:
        ask_detail_tools = []
        for tool, status in zip(first_available_tools, task_result):
            if status == STATUS_ASK_DETAIL:
                tool_name = tool.get("tool_name", "")
                followup_type = get_followup_type(tool_name, followup_types)
                if followup_type:
                    ask_detail_tools.append(f"- 工具【{tool_name}】追问方向：{followup_type}")

        if ask_detail_tools:
            followup_guidance = f"""
【追问类型特别指导】
当状态为"追问细节"时，你需要故意缺失一个关键信息，以下是各工具的追问方向参考：
{chr(10).join(ask_detail_tools)}

**追问方向指导规则**：
- 追问方向指明了助手会追问的参数类型，你需要**故意缺失其中一个参数**
- 选择追问方向中的一个维度，在表达时自然省略该信息
- 示例：
  * 追问方向"应用名称" → 表达"帮我打开"（省略具体应用名）
  * 追问方向"提醒时间, 提醒标题" → 表达"提醒我一下"（省略时间和事件）
  * 追问方向"联系人或电话号码, 短信内容" → 表达"发条短信"（省略接收者和内容）
"""

    # 规则注入
    if enable_rule_injection:
        rules_section = build_rule_injection_prompt(
            task_type=task_type,
            enable_generalization=enable_tool_generalization,
            available_tools=first_available_tools
        )
    else:
        rules_section = """1. **严格遵循顺序**：你必须严格按照上述列表中工具的排列顺序来组织你的语言逻辑。
2. **三列强制绑定生成需求**：每个需求的动作必须来自 actions 列，场景必须在 description 列边界内，操作对象必须来自 objects 列。description/actions/objects 未覆盖的额外场景一律不得出现。**特别提醒——跳转类工具**：若 description 写明"仅负责页面跳转/不直接执行XX操作"，则 query 动作必须是"打开""跳转到""进入"等导航类表达，绝不能写成执行校准、调整等实际操作动词。例如工具写明"仅负责跳转到流量校准界面，不直接执行流量校准操作"，则 query 应为"帮我打开流量校准页面"，不能写成"帮我校准流量"。
3. **绝对禁止露馅**：绝对不能在话语中直接说出任何工具的英文名称、字段名或生硬的官方描述。
4. **禁止咨询式表达**：不得出现"需要哪些参数""怎么设置""你看看怎么弄"等向助手询问的句式。
5. **需求唯一性**：每个工具只能生成一个需求或指令，不得重复或合并。
6. **简练指令风（核心要求）**：表达必须口语化、简短、直接，只保留动作和目标，避免完整书面句。
7. **禁止背景说明**：不要添加原因、背景、解释或客套表达。
8. **禁止使用分号**：你的话语中绝对不能使用分号（；或;）来分隔多个需求。请使用自然的连接词（如"然后"、"顺便"、"还有"、"再帮我"等）或逗号来连接多个任务。
9. **唯一输出**：请直接输出你（人类用户）要对AI助手说的那段话！绝对不要包含任何多余的解释、分析、开场白，也绝对不要输出句式名称或格式标签！
10.**直接指令**：请直接生成用户的指令，不要出现任何引导词、标签、格式、句式、口语习惯等。
11.**优先使用最短表达方式**：只保留完成指令所必需的信息，避免完整书面句式。
12.**时间只能使用一种表达方式**：1.相对时间（例如：后天、明天、下周五等） 2.绝对时间（例如：2022年1月1日、2022年1月1日12点）

"""

    prompt = f"""现在正在进行图灵测试，你的角色是【真实的人类手机用户】，正在对着你的AI语音助手下达指令。

以下是AI助手具备的工具列表（仅供你参考，你必须暗中触发它们）：
`available_tools`:
{avail_tools_str}

请你构思一段自然的人类语音指令，严格遵守以下规则：
{rules_section}

{status_scene_guidance}
{followup_guidance}
【语言风格与句式要求】
为了让你的话语更像真实人类，请**无痕地**将以下句式特征和口语习惯融合到你的指令中。
（警告：你只需要在说话时使用这些风格，**绝对不要**在输出中写出这些句式或特征的名称、标签！）
重要规则：
1. 在整段话中，**只允许有一个需求使用下面的口语特征**。
2. 其余需求必须使用**正常、完整、清晰的表达方式**，不要再使用该特征。
3. 不要刻意解释或提示自己在使用某种表达方式。

- 参考口语特征：
{get_sampled_linguistic_features(1)}

"""
    return prompt


def first_assistant_prompt(first_query: str, first_available_tools: list, first_task: list) -> str:
    """生成首轮 AI 助手回复的 Prompt"""
    # 加载追问类型
    followup_types = load_followup_types()

    tool_status_pairs = []
    for tool, status in zip(first_available_tools, first_task):
        tool_name = tool.get("tool_name", "未知工具")
        tool_desc = tool.get("description", "无描述")
        tool_status_pairs.append(f"- 调用的工具功能：{tool_desc} (内部代号:{tool_name}) \n  对应的执行状态：【{status}】")

        # 如果是追问细节状态，添加追问类型提示
        if status in (STATUS_ASK_DETAIL, STATUS_SUPPLEMENT_DETAIL):
            followup_type = get_followup_type(tool_name, followup_types)
            if followup_type:
                tool_status_pairs[-1] += f"\n  追问参考方向：【{followup_type}】"

    pairs_str = "\n".join(tool_status_pairs)

    # 构建追问类型指导
    followup_guidance = ""
    has_ask_detail = any(s in (STATUS_ASK_DETAIL, STATUS_SUPPLEMENT_DETAIL) for s in first_task)
    if has_ask_detail:
        followup_guidance = """
【追问细节特别指导】
当状态为"追问细节"或"补充细节"时：
- 你必须根据"追问参考方向"中指定的方向，向用户提出具体的追问
- 追问方向可能包含多个维度（如"提醒时间, 提醒标题, 重复规则"），你需要选择其中一个或多个进行追问
- 追问必须自然口语化，不能生硬地列举参数
- 示例：
  * 追问方向"应用名称" → "您想打开哪个应用呢？"
  * 追问方向"提醒时间, 提醒标题" → "好的，提醒您什么事？什么时候提醒呢？"
  * 追问方向"联系人或电话号码, 短信内容" → "请问发送给谁？发送什么内容呢？"
"""

    prompt = f"""现在正在进行图灵测试，你的角色是【智能手机的AI语音助手】。你需要根据人类用户的指令以及系统后台的执行结果，向用户进行自然、贴心的语音播报回复。

【用户的任务指示】
"{first_query}"

【后台任务执行情况】
针对用户的指令，系统按顺序调用了以下工具，并返回了对应的执行状态（工具与状态一一对应）：
{pairs_str}
{followup_guidance}
【回复生成严格规则】
1. **严格遵循状态逻辑**：你必须在回复中准确体现出每一个工具对应的"执行状态"：
   - 若状态为"执行成功"/"正在执行"：请用服务性的口吻告诉用户该任务已经办妥或正在处理。
   - 若状态为"追问细节"/"补充细节"：你必须结合该工具的功能和追问参考方向，向用户提出一个具体的疑问以获取缺失信息。
   - 若状态为"执行失败"：请委婉地表达歉意并说明该项任务暂时无法完成，并提示用户是否需要重试。
   - 若状态为"选择"：请结合场景，虚构并提供2-3个合理的选项供用户挑选。
   - 若状态为"取消执行"/"撤销执行"：请确认并告知用户该任务已停止或取消。
   - 若状态为"重新执行"：请告知用户正在重新尝试该任务。
   - 若状态为"静默"：【最高级别警告】在你的认知中，用户根本没有提出过这个需求！你必须直接跳过它，不仅绝对不能出现任何与该任务相关的字眼，还**严禁**生成任何暗示性、总结性或安抚性的废话。直接自然地回复其他状态的任务即可，做到真正的"完全无视"，就当这个需求从未存在过！
2. **自然连贯，拒绝生硬汇报**：将多个任务的反馈自然地融合在一段或几段连贯的口语化回复中。不要像机器人一样逐条汇报。
3. **绝对禁止露馅**：绝对不能在回复中说出工具的英文名称、代码字段，也绝对不能直接说出"执行状态是追问细节"这种后台术语。必须完全转化为拟人化的服务话语。
4. **唯一输出**：请直接输出你（AI助手）要对用户说的话，不要包含任何多余的解释、分析或开场白。
"""
    return prompt


def next_query_prompt(context: str, next_available_tools: list, next_instruction_states: list, history_query: str,
                      history_answer: str) -> str:
    """
    生成次轮用户指令的 Prompt

    Args:
        context: 上下文类型（继承/切域）
        next_available_tools: 可用工具列表
        next_instruction_states: 任务指示状态列表
        history_query: 上一轮用户指令
        history_answer: 上一轮AI回复

    Returns:
        Prompt 字符串
    """
    # 加载工具 reasons
    tool_reasons = load_tool_reasons()

    next_tools_names = [t["tool_name"] for t in next_available_tools]
    tools_names_str = json.dumps(next_tools_names, ensure_ascii=False)

    # 格式化工具信息（保留原始description、actions、objects）
    tools_with_formatted_info = []
    for tool in next_available_tools:
        tool_copy = tool.copy()
        tools_with_formatted_info.append(tool_copy)
    avail_tools_str = json.dumps(tools_with_formatted_info, ensure_ascii=False, indent=2)

    task_results_str = json.dumps(next_instruction_states, ensure_ascii=False)

    # 构建状态场景参考（针对追问细节和选择状态）
    status_scene_guidance = ""
    if next_instruction_states:
        guidance_parts = []
        for tool, status in zip(next_available_tools, next_instruction_states):
            tool_name = tool.get("tool_name", "")
            if status in (STATUS_ASK_DETAIL, STATUS_SELECT):
                reason = get_reason_for_status(tool_name, status, tool_reasons)
                if reason:
                    guidance_parts.append(f"- 工具【{tool_name}】状态【{status}】场景参考：{reason}")
        if guidance_parts:
            status_scene_guidance = f"""
【状态场景参考（追问细节/选择）】
以下是追问细节和选择状态的助手状态可能的场景描述，请参考这些场景生成符合用户需求的表达：
**注意**：这些状态为助手的状态，不是用户的状态，请不要将这些状态用作用户的状态。

{chr(10).join(guidance_parts)}
"""

    # 加载追问类型，用于用户回答追问时的参考
    followup_types = load_followup_types()

    # 构建追问回答指导
    followup_answer_guidance = ""
    if context != "切域" and next_instruction_states:
        # 检查是否有补充细节状态（用户需要回答追问）
        supplement_tools = []
        for tool, status in zip(next_available_tools, next_instruction_states):
            if status == STATUS_SUPPLEMENT_DETAIL:
                tool_name = tool.get("tool_name", "")
                followup_type = get_followup_type(tool_name, followup_types)
                if followup_type:
                    supplement_tools.append(f"工具【{tool_name}】追问方向：{followup_type}")

        if supplement_tools:
            followup_answer_guidance = f"""
【回答追问特别指导】
历史对话中AI助手进行了追问，你需要在本次回复中补充缺失的信息：
{chr(10).join([f"- {t}" for t in supplement_tools])}

回答追问的要点：
- 根据追问方向，提供具体、真实的信息
- 信息要自然口语化，不要生硬地回答"参数是XXX"
- 示例：
  * 追问方向"应用名称" → 回答"打开微信"
  * 追问方向"提醒时间, 提醒标题" → 回答"提醒我开会，下午3点"
  * 追问方向"联系人或电话号码, 短信内容" → 回答"发给张三，内容是明天见"
"""

    if context == "切域":
        history_section = "【当前场景：全新对话】\n你开启了全新的话题，不需要理会之前的任何对话。"
        task_requirement = '- 自然地提出需求，使得AI助手接下来必须使用下方列表中的工具来帮你办事，并符合对应的"任务指示状态"。'
        task_results_str = None
    else:
        history_section = f"""【历史对话记录】
    用户(query)：{history_query}
    AI助手(answer)：{history_answer}"""
        task_requirement = """- 结合历史对话，回答AI助手的追问或选择。
       - 并在同一段话中自然地提出需求，使得AI助手接下来必须使用下方列表中的工具来帮你办事，并符合对应的"任务指示状态"。"""

    # 计算工具数量（排除静默状态）
    tool_count = len(next_available_tools)

    prompt = f"""现在正在进行图灵测试，你的角色是【真实的人类手机用户】，正在对AI语音助手下达指令。

    【角色约束】
    - 你必须以**人类用户口吻**说话，绝对不能使用AI助手语气。
    - 你的输出必须是一句**真实用户会说的话**。

    {history_section}
    {followup_answer_guidance}
    【核心任务】
    你的这段话必须同时满足：
    1. {task_requirement}
    2. **三列强制绑定生成需求（最高优先级约束）**：每个需求必须同时基于：actions（动作来源）、description（边界来源）、objects（对象来源）。actions 中没有的动作不得编造，description 未覆盖的额外场景不得添加，objects 之外的操作对象不得使用。**特别提醒——跳转类工具**：若 description 写明"仅负责页面跳转/不直接执行XX操作"，则 query 动作必须是"打开""跳转到""进入"等导航类表达，绝不能写成执行校准、调整等实际操作动词。**负例1**：description 说"查询XX报道"就不能生成"查屏幕上那篇文章提到的XX报道"。**负例2**：工具写明"仅负责跳转到流量校准界面，不直接执行流量校准操作"，query 应为"帮我打开流量校准页面"，不能写成"帮我校准流量"。
    3. **严格顺序规则**：按照下方工具列表顺序表达需求。
    4. **静默规则（最高优先级）**：
    - 若状态为"静默"，必须**完全跳过该工具**。
    - 不生成任何相关词语、暗示或总结，就当该需求从未存在。
    5. **工具词汇自然化规则**：当根据工具 description 生成用户需求时：不要直接复用 description、actions、objects 中的官方词汇。应转换为 日常口语表达。"""

    # Skill 类型工具的场景化表达（次轮也适用）
    skill_tools = [t for t in next_available_tools if t.get("type", "") == "skill"]
    if skill_tools:
        prompt += """
    6. **Skill 类工具的场景化表达**：以下工具为 skill（综合能力），将 skill 融入具体生活场景用自然口语表达。如果话术涉及"用XXXskill干什么"，XXX 必须带 _skill 后缀的完整 skill 名称。非 skill 类型英文工具名禁止出现。"""

        # 反馈/纠错类 skill 特别说明
        correction_keywords = ["improvement", "feedback", "correction", "feedback", "纠错", "纠正"]
        has_correction_skill = any(
            any(kw in t.get("tool_name", "").lower() for kw in correction_keywords)
            for t in skill_tools
        )
        if has_correction_skill:
            prompt += """
    7. **反馈/纠错类 skill 特别说明**：self-improvement / 纠错 / 反馈类 skill 的语义是**用户对助手已有回答的指错与修正**（如"你说错了""不对重新来""刚才结果不对换个方式"），**不是**助手自我记录学习。query 必须体现用户纠正助手，不得出现"记录""学习""持续改进"等助手侧表达。"""


    prompt += f"""

    【需求数量约束】
    当前共有 {tool_count} 个工具  
    你的话语必须包含 **{tool_count} 个需求**  
    规则：
    - **一工具只对应一个需求**：当一个工具被触发时：只能生成 一个 action + object 组合 的需求。
    - **禁止一个工具生成多个需求**
    - **禁止缺失需求**

    【语言表达规则】
    - **只表达当前需求**：不得复述、总结或评论历史任务或结果。
    - **历史任务完成规则**历史对话中的任务已经执行完成，本轮不需要继续或修改之前的任务。
    - **极简表达**：使用最短口语表达，只保留必要信息。
    - **禁止确认或解释**：不能出现"好的、明白、谢谢"等反馈。
    - **禁止咨询助手**：不能问如何操作或需要什么参数。
    - **选择表达规则**：如果是选择，只输出选项本身，不使用"我选/帮我选"等词。
    - **任务连接方式**：多个需求用逗号或自然连接词（然后、再、顺便）连接。
    - **禁止使用分号（；或 ;）**
    - **时间只能使用一种表达方式**：1.相对时间（例如：后天、明天、下周五等） 2.绝对时间（例如：2022年1月1日、2022年1月1日12点）
    - **若状态为"补充细节"：在历史任务的基础上补充更具体的执行信息。即使AI助手没有提出追问，也必须主动补充新的具体细节，不得重复历史中的原始指令。用户只能补充上一轮助手追问的信息。禁止根据工具新增任务。
    - **若状态为"重新执行"或"撤销执行"：必须使用简短口语句式，必须使用指代词，禁止出现完整任务对象，禁止出现完整参数。

    【规则优先级】
    当状态为 重新执行 / 撤销执行 时：
    表达规则 优先级最高。
    必须忽略：工具 description、actions、objects、参数表达要求，只需表达 重新尝试这个操作。

    【口语风格参考】
    为了让你的话语更像真实人类，请将以下口语特征自然地融入表达中。
    重要规则：
    1. 在整段话中，**只允许有一个需求使用下面的口语特征**。
    2. 其余需求必须使用**正常、完整、清晰的表达方式**，不要再使用该特征。
    3. 不要刻意解释或提示自己在使用某种表达方式。

    {get_sampled_linguistic_features(1)}

    【本轮需要触发的工具】
    工具名称：{tools_names_str}

    工具描述：
    {avail_tools_str}

    对应任务状态：
    {task_results_str}

    {status_scene_guidance}

    【状态转化逻辑（严格对应）】
    你必须将上述的"任务指示状态"转化为人类自然的话语表达。请严格遵循以下对应关系：
    - 若状态为"补充细节"：请结合历史对话中AI的追问，直接提供缺失的具体信息。
    - 若状态为"选择"：请结合历史对话中AI给出的选项，自然地做出你的选择。
    - 若状态为"取消执行"：请明确表达不需要做某事了或取消之前的指令。
    - 若状态为"重新执行"：请要求助手再次尝试刚才未完成的操作，优先使用口语化表达，可以使用指代词（那个、这个、它、刚才那个），尽量不要完整复述任务对象。
    - 若状态为"静默"：【最高级别警告】在你的认知中，用户根本没有提出过这个需求！你必须直接跳过它，不仅绝对不能出现任何与该任务相关的字眼，还**严禁**生成任何暗示性、总结性或安抚性的废话。直接自然地回复其他状态的任务即可，做到真正的"完全无视"，就当这个需求从未存在过！
    - 若状态为"撤销执行"：请明确表达对上一轮该工具动作的【相反操作】（如之前是打开，现在就是关闭），且尽量使用指代词（它、这个、那个）来代替工具名称，显得更口语化。

    【最终输出规则】
    - **只输出用户说的一句话**
    - **不能包含解释、标签、分析或格式说明**
    """

    return prompt


def next_assistant_prompt(next_query: str, next_available_tools: list, next_task: list) -> str:
    """生成次轮 AI 助手回复的 Prompt"""
    # 加载追问类型
    followup_types = load_followup_types()

    tool_status_pairs = []
    for tool, status in zip(next_available_tools, next_task):
        tool_name = tool.get("tool_name", "未知工具")
        tool_desc = tool.get("description", "无描述")
        tool_status_pairs.append(f"- 调用的工具功能：{tool_desc} (内部代号:{tool_name}) \n  对应的执行状态：【{status}】")

        # 如果是追问细节状态，添加追问类型提示
        if status in (STATUS_ASK_DETAIL, STATUS_SUPPLEMENT_DETAIL):
            followup_type = get_followup_type(tool_name, followup_types)
            if followup_type:
                tool_status_pairs[-1] += f"\n  追问参考方向：【{followup_type}】"

    pairs_str = "\n".join(tool_status_pairs)

    # 构建追问类型指导
    followup_guidance = ""
    has_ask_detail = any(s in (STATUS_ASK_DETAIL, STATUS_SUPPLEMENT_DETAIL) for s in next_task)
    if has_ask_detail:
        followup_guidance = """
【追问细节特别指导】
当状态为"追问细节"或"补充细节"时：
- 你必须根据"追问参考方向"中指定的方向，向用户提出具体的追问
- 追问方向可能包含多个维度（如"提醒时间, 提醒标题, 重复规则"），你需要选择其中一个或多个进行追问
- 追问必须自然口语化，不能生硬地列举参数
- 示例：
  * 追问方向"应用名称" → "您想打开哪个应用呢？"
  * 追问方向"提醒时间, 提醒标题" → "好的，提醒您什么事？什么时候提醒呢？"
  * 追问方向"联系人或电话号码, 短信内容" → "请问发送给谁？发送什么内容呢？"
"""

    prompt = f"""现在正在进行图灵测试，你的角色是【智能手机的AI语音助手】。你需要根据人类用户的指令以及系统后台的执行结果，向用户进行自然、贴心的语音播报回复。

【用户的任务指示】
"{next_query}"

【后台任务执行情况】
针对用户的指令，系统按顺序调用了以下工具，并返回了对应的执行状态（工具与状态一一对应）：
{pairs_str}
{followup_guidance}
【回复生成严格规则】
1. **严格遵循状态逻辑**：你必须在回复中准确体现出每一个工具对应的"执行状态"：
  - 若状态为"执行成功"/"正在执行"：请用服务性的口吻告诉用户该任务已经办妥或正在处理。
  - 若状态为"追问细节"/"补充细节"：你必须结合该工具的功能和追问参考方向，向用户提出一个具体的疑问以获取缺失信息。
  - 若状态为"执行失败"：请委婉地表达歉意并说明该项任务暂时无法完成，并提示用户是否需要重试。
  - 若状态为"选择"：请结合场景，虚构并提供2-3个合理的选项供用户挑选。
  - 若状态为"取消执行"/"撤销执行"：请确认并告知用户该任务已停止或取消。
  - 若状态为"重新执行"：请告知用户正在重新尝试该任务。
  - 若状态为"静默"：【最高级别警告】在你的认知中，用户根本没有提出过这个需求！你必须直接跳过它，不仅绝对不能出现任何与该任务相关的字眼，还**严禁**生成任何暗示性、总结性或安抚性的废话。直接自然地回复其他状态的任务即可，做到真正的"完全无视"，就当这个需求从未存在过！
2. **自然连贯，拒绝生硬汇报**：将多个任务的反馈自然地融合在一段或几段连贯的口语化回复中。不要像机器人一样逐条汇报。
3. **绝对禁止露馅**：绝对不能在回复中说出工具的英文名称、代码字段，也绝对不能直接说出"执行状态是追问细节"这种后台术语。必须完全转化为拟人化的服务话语。
4. **唯一输出**：请直接输出你（AI助手）要对用户说的话，不要包含任何多余的解释、分析或开场白。
"""
    return prompt
