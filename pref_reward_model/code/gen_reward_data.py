
import json
from transformers import AutoTokenizer
import pandas as pd
import numpy as np
import os
from utils import build_rm_input
# 加载 Qwen tokenizer

tokenizer = AutoTokenizer.from_pretrained("/path/to/Qwen2.5-1.5B-Instruct", trust_remote_code=True)

def process_excel_to_tsv(excel_file_path, tsv_file_path , sheet_name=None):
    try:
        print(f"--- 开始处理Excel文件：{excel_file_path} ---")  # 新增
        if not os.path.exists(excel_file_path):
            print(f"错误：Excel文件 '{excel_file_path}' 不存在。")
            return

        data = pd.read_excel(excel_file_path, sheet_name=sheet_name)
        df_original = pd.DataFrame()
        max_dialog_id = 0
        for sheet_name, sheet_df in data.items():
            print(f"sheet_name={sheet_name}, 数据量={len(sheet_df)}")
            if sheet_df["dialog_id"].min() == 0:
                sheet_df["dialog_id"] = sheet_df["dialog_id"] + max_dialog_id + 1
            else:
                sheet_df["dialog_id"] = sheet_df["dialog_id"] + max_dialog_id
            df_original = pd.concat([df_original, sheet_df], ignore_index=True)
            max_dialog_id= max_dialog_id + sheet_df["dialog_id"].max()
        print(f"成功读取Excel文件 '{excel_file_path}'。数据行数：{len(df_original)}")  # 新增

        df_original['query'] = df_original['query'].astype(str)#.str.replace('<br>', ' ', regex=False).fillna('')
        df_original['assistant'] = df_original['assistant'].astype(str)#.str.replace('<br>', ' ', regex=False).fillna('')
        df_original['response_text'] = df_original['response_text'].astype(str)#.str.replace('<br>', ' ', regex=False).fillna('')
        df_original['是否有效数据'] = df_original['是否有效数据'].astype(str)

        df_original = df_original.sort_values(by=['dialog_id', 'round_id'])
        tsv_lines = []
        print("开始生成TSV行...")  # 新增
        token_length = []
        text_length = []
        for dialog_id, dialog_group_original in df_original.groupby('dialog_id'):
            conversation_turns_history = []
            for round_id_hist, round_group_hist in dialog_group_original.groupby('round_id'):
                conversation_turns_history.append({
                    'query': round_group_hist['query'].iloc[0],
                    'assistant': round_group_hist['assistant'].iloc[0]
                })


            for round_id, round_group in dialog_group_original.groupby('round_id'):
                if len(round_group) == 1:
                    continue
                # 历史对话
                if round_id > 0:
                    current_turns_history = conversation_turns_history[:round_id]
                else:
                    current_turns_history = []
                # 当前对话
                tsv_text_list = []
                for rank_id, rank_group in round_group.groupby("rank"):
                    query = rank_group.iloc[0]['query']
                    response = rank_group.iloc[0]['response_text']
                    text = build_rm_input(query, response, current_turns_history, system_prompt_text )
                    token_length1 = len(tokenizer.encode(text, add_special_tokens=False))
                    token_length.append(token_length1)
                    text_length.append(len(text))
                    if token_length1 <= max_token_length:
                        tsv_text_list.append(text)
                    else:
                        print(text)
                if len(tsv_text_list) < 2:
                    print("candidate过少:", dialog_id, round_id)
                    continue

                tsv_lines.append(json.dumps(tsv_text_list, ensure_ascii=False))


        print(f'平均文本长度:{sum(text_length) / len(text_length)}')
        print(f'平均token长度:{sum(token_length) / len(token_length)}')
        print(f'最长token长度:{max(token_length)}')
        print(f'中位数token长度:{np.percentile(token_length, 50)}')
        print(f'90位数token长度:{np.percentile(token_length, 90)}')
        print(f'95位数token长度:{np.percentile(token_length, 95)}')
        print(f'99位数token长度:{np.percentile(token_length, 99)}')
        print(f"TSV行生成完毕。总共生成 {len(tsv_lines)} 行。")  # 新增
        print(f"尝试写入TSV文件：'{tsv_file_path}'...")  # 新增
        with open(tsv_file_path, 'w', encoding='utf-8') as f:
            for line in tsv_lines:
                f.write(line + '\n')


    except Exception as e:
        print(f"处理文件时发生错误：{e}")  # 这个错误信息非常重要，请务必查看
        #如果想看到更详细的错误堆栈，可以取消注释下面这行
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    # system_prompt_text = """
    # 你是一个评估模型
    # 评分标准如下：
    #     完整性：必须包含原句中所有有效意图、实体和约束条件，不得遗漏，与原意图不符一律低分。
    #     准确性：分解的任务必须精准还原用户真实意图，语义无偏差或误解，缺少关键信息一律低分。
    #     指代消解：需将代词（如“它”、“那个”）替换为明确实体，确保改写结果独立可读，没有消去指代一律低分。
    #     表达规范：去除口语、语气词等冗余信息，输出简洁标准化的指令。
    #     上下文一致性：多轮对话需结合历史，正确处理信息继承、修正及逻辑冲突。
    # 特例情况：
    #     1. 对同一句话（逗号相隔的视为非同一句话）同工具、同对象中并列的定语，视为一个任务，不拆解为优选。
    #     2. 对于通信场景与问答场景，同一句话（逗号相隔的视为非同一句话）同工具、同对象中并列的宾语名词，视为一个任务，不拆为优选。
    #     3. 不要存在与任务分解改写无关的任何内容（如解释任务、回答用户问题），否则一律视为坏数据低分
    # 你需要根据用户当前对话并结合历史轮对话（若有），对任务分解改写结果评分。
    # """
    system_prompt_text = """
    你是一个任务分解与改写结果的评估模型。请根据用户当前对话（及历史对话），严格评估提供的任务分解改写结果，并输出评分。
    核心原则：<br> 为任务分割符，分隔的任务按顺序执行，评估侧重逻辑意图的正确分解、规范性和可执行性。
    一、评估标准：
    完整性 (Completeness)
        要求： 结果须包含原句所有有效用户意图、核心实体和约束条件，不得遗漏。需过滤口语、语气词等非任务性冗余信息。对隐含意图应合理推断并补充。
        扣分： 遗漏有效意图/实体/约束严重扣分；包含冗余信息轻微扣分。
        示例：
        用户: "用QQ浏览器搜索小米SU7价格，再新建一个标签页。" -> 正确: "用QQ浏览器搜索小米SU7价格<br>用QQ浏览器新建一个标签页" (完整保留意图)
        用户: "天气太热了吧，查下今天的天气温度。" -> 正确: "查下今天的天气温度" (过滤冗余)
        用户: "想看阿凡达了，打开B站。" -> 正确: "打开B站搜索阿凡达" (推断隐含意图)
    准确性 (Accuracy)
        要求： 结果须精准还原用户真实意图，语义无偏差或误解，且任务可执行。
        扣分： 语义偏差/误解或任务不可执行严重扣分。
        示例：
        用户: "正常的把后台的王者荣耀关了。" -> 正确: "关闭后台王者荣耀"
        错误: "打开后台王者荣耀" (语义错误，严重扣分)
    指代消解 (Coreference Resolution)
        要求： 所有代词（如“它”、“那个”）须替换为明确实体，确保独立可读。
        扣分： 未能正确消解指代中等扣分。
    表达规范 (Standardized Expression)
        要求： 去除口语、语气词等冗余，输出简洁标准指令。
        扣分： 存在非标准/冗余表达轻微扣分。
    上下文一致性 (Contextual Consistency)
        要求： 多轮对话需正确继承历史信息，处理修正及冲突。
        扣分： 未能正确处理上下文严重扣分。

    二、任务拆解规则（特例情况）：
    一句话内单一动作、多目标、同任务类型的合并执行：
        原则： 用户在同一句完整语义单元内表达单一逻辑意图（如“删除闹钟”），但用户query内有多"动作＋任务"对的，用<br>分隔。
        示例：
        用户: "删除八点和九点的闹钟" -> 正确: "删除八点的闹钟和九点的闹钟"
        用户: "给爸爸和妈妈分别发送我回家了的信息" -> 正确: "给爸爸和妈妈分别发送我回家了的信息"
        反例 (不是一句话需拆解): 用户: "删除八点的闹钟。再删除九点的闹钟。" -> 正确: "删除八点的闹钟<br>删除九点的闹钟"
    必须拆解的独立意图任务：
        原则： 即使在同一句完整语义单元内，若意图涉及：不同应用程序，用<br>分隔。
        示例：
        用户: "查看微信和支付宝的余额" -> 正确: "查看微信余额<br>查看支付宝余额" (跨应用)
        用户: "用QQ浏览器搜索小米SU7价格，再新建一个标签页" -> 正确: "用QQ浏览器搜索小米SU7价格<br>用QQ浏览器新建一个标签页" (同应用内不同操作)
    无关内容排除：
        评估结果中不得包含任何与评估本身无关的内容（如解释、回答用户问题）。此类内容将导致严重扣分。
    """
    # system_prompt_text = """你是一个评估模型,你需要根据用户当前对话并结合历史轮对话（若有），对任务分解改写结果评分。"""

    max_assistant_count = 100
    max_token_length = 1280

    input_excel_file = "/path/to/train.xlsx"
    task = "pref_reward_model_v1"
    version = "20260518_v1_1.5B"
    filename = "test"

    output_path = f"/path/to/pref_reward_model/data/origin_data/{task}/{version}"
    output_tsv_file = os.path.join(output_path, filename+".tsv")
    os.makedirs(output_path, exist_ok=True)
    process_excel_to_tsv(input_excel_file, output_tsv_file)

    print("\n--- 尝试读取生成的TSV文件前几行内容进行检查 ---")
    try:  # 再次用try-except包裹读取部分，确保即使读取失败也能给出提示
        with open(output_tsv_file, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= 20:
                    break
                print(line.strip())
    except FileNotFoundError:
        print(f"错误：未能找到文件 '{output_tsv_file}'。请检查文件是否成功创建以及路径是否正确。")
    except Exception as e:
        print(f"读取TSV文件时发生未知错误：{e}")

