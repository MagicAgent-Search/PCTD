import json
from typing import List, Dict

def build_rm_input(
    query: str,
    response: str,
    history: List[Dict] = None,
    system_prompt: str = "",
    max_assistant_count=100,
) -> str:
    """
    history: [
      {
        "query": "上一轮用户",
        "assistant": "上一轮 assistant 原始回复",
        # "best_response": "上一轮任务分解（仅训练/评估使用，可选，不参与 RM 输入）"
      },
      ...
    ]
    """
    history = history or []
    history_str_parts = []

    for turn in history:
        prev_query = turn.get("query", "").strip()
        prev_assistant = turn.get("assistant", "").strip()
        if not prev_query and not prev_assistant:
            continue

        # 这里不再加入 best_response 到文本里
        history_str_parts.append(
            f"用户：{prev_query}\n系统答复：{prev_assistant[:max_assistant_count]}\n"
        )

    if history_str_parts:
        history_str = "\n".join(history_str_parts)
        history_str = "【历史轮对话】\n" + history_str + "\n"
    else:
        history_str = ""
  
    text = f"【当前轮对话】\n用户：{query}\n【任务分解改写结果】\n{response}"
    full_input_text = system_prompt + history_str + text
    return full_input_text
    # history_str = ""
    # text = f"{query}\n任务分解:<|im_end|>\n{response}"
    # full_input_text = system_prompt + history_str + text
    # return full_input_text


