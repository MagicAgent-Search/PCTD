import numpy as np
from datasets import Dataset
import pprint
from transformers import AutoTokenizer

PARQUET_PATH = "/opt/nas/p/decision/docker-env/tl/task_decomposition_exp/rl-model/data/origin_data/OursBench/tool_recall_v1/train.parquet"
MODEL_PATH = "/opt/nas/p/decision/docker-env/agent_data/open_model/Qwen_Qwen25-7B-Instruct"

def main():
    dataset = Dataset.from_parquet(PARQUET_PATH)

    # Tokenizer在这里可能不是必需的，因为我们只关注数据结构，但如果需要进行token统计可以保留
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        trust_remote_code=True,
        use_fast=False,
    )

    pp = pprint.PrettyPrinter(
        indent=2,
        width=120,
        depth=None,
        compact=False,
    )

    

    print("=== 所有 'history' 不为空的样本 ===")
    history_count = 0
    token_length = []
    for i, current_row in enumerate(dataset): # 遍历整个数据集
        # 检查 extra_info 中是否存在 'history' 键，并且其值不为空字符串
        if "extra_info" in current_row and \
           "history" in current_row["extra_info"] and \
           current_row["extra_info"]["history"] != None and \
           len(current_row["extra_info"]["history"]) > 0: # 确保 history 字段存在且不为空列表
            
            history_count += 1
            print(f"\n--- 样本 (history不为空) {history_count} (原始索引: {i}) ---")
            pp.pprint(current_row)

            # 如果需要，可以在这里为每个带历史的样本计算 token
            system_text = current_row["prompt"][0]["content"]
            user_text = current_row["prompt"][1]["content"]
            text = system_text + user_text  
            token_length1 = len(tokenizer.encode(text, add_special_tokens=False))
            token_length.append(token_length1)

    print(f'平均token长度:{sum(token_length) / len(token_length)}')
    print(f'最长token长度:{max(token_length)}')
    print(f'中位数token长度:{np.percentile(token_length, 50)}')
    print(f'90位数token长度:{np.percentile(token_length, 90)}')
    print(f'95位数token长度:{np.percentile(token_length, 95)}')
    print(f'99位数token长度:{np.percentile(token_length, 99)}')
    if history_count == 0:
        print("数据集中没有找到 'history' 不为空的样本。")
    else:
        print(f"\n总共找到 {history_count} 个 'history' 不为空的样本。")

    # === 新增：输出总样本数量 ===
    total_samples = dataset.num_rows
    print(f"数据集总样本数量: {total_samples} 个\n")
    # ==========================

    print("\n=== Schema ===")
    print(dataset.features)

if __name__ == "__main__":
    main()
