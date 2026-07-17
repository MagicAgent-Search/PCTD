import argparse
import os
import json
import pandas as pd
from datasets import Dataset


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.loads(f.read())


def gen_data(infile, outdir, out_name='train', data_source="oursBench"):
    """从JSON文件读取数据，生成RL训练所需的parquet格式文件"""
    data = read_json(infile)
    print(f"总的数据量={len(data)}")

    os.makedirs(outdir, exist_ok=True)

    # 原始 JSON 保存到 outdir
    raw_json_path = os.path.join(outdir, f"{out_name}.json")
    with open(raw_json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"原始数据已保存到: {raw_json_path}")

    records = []
    for idx, item in enumerate(data):
        messages = item["messages"]

        # 只保留 role=user 和 role=assistant 的消息，且截断到最后一个 user 为止
        filtered = [m for m in messages if m["role"] in ("user", "assistant")]
        last_user_indices = [i for i, m in enumerate(filtered) if m["role"] == "user"]
        if last_user_indices:
            last_user_idx = last_user_indices[-1]
            user_messages = filtered[:last_user_idx + 1]
            query = filtered[last_user_idx]["content"]
            history = filtered[:last_user_idx]
        else:
            user_messages = filtered
            query = ""
            history = filtered

        records.append({
            "query": query,
            "user_messages": user_messages,
            "history": history,
            "gt": item.get("gt-plan", ""),
            "tool": item.get("gt-tools", ""),
            "recall_query": item.get("recall_query", query),
        })

    df = pd.DataFrame(records)

    # 选择最终列
    df_filtered = df[["query", "user_messages", "history", "tool", "gt"]]
    print(f"处理后数据样例:\n{df_filtered.head()}")

    # 转为 HuggingFace Dataset
    grpo_dataset = Dataset.from_pandas(df_filtered)

    # Map 到 verl/GRPO 所需格式
    def make_map_fn(split):
        def process_fn(example, idx):
            return {
                "data_source": data_source,
                "prompt": example["user_messages"],
                "reward_model": {
                    "style": "text",
                    "ground_truth": example["gt"] if "gt" in example else "",
                },
                "extra_info": {
                    "split": split,
                    "index": idx,
                    "question": example["query"],
                    "tool": example["tool"],
                    "history": example.get("history", None),
                    "recall_query": example.get("recall_query", ""),
                }
            }
        return process_fn

    train_cols_to_remove = df_filtered.columns.tolist()
    grpo_dataset = grpo_dataset.map(
        make_map_fn("train"),
        with_indices=True,
        remove_columns=train_cols_to_remove,
    )

    # 保存 parquet
    parquet_name = f"{out_name}.parquet"
    output_file = os.path.join(outdir, parquet_name)
    grpo_dataset.to_parquet(output_file)
    print(f"保存parquet文件到: {output_file}")


if __name__ == "__main__":
    task = "OursBench"
    version = "reward_model_v1"
    gen_data(
        infile=r'',
        outdir=f'rl-model/data/origin_data/{task}/{version}',
        out_name='train',
        data_source=task,
    )
