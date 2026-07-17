
import os
from tqdm import tqdm
import pandas as pd
import numpy as np
import torch
from model import load_reward_model_for_inference

task = "reward_model_v1"
version = "20260506_v27_1.5B"
filename = "test"

test_tsv_file = f"/path/to/pref_reward_model/data/origin_data/{task}/{version}/{filename}.tsv"

# lora
saved_model_path = f"/path/to/pref_reward_model/data/output_models/{version}/model_best"
original_base_model = "/path/to/Qwen2.5-1.5B-Instruct"
inference_cutoff_len = 1280

inference_device = "cuda" if torch.cuda.is_available() else "cpu"
result_path= f"/path/to/pref_reward_modell/data/eval_results/{task}/{version}"
os.makedirs(result_path, exist_ok=True)
result_file = os.path.join(result_path, f"{filename}_result.xlsx")

# 加载模型和分词器
tokenizer, model = load_reward_model_for_inference(
    saved_model_path,
    original_base_model,
    inference_cutoff_len,
    inference_device
)

total_rank_rewards = []
total_query = []
total_history = []
total_rewriter = []
total_rank = []
total_rank_result = []
total_top1_result = []
top1_ranklist = 0
total_ranklist = 0
right_ranklist = 0
with torch.no_grad():
    with open(test_tsv_file, 'r', encoding='utf-8') as f:
        for idx, line in tqdm(enumerate(f)):
            texts = eval(line)
            rank_rewards = []
            rewriters = []
            for text in texts:
                inputs = tokenizer(text, truncation=True,  max_length=inference_cutoff_len, padding='max_length', return_tensors='pt').to(inference_device)
                r = model(
                    input_ids=inputs['input_ids'],
                    attention_mask=inputs['attention_mask']

                )
                if "【历史轮对话】" in text:
                    temp_text = text.split("【历史轮对话】")[1]
                    his_text = temp_text.split("【当前轮对话】")[0]
                    cur_text = temp_text.split("【当前轮对话】")[1]
                else:
                    his_text = ""
                    cur_text = text.split("【当前轮对话】")[1]
                query = cur_text.split("【任务分解改写结果】")[0]
                rewriter = cur_text.split("【任务分解改写结果】")[1]
                rewriters.append(rewriter)
                rank_rewards.append(r[0].detach().cpu().float().numpy()[0])

            # 评估
            total_ranklist += 1
            is_sorted_descending = all(rank_rewards[i] >= rank_rewards[i + 1] for i in range(len(rank_rewards) - 1))

            if rank_rewards[0] == max(rank_rewards):
                top1_ranklist += 1
                total_top1_result.append(1)
            else:
                total_top1_result.append(0)

            if is_sorted_descending:
                right_ranklist += 1
                total_rank_result.append(1)
            else:
                total_rank_result.append(0)


            total_rank_rewards.append(rank_rewards)
            total_query.append(query)
            total_history.append(his_text)
            total_rewriter.append(rewriters)

            desc_indices = np.argsort(-np.array(rank_rewards))
            desc_indices = desc_indices + 1 # 索引加1
            total_rank.append(desc_indices)

            print(rank_rewards)
            # if idx >=10:
            #     break
    print("Test acc: %.5f, top1 acc:  %.5f, total num: %d" % (right_ranklist / total_ranklist, top1_ranklist / total_ranklist, total_ranklist))
    to_df = pd.DataFrame({"query": total_query, "历史对话": total_history, "改写": total_rewriter, "reward": total_rank_rewards,
                          "reward顺序": total_rank, "排序是否完全正确": total_rank_result,"top1是否正确": total_top1_result,
                          })
    to_df.to_excel(result_file, index=False)

