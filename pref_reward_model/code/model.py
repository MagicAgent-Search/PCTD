
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
import torch.nn as nn
import torch.nn.functional as F
from typing import List


# 确保 RewardModel 类与训练时使用的定义完全一致
# (您在问题中提供了此类的定义，这里再次列出以保证代码完整性)
class RewardModel(nn.Module):
    def __init__(self, base_model_name_or_path, pad_token_id=None):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(
            base_model_name_or_path,
            num_labels=1,
            torch_dtype=torch.bfloat16,  # 确保与训练时的数据类型一致
            trust_remote_code=True
        )
        # 确保模型的 config.pad_token_id 被设置，与分词器保持一致
        if self.model.config.pad_token_id is None:
            if pad_token_id is not None:
                self.model.config.pad_token_id = pad_token_id
            else:
                self.model.config.pad_token_id = self.model.config.eos_token_id
                print(
                    f"警告: 模型配置的 pad_token_id 未能确定，已回退设置为 eos_token_id: {self.model.config.pad_token_id}")

    def forward(self, input_ids: torch.tensor, attention_mask=None) -> torch.tensor:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        reward = outputs.logits
        return reward


def load_reward_model_for_inference(saved_model_dir: str, original_base_model_name: str, cutoff_len: int,
                                    device: str = "cuda"):
    """
    加载训练好的Reward Model进行推理。

    Args:
        saved_model_dir (str): 保存了PEFT适配器和tokenizer的目录路径（例如 './checkpoints/model_best'）。
        original_base_model_name (str): 训练时使用的原始基础模型名称，例如 'Qwen/Qwen2-7B-Instruct'。
        cutoff_len (int): 训练时使用的最大序列长度，推理时也应保持一致。
        device (str): 加载模型到哪个设备，例如 'cuda' 或 'cpu'。

    Returns:
        tuple: (tokenizer, reward_model_instance)
    """
    print(f"正在从 '{saved_model_dir}' 加载分词器...")
    # 1. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(saved_model_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        print(f"分词器 pad_token_id 已设置为 eos_token_id: {tokenizer.pad_token_id}")

    print(f"正在加载原始基础模型 '{original_base_model_name}'...")
    # 2. 实例化RewardModel，这会加载原始的基础模型
    reward_model_instance = RewardModel(
        base_model_name_or_path=original_base_model_name,
        pad_token_id=tokenizer.pad_token_id
    )

    print(f"正在从 '{saved_model_dir}' 加载PEFT适配器并附加到基础模型...")
    # 3. 从保存的目录加载PEFT适配器，并将其附加到RewardModel的内部模型上
    # reward_model_instance.model 现在是 AutoModelForSequenceClassification
    reward_model_instance.model = PeftModel.from_pretrained(
        reward_model_instance.model,
        saved_model_dir
    )

    print("正在合并LoRA权重到基础模型 (可选，用于加速推理)...")
    # 4. (可选) 合并LoRA权重到基础模型中，以获得更快的推理速度。
    # 合并后，reward_model_instance.model 将不再是 PeftModel，而是原始的 AutoModelForSequenceClassification
    # 但其权重已更新为包含LoRA的训练结果。
    # merge 后又损失
    #reward_model_instance.model = reward_model_instance.model.merge_and_unload()

    # 5. 将模型移动到指定设备并设置为评估模式
    reward_model_instance.to(device)
    reward_model_instance.eval()

    print(f"模型已从 '{saved_model_dir}' 成功加载到 {device}。")
    return tokenizer, reward_model_instance


def compute_rank_list_loss(rank_rewards_list: List[List[torch.tensor]], device='cpu') -> torch.Tensor:
    """
    通过给定的有序（从高到低）的ranklist的reward列表，计算rank loss。
    所有排序高的句子的得分减去排序低的句子的得分差的总和，并取负。
    """
    if not isinstance(rank_rewards_list, list):
        raise TypeError(f'@param rank_rewards_list expected "list", received {type(rank_rewards_list)}.')

    loss = torch.tensor([0.0], device=device, requires_grad=True)
    add_count = 0
    for rank_rewards in rank_rewards_list:
        # 确保每个 rank_rewards 至少包含两个元素才能计算 diff
        if len(rank_rewards) < 2:
            continue  # 跳过无法形成比较对的 rank_rewards
        for i in range(len(rank_rewards) - 1):
            for j in range(i + 1, len(rank_rewards)):
                # if j == i+1:
                diff = F.logsigmoid(rank_rewards[i] - rank_rewards[j])
                loss = loss + diff
                add_count += 1

        # # 只计算A>B, A>C,A>D
        # for j in range(1, len(rank_rewards)):
        #     diff = F.logsigmoid(rank_rewards[0] - rank_rewards[j])
        #     loss = loss + diff
        #     add_count += 1

    if add_count == 0:
        # 如果没有有效的比较对，返回0损失而不是报错，以避免训练中断
        return torch.tensor([0.0], device=device, requires_grad=True)

    loss = loss / add_count
    return -loss


if __name__ == '__main__':
    # 替换为您的实际路径和模型名称
    saved_model_path = "/opt/nas/p/decision/docker-env/tl/rl-agent/reward_mdoel/data/output_models/20260212_v1/model_best"  # 或者其他保存点，例如 "./checkpoints/model_1000"
    original_base_model = "/opt/nas/p/decision/docker-env/agent_data/open_model/Qwen2.5-1.5B-Instruct"  # 训练时使用的原始基础模型名称
    inference_cutoff_len = 300
    inference_device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载模型和分词器
    tokenizer, model = load_reward_model_for_inference(
        saved_model_path,
        original_base_model,
        inference_cutoff_len,
        inference_device
    )

    # 准备要推理的文本列表
    texts_to_evaluate = [
        "这是一个非常好的回答，信息准确且表达清晰。",
        "这个回答还行，但有些地方可以更详细。",
        "这个回答不太好，信息有误且逻辑混乱。",
        "我喜欢这个答案，它提供了所有我需要的信息。",
        "这个回复有点偏题，没有直接回答我的问题。"
    ]

    print("\n正在对文本进行推理...")
    # 对文本进行分词和编码
    # 注意：max_length 应该与训练时使用的 cutoff_len 保持一致
    inputs = tokenizer(
        texts_to_evaluate,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=inference_cutoff_len
    )
    inputs = {k: v.to(inference_device) for k, v in inputs.items()}

    # 执行推理，获取奖励得分
    with torch.no_grad():
        rewards = model(**inputs)

    print("\n推理结果:")
    for i, text in enumerate(texts_to_evaluate):
        print(f"文本: \"{text}\"")
        print(f"奖励得分: {rewards[i].item():.4f}")
        print("-" * 30)

