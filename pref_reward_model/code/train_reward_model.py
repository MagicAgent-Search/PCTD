# !/usr/bin/env python3

import os
import time
import argparse
from functools import partial
import datetime
import numpy as np

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, get_scheduler
from peft import LoraConfig, get_peft_model, TaskType
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from model import RewardModel, compute_rank_list_loss  # 确保 model.py 在同一目录
from iTrainingLogger import iSummaryWriter  # 确保 iTrainingLogger.py 和 iSummaryWriter 类可用

parser = argparse.ArgumentParser()
parser.add_argument("--model", default='Qwen/Qwen2-7B-Instruct', type=str, help="backbone of encoder.")
parser.add_argument("--train_path", default=None, type=str, help="The path of train set.")
parser.add_argument("--dev_path", default=None, type=str, help="The path of dev set.")
parser.add_argument("--save_dir", default="./checkpoints", type=str, required=False,
                    help="The output directory where the model predictions and checkpoints will be written.")
parser.add_argument("--cutoff_len", default=4096, type=int,
                    help="The maximum total input sequence length after tokenization. Sequences longer "
                         "than this will be truncated, sequences shorter will be padded.")
parser.add_argument("--per_device_train_batch_size", default=1, type=int, help="Batch size per GPU/CPU for training.")
parser.add_argument("--gradient_accumulation_steps", default=4, type=int,
                    help="Number of updates steps to accumulate before performing a backward/update pass.")
parser.add_argument("--learning_rate", default=1e-4, type=float,
                    help="The initial learning rate for Adam.")
parser.add_argument("--weight_decay", default=0.1, type=float, help="Weight decay if we apply some.")
parser.add_argument("--num_train_epochs", default=10, type=int, help="Total number of training epochs to perform.")
parser.add_argument("--warmup_steps", default=100, type=int, help="Number of steps for the warmup phase.")
parser.add_argument("--lr_scheduler_type", default="cosine", type=str, help="The scheduler type to use.")
parser.add_argument("--logging_steps", default=1, type=int, help="log interval.")
parser.add_argument("--save_steps", default=1000, type=int,
                    help="Save checkpoint and evaluate every X updates steps.")
parser.add_argument("--img_log_dir", default='logs', type=str, help="Logging image path.")
parser.add_argument("--img_log_name", default='Model Performance', type=str, help="Logging image file name.")
parser.add_argument('--device', default="cuda:0", help="Select which device to train model, defaults to gpu.")
parser.add_argument('--ddp_timeout', default=9000, type=int, help="Timeout for DDP operations in seconds.")
parser.add_argument('--lora_rank', default=64, type=int, help="lora rank")
args = parser.parse_args()

# In distributed training, only the main process logs
is_main_process = True
if "LOCAL_RANK" in os.environ:
    if int(os.environ["LOCAL_RANK"]) != 0:
        is_main_process = False

writer = iSummaryWriter(log_path=args.img_log_dir, log_name=args.img_log_name) if is_main_process else None


# Modified convert_example: now processes a single example (not batched)
# It returns lists of tokenized inputs for the multiple texts within one example,
# and the count of actual texts.
def convert_example_method1(example: dict, tokenizer, max_seq_len: int):
    """
    将单个样本数据转换为模型接收的输入数据。
    一个样本可能包含多个需要排序的句子。

    Args:
        example (dict): 单个训练数据样本, e.g. -> {"text": '["句子1", "句子2", "句子3"]'}
        tokenizer: 分词器
        max_seq_len (int): 最大序列长度

    Returns:
        dict: 包含 tokenized input_ids, attention_mask 列表，以及实际句子数量
              {
                  'input_ids': [[token_ids_s1], [token_ids_s2], ...],
                  'attention_mask': [[mask_s1], [mask_s2], ...],
                  'num_texts': int
              }
    """
    rank_texts = eval(example['text'])  # 假设 example['text'] 是一个表示列表的字符串

    input_ids_list = []
    attention_mask_list = []

    for rank_text in rank_texts:
        encoded_inputs = tokenizer(
            text=rank_text,
            truncation=True,
            max_length=max_seq_len,
            padding='max_length',
            return_tensors='pt'  # 返回 PyTorch tensor
        )
        # 移除批次维度，因为我们是在 collate_fn 中处理批次
        input_ids_list.append(encoded_inputs["input_ids"].squeeze(0))
        attention_mask_list.append(encoded_inputs["attention_mask"].squeeze(0))

    return {
        'input_ids': input_ids_list,
        'attention_mask': attention_mask_list,
        'num_texts': len(rank_texts)
    }


# Custom collate_fn for Method 1
def custom_collate_fn_method1(batch_list, tokenizer_pad_token_id, max_seq_len):
    """
    自定义 collate_fn，用于处理每个样本中包含多个文本的情况，并进行填充。
    确保批次中的所有样本都具有相同数量的文本（通过填充）。

    Args:
        batch_list (list): DataLoader 传递过来的批次列表，每个元素是 convert_example_method1 的输出。
        tokenizer_pad_token_id (int): 分词器的填充 token ID。
        max_seq_len (int): 最大序列长度。

    Returns:
        dict: 包含 input_ids, attention_mask (3D Tensor), 和 original_num_texts (1D Tensor)。
              {
                  'input_ids': torch.Tensor of shape [batch_size, max_num_texts_in_batch, seq_len],
                  'attention_mask': torch.Tensor of shape [batch_size, max_num_texts_in_batch, seq_len],
                  'original_num_texts': torch.Tensor of shape [batch_size]
              }
    """
    max_num_texts_in_batch = max([item['num_texts'] for item in batch_list])

    padded_input_ids = []
    padded_attention_masks = []
    original_num_texts = []

    for item in batch_list:
        current_input_ids = item['input_ids']
        current_attention_masks = item['attention_mask']
        current_num_texts = item['num_texts']

        original_num_texts.append(current_num_texts)
        # print("before", current_input_ids)
        # 填充到 max_num_texts_in_batch
        for _ in range(max_num_texts_in_batch - current_num_texts):
            # current_input_ids.append(torch.full((max_seq_len,), tokenizer_pad_token_id, dtype=torch.long))
            # current_attention_masks.append(torch.zeros(max_seq_len, dtype=torch.long))
            current_input_ids.append([tokenizer_pad_token_id]*max_seq_len)
            current_attention_masks.append(np.zeros(max_seq_len))
        # print("after", current_input_ids)
        padded_input_ids.append(torch.tensor(current_input_ids, dtype=torch.long))
        padded_attention_masks.append(torch.tensor(current_attention_masks, dtype=torch.long))
        # padded_input_ids.append(torch.stack(current_input_ids))
        # padded_attention_masks.append(torch.stack(current_attention_masks))

    return {
        'input_ids': torch.stack(padded_input_ids),  # [batch_size, max_num_texts_in_batch, seq_len]
        'attention_mask': torch.stack(padded_attention_masks),  # [batch_size, max_num_texts_in_batch, seq_len]
        'original_num_texts': torch.tensor(original_num_texts, dtype=torch.long)  # [batch_size]
    }

#
# def evaluate_model(model, data_loader, device):
#     """
#     在测试集上评估当前模型的训练效果。
#     """
#     model.eval()
#     total_ranklist, right_ranklist = 0, 0
#     top1_ranklist = 0
#     all_collected_rewards = []  # Collect all rewards first, then compute accuracy
#
#     with torch.no_grad():
#         for batch in data_loader:
#             # Move batch to device
#             input_ids_batch = batch['input_ids'].to(device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
#             attention_mask_batch = batch['attention_mask'].to(
#                 device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
#             original_num_texts_batch = batch['original_num_texts'].to(device)  # Shape: [batch_size]
#
#             batch_size, max_num_texts_in_batch, seq_len = input_ids_batch.shape
#
#             # Flatten input_ids and attention_mask for a single model call
#             flat_input_ids = input_ids_batch.view(-1, seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]
#             flat_attention_mask = attention_mask_batch.view(-1,
#                                                             seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]
#
#             # Perform a single forward pass
#             # model is an instance of RewardModel, which internally calls self.model (the DDP wrapped PEFT model)
#             all_rewards_flat = model(
#                 input_ids=flat_input_ids,
#                 attention_mask=flat_attention_mask
#             )  # Shape: [batch_size * max_num_texts_in_batch, 1]
#
#             # Reshape rewards back to [batch_size, max_num_texts_in_batch]
#             all_rewards_reshaped = all_rewards_flat.view(batch_size, max_num_texts_in_batch)
#
#             for batch_item_idx in range(batch_size):
#                 num_actual_texts = original_num_texts_batch[batch_item_idx].item()
#                 # Select only the rewards corresponding to actual texts for this example
#                 rank_rewards_for_item = [all_rewards_reshaped[batch_item_idx, i].cpu().float() for i in
#                                          range(num_actual_texts)]
#
#                 if len(rank_rewards_for_item) >= 2:
#                     all_collected_rewards.append(rank_rewards_for_item)
#
#     # Now compute accuracy from all collected rewards
#     for rank_rewards in all_collected_rewards:
#         # Check if the list is sorted in descending order
#         is_sorted_descending = all(rank_rewards[i] >= rank_rewards[i + 1] for i in range(len(rank_rewards) - 1))
#         top1_ranklist += 1 if rank_rewards[0] == max(rank_rewards) else 0
#         total_ranklist += 1
#         if is_sorted_descending:
#             right_ranklist += 1
#
#     model.train()
#     if total_ranklist == 0:
#         return 0.0, 0.0, 0  # 避免除以零
#     return right_ranklist / total_ranklist, top1_ranklist /total_ranklist, total_ranklist

def evaluate_model(model, data_loader, device):
    """
    在测试集上评估当前模型的训练效果。
    在分布式训练中，此函数会汇总所有GPU的评估结果。
    """
    model.eval()

    # 初始化局部计数器
    local_total_ranklist = 0
    local_right_ranklist = 0
    local_top1_ranklist = 0

    with torch.no_grad():
        for batch in data_loader:
            # 将批次数据移动到设备
            input_ids_batch = batch['input_ids'].to(device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
            attention_mask_batch = batch['attention_mask'].to(
                device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
            original_num_texts_batch = batch['original_num_texts'].to(device)  # Shape: [batch_size]

            batch_size, max_num_texts_in_batch, seq_len = input_ids_batch.shape

            # 将 input_ids 和 attention_mask 展平，以便进行一次模型调用
            flat_input_ids = input_ids_batch.view(-1, seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]
            flat_attention_mask = attention_mask_batch.view(-1,
                                                             seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]

            # 执行一次前向传播
            all_rewards_flat = model(
                input_ids=flat_input_ids,
                attention_mask=flat_attention_mask
            )  # Shape: [batch_size * max_num_texts_in_batch, 1]

            # 将奖励重塑回 [batch_size, max_num_texts_in_batch]
            all_rewards_reshaped = all_rewards_flat.view(batch_size, max_num_texts_in_batch)

            for batch_item_idx in range(batch_size):
                num_actual_texts = original_num_texts_batch[batch_item_idx].item()
                # 仅选择对应实际文本的奖励
                rank_rewards_for_item = [all_rewards_reshaped[batch_item_idx, i].cpu().float() for i in
                                         range(num_actual_texts)]

                if len(rank_rewards_for_item) >= 2:
                    # 更新局部计数器
                    is_sorted_descending = all(rank_rewards_for_item[i] >= rank_rewards_for_item[i + 1] for i in range(len(rank_rewards_for_item) - 1))
                    local_top1_ranklist += 1 if rank_rewards_for_item[0] == max(rank_rewards_for_item) else 0
                    local_total_ranklist += 1
                    if is_sorted_descending:
                        local_right_ranklist += 1

    # 将局部计数器转换为张量，并放到当前设备上
    # 这一步必须在所有局部计算完成后进行
    local_total_ranklist_tensor = torch.tensor(local_total_ranklist, dtype=torch.long, device=device)
    local_right_ranklist_tensor = torch.tensor(local_right_ranklist, dtype=torch.long, device=device)
    local_top1_ranklist_tensor = torch.tensor(local_top1_ranklist, dtype=torch.long, device=device)

    # 如果是分布式环境，则进行 all_reduce 操作以汇总所有GPU的计数
    if dist.is_initialized():
        dist.all_reduce(local_total_ranklist_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_right_ranklist_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(local_top1_ranklist_tensor, op=dist.ReduceOp.SUM)

    # 获取全局汇总后的计数
    global_total_ranklist = local_total_ranklist_tensor.item()
    global_right_ranklist = local_right_ranklist_tensor.item()
    global_top1_ranklist = local_top1_ranklist_tensor.item()

    model.train()  # 将模型设置回训练模式

    if global_total_ranklist == 0:
        return 0.0, 0.0, 0  # 避免除以零
    return global_right_ranklist / global_total_ranklist, global_top1_ranklist / global_total_ranklist, global_total_ranklist

def train():
    # Initialize distributed training
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=args.ddp_timeout))
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        args.device = f"cuda:{local_rank}"
        is_main_process = (local_rank == 0)
    else:
        local_rank = -1
        world_size = 1
        is_main_process = True

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    # 确保 tokenizer.pad_token_id 也被设置
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        print(f"分词器 pad_token_id 已设置为 eos_token_id: {tokenizer.pad_token_id}")

    if is_main_process:
        print(f"Rank {local_rank}: Tokenizer pad_token set to: {tokenizer.pad_token}")
        print(f"Rank {local_rank}: Tokenizer pad_token_id set to: {tokenizer.pad_token_id}")
        print(f"Rank {local_rank}: input parameters:  {args}")
    model = RewardModel(base_model_name_or_path=args.model, pad_token_id=tokenizer.pad_token_id)
    # Move model to specified device (before applying LoRA)
    model.to(args.device)

    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        inference_mode=False,
        r=args.lora_rank,
        lora_alpha=2*args.lora_rank,
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model.model = get_peft_model(model.model, lora_config)
    if is_main_process:
        model.model.print_trainable_parameters()

    # Wrap model with DDP (after applying LoRA)
    if local_rank != -1:
        # find_unused_parameters=True 可以在某些情况下避免死锁，但会增加开销
        # 如果确定所有参数都会被使用，可以设为 False
        model.model = DDP(model.model, device_ids=[local_rank])
    dataset = load_dataset('text', data_files={'train': args.train_path,
                                               'dev': args.dev_path})
    if is_main_process:
        print(f"Rank {local_rank}: Dataset loaded: {dataset}")

    # Use cutoff_len for convert_example
    # Note: dataset.map is now batched=False
    convert_func = partial(convert_example_method1, tokenizer=tokenizer, max_seq_len=args.cutoff_len)
    dataset = dataset.map(convert_func, batched=False)  # Important: batched=False here

    train_dataset = dataset["train"]
    eval_dataset = dataset["dev"]

    # Use DistributedSampler
    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset,
                                                                    shuffle=True, drop_last=True) if local_rank != -1 else None
    eval_sampler = torch.utils.data.distributed.DistributedSampler(eval_dataset,
                                                                   shuffle=False) if local_rank != -1 else None

    # Custom collate_fn
    collate_fn = partial(custom_collate_fn_method1, tokenizer_pad_token_id=tokenizer.pad_token_id,
                         max_seq_len=args.cutoff_len)

    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, shuffle=(train_sampler is None),
                                  collate_fn=collate_fn,  # Use custom collate_fn
                                  batch_size=args.per_device_train_batch_size)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, shuffle=(eval_sampler is None),
                                 collate_fn=collate_fn,  # Use custom collate_fn
                                 batch_size=args.per_device_train_batch_size)

    no_decay = ["bias", "LayerNorm.weight"]
    optimizer_grouped_parameters = [
        {
            "params": [p for n, p in model.model.named_parameters() if not any(nd in n for nd in no_decay)],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [p for n, p in model.model.named_parameters() if any(nd in n for nd in no_decay)],
            "weight_decay": 0.0,
        },
    ]
    optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=args.learning_rate)

    num_update_steps_per_epoch = len(train_dataloader) // args.gradient_accumulation_steps
    max_train_steps = args.num_train_epochs * num_update_steps_per_epoch
    warm_steps = args.warmup_steps
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warm_steps,
        num_training_steps=max_train_steps,
    )

    loss_list = []
    tic_train = time.time()
    global_step, best_acc = 0, 0
    step_counter = 0

    for epoch in range(1, args.num_train_epochs + 1):
        if local_rank != -1:
            train_sampler.set_epoch(epoch)

        for batch in train_dataloader:
            model.train()

            # Move batch to device
            input_ids_batch = batch['input_ids'].to(args.device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
            attention_mask_batch = batch['attention_mask'].to(
                args.device)  # Shape: [batch_size, max_num_texts_in_batch, seq_len]
            original_num_texts_batch = batch['original_num_texts'].to(args.device)  # Shape: [batch_size]

            batch_size, max_num_texts_in_batch, seq_len = input_ids_batch.shape

            # Flatten input_ids and attention_mask for a single model call
            flat_input_ids = input_ids_batch.view(-1, seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]
            flat_attention_mask = attention_mask_batch.view(-1,
                                                            seq_len)  # Shape: [batch_size * max_num_texts_in_batch, seq_len]

            # Perform a single forward pass for the entire flattened batch
            # The DDP wrapper handles the distribution of this single call
            all_rewards_flat = model(
                input_ids=flat_input_ids,
                attention_mask=flat_attention_mask
            )  # Shape: [batch_size * max_num_texts_in_batch, 1]

            # Reshape rewards back to [batch_size, max_num_texts_in_batch]
            all_rewards_reshaped = all_rewards_flat.view(batch_size,
                                                         max_num_texts_in_batch)  # Shape: [batch_size, max_num_texts_in_batch]
            batch_rank_rewards_for_loss = []

            for batch_item_idx in range(batch_size):
                num_actual_texts = original_num_texts_batch[batch_item_idx].item()
                batch_rewards = all_rewards_reshaped[batch_item_idx]
                # Select only the rewards corresponding to actual texts for this example
                rank_rewards = [all_rewards_reshaped[batch_item_idx, i] for i in range(num_actual_texts)]
                if len(rank_rewards) >= 2:
                    batch_rank_rewards_for_loss.append(rank_rewards)

            # If no valid examples (with >=2 texts) in this batch, skip loss calculation
            if not batch_rank_rewards_for_loss:
                if is_main_process:
                    print(
                        f"Rank {local_rank}: Skipping loss calculation for current batch as no examples have >= 2 texts.")
                continue
            # print(f"Rank {local_rank}: batch_rank_rewards_for_loss for current batch: {batch_rank_rewards_for_loss}")
            # if is_main_process:
            #     print(f"batch_rank_rewards_for_loss: {batch_rank_rewards_for_loss}")
            # 计算 loss
            loss = compute_rank_list_loss(batch_rank_rewards_for_loss, device=args.device)
            loss = loss / args.gradient_accumulation_steps
            loss.backward()
            loss_list.append(float(loss.cpu().detach()))

            step_counter += 1
            if step_counter % args.gradient_accumulation_steps == 0:
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                if global_step % args.logging_steps == 0:
                    time_diff = time.time() - tic_train
                    loss_avg = sum(loss_list) / len(loss_list)
                    if is_main_process:
                        if writer:
                            writer.add_scalar('train/train_loss', loss_avg, global_step)
                        print("global step %d, epoch: %d, loss: %.5f, speed: %.2f step/s"
                              % (global_step, epoch, loss_avg, args.logging_steps / time_diff))
                    tic_train = time.time()
                    loss_list = []

                if global_step % args.save_steps == 0:
                    acc, top1_acc, total_ranklist = evaluate_model(model, eval_dataloader, args.device)
                    if is_main_process:
                        if writer:
                            writer.add_scalar('eval/accuracy', acc, global_step)
                            writer.record()
                        print("Evaluation acc: %.5f, top1 acc:  %.5f, total num: %d" % (acc, top1_acc, total_ranklist))
                        cur_save_dir = os.path.join(args.save_dir, f"model_{global_step}")
                        if not os.path.exists(cur_save_dir):
                            os.makedirs(cur_save_dir)

                        if isinstance(model.model, DDP):
                            model.model.module.save_pretrained(cur_save_dir)
                        else:
                            model.model.save_pretrained(cur_save_dir)
                        tokenizer.save_pretrained(cur_save_dir)
                        if acc > best_acc:
                            print(
                                f"best performence has been updated: {best_acc:.5f} --> {acc:.5f}"
                            )
                            best_acc = acc
                            cur_save_dir = os.path.join(args.save_dir, "model_best")
                            if not os.path.exists(cur_save_dir):
                                os.makedirs(cur_save_dir)
                            if isinstance(model.model, DDP):
                                model.model.module.save_pretrained(cur_save_dir)
                            else:
                                model.model.save_pretrained(cur_save_dir)
                            tokenizer.save_pretrained(cur_save_dir)
                    tic_train = time.time()


    if "LOCAL_RANK" in os.environ:
        dist.destroy_process_group()


if __name__ == '__main__':
    train()
