import regex
import string
from collections import Counter
import jieba # 导入jieba库

def normalize_answer_chinese(s: str) -> list: # 修改函数名以区分，返回列表
    def remove_punc(text):
        exclude = set(string.punctuation + "！？。，、；：“”‘’【】（）《》—…") # 添加中文标点
        return ''.join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    # 对中文文本，我们通常只进行小写（如果需要）和移除标点，然后直接分词
    # 移除英文冠词和空白规范化对中文不适用
    text_processed = remove_punc(lower(s))
    
    # 使用jieba进行分词
    # jieba.cut 返回一个生成器，需要转换为list
    return list(jieba.cut(text_processed))


def f1_score_chinese(prediction: str, ground_truth: str) -> float:
    # 调用新的中文分词函数
    prediction_tokens = normalize_answer_chinese(prediction)
    ground_truth_tokens = normalize_answer_chinese(ground_truth)

    if len(prediction_tokens) == 0 or len(ground_truth_tokens) == 0:
        return 0.0

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)

    return (2 * precision * recall) / (precision + recall)


def compute_score(
    solution_str: str,
    ground_truth: str,
    score: float = 1.0
) -> float:
    # 以 <br> 作为任务分界，统计任务数量
    pred_task_num = len([x for x in solution_str.split("<br>") if x.strip()])
    gt_task_num = len([x for x in ground_truth.split("<br>") if x.strip()])

    # 若任务数量不一致，施加惩罚
    penalty = 0.5 if pred_task_num != gt_task_num else 1.0

    # 原有 F1 计算逻辑保持不变
    f1 = f1_score_chinese(solution_str, ground_truth)

    return score * f1 * penalty
