import json
import os
import shutil
import traceback
from tqdm import tqdm
from datetime import datetime



def read_json(dir):
    with open(dir, "r", encoding="utf-8") as f:
        str=f.read()
        data=json.loads(str)
        return data


def save_json(data, fpath):
    with open(fpath, "w", encoding="utf-8") as f:
        #json.dump(data, f, ensure_ascii=False, indent=4)
        json.dump(data, f, ensure_ascii=False, indent=4, default=json_serial_datetime)

def json_serial_datetime(obj):
    if isinstance(obj, datetime):
        return obj.isoformat() # 将 datetime 对象转换为 ISO 8601 格式的字符串
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

def check_plan_data(plan_text):
    if "<br>" in plan_text:
        return
    return

def json_to_sharegpt_format(json_data):
    """将新JSON格式（messages + gt-plan）转化为sharegpt训练格式"""
    all_res = []
    for item in json_data:
        conversations = []
        # 1. 将messages中的对话历史转化为conversation格式
        for msg in item.get("messages", []):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                conversations.append({"from": "user", "value": content})
            elif role == "assistant":
                conversations.append({"from": "assistant", "value": content})

        # 2. 添加plan条目
        plan_text = item.get("gt-plan", "")
        check_plan_data(plan_text)
        conversations.append({"from": "plan", "value": plan_text})

        # 3. 添加最终assistant回复
        conversations.append({"from": "assistant", "value": "好的，任务已完成！"})

        all_res.append({"conversations": conversations})

    return all_res


system_prompt = """你是一个多轮改写与任务拆解专家，根据用户指令对单轮、多轮、多任务进行改写和拆解，目标是分解成单轮单任务。\n\n""" \
         """【任务定义】\n"""\
         """- 你需要结合用户的上下文对话历史来改写成单轮对话\n""" \
         """- 你需要把多任务拆解为单任务\n\n""" \
        """【改写任务定义】\n""" \
        """- 无需改写场景： 单轮或者上下文无关任务， 示例: (Q1: 打开蓝牙) (A1: 好的已打开) (Q2: 打开微信) -> 输出: 打开微信\n""" \
        """- 需要改写场景： 支持单轮和多轮对话，包含指代消解，关键信息补充等场景。\n""" \
        """ -- 指代消解：解析代词（如\"它\"、\"这个\"）或省略信息，结合历史对话补全当前任务的完整信息；示例: (Q1: 打开蓝牙)(A1: 好的已打开) (Q2: 关闭它) -> 输出: 关闭蓝牙\n""" \
        """ -- 关键信息补充：根据对话上下文补充缺失的必要信息; 示例:(Q1: 你能帮我查一下明天的天气吗？) (A1: 请问你想查询哪个城市的天气？) (Q2: 北京) ->输出: 查询北京明天的天气\n\n""" \
        """【多任务拆解定义】\n""" \
        """- 一句话多任务： 一句话中包含多个任务指令； 示例1: (Q: 对比杭州、上海、南京三个城市的天气) -> 输出：查询杭州的天气<br>查询上海的天气<br>查询南京的天气<br>对比三个城市的天气; 示例2: (Q: 打开wifi、蓝牙和深色模式) -> 输出：打开wifi<br>打开蓝牙<br>打开深色模式\n"""\
        """- 多句话多任务： 多句话中包含多个任务指令； 示例1: (Q:打开蓝牙，关闭微信) -> 输出：打开蓝牙<br>关闭微信; 示例2: (Q:查一下我爸爸的生日，再查一下我妈妈的) -> 输出：查一下我爸爸的生日<br>再查一下我妈妈的生日\n\n""" \
        """【输出范式】\n""" \
        """任务1<br>任务2<br>任务3<br>任务4；任务之间用`<br>`分隔。\n\n"""


def add_prompt(input_file, output_file, history_max_turns):
    role_dict = {
        "user": "用户",
        "assistant": "系统答复",
    }

    data = read_json(input_file)
    final_data = []

    for sample in data:
        messages = sample.get("messages", [])
        plan_text = sample.get("gt-plan", "")
        if not plan_text:
            continue

        # 将messages转为conversation格式，用于构建上下文
        conversations = []
        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "user":
                conversations.append({"from": "user", "value": content})
            elif role == "assistant":
                conversations.append({"from": "assistant", "value": content})

        # 从后往前取最近history_max_turns轮用户对话作为上下文
        new_conversations = []
        i = len(conversations) - 1
        count = 0
        while i >= 0:
            d = conversations[i]
            new_conversations.append(d)
            if d["from"] == "user":
                count += 1
            if count > history_max_turns:
                break
            i -= 1
        new_conversations = new_conversations[::-1]

        dialog_str = '\n'.join([
            f"{role_dict[round['from']]}: {round['value']}" for round in new_conversations])

        input_prompt = f"<|im_start|>{system_prompt}{dialog_str}\n任务分解:<|im_end|>"
        final_data.append({
            "input": input_prompt,
            "output": plan_text,
        })
    print(f"总的数据量={len(final_data)}")
    save_json(final_data, output_file)


def gen_data(infile, outdir, history_max_turns=2, out_name='train'):
    """从JSON输入生成SFT训练数据"""
    if not os.path.exists(outdir):
        os.makedirs(outdir)

    # 直接复制原始JSON文件到目标目录
    dst_file = os.path.join(outdir, out_name + '.json')
    shutil.copy2(infile, dst_file)
    print(f"原始数据已复制到: {dst_file}")

    # 加入system prompt
    add_prompt(
        dst_file,
        os.path.join(outdir, out_name + '_alpaca.json'),
        history_max_turns
    )


if __name__ == '__main__':
    task = "OursBench"
    version = "qwen3-8B-sft-v1"
    gen_data(
        infile=r'',
        outdir=f'sft-model/data/origin_data/{task}/{version}',
        history_max_turns=10, # 与主对话的任务先对齐吧
        out_name='train'
    )
