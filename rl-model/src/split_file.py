import sys
import json


def read_json(fpath):
    """读取json文件"""
    with open(fpath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


datas = read_json(sys.argv[1])
data_num = int(sys.argv[2])
size = len(datas) // data_num + 1
print("data length:", len(datas))
for i in range(data_num):
    out_path = sys.argv[3] + 'test_' + str(i) + ".json"
    print("saving splited file:", out_path)
    with open(out_path, 'w', encoding='utf-8') as wf:
        json.dump(datas[i * size:(i + 1) * size], wf, ensure_ascii=False)
