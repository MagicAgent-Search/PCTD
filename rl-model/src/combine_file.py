import sys
import json

datas = []
data_num = int(sys.argv[2])
for i in range(data_num):
    fpath = sys.argv[3] + '/out_data' + str(i) + ".json"
    print("combine file:", fpath)
    with open(fpath, 'r', encoding='utf-8') as f:
        datas += json.load(f)
print("saving at", sys.argv[1])
with open(sys.argv[1], 'w', encoding='utf-8') as fout:
    json.dump(datas, fout, ensure_ascii=False, indent=4)
