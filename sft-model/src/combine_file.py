import sys
import json

datas = []
data_num = int(sys.argv[2])
for i in range(data_num):
    print("combine file:", sys.argv[3] + '/out_data' + str(i))
    datas += json.load(open(sys.argv[3] + '/out_data' + str(i), 'r', encoding='utf-8'))
# print(datas)
print("saving at", sys.argv[1])
with open(sys.argv[1], 'w', encoding='utf-8') as fout:
    json.dump(datas, fout, ensure_ascii=False, indent=4)
