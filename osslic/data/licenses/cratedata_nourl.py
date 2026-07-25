import os
import re
import chardet
import random
import csv


def get_fileName(file_name, nclass):
    names = []
    for parent, dirnames, filenames in os.walk(file_name):
        for filename in filenames:
            if filename.lower().endswith(('.rule')):
                ymlname = filename[:-5] + '.yml'
                l1 = open("rules//" + ymlname).readlines()
                lis = l1[0].lower().strip().split(" ")
                if nclass in lis and 'and' not in lis and 'or' not in lis:  # f filename.startswith(nclass):
                    names.append(os.path.join(filename))
        return names


licenseName = ["afl-3.0", "mit", "apache-2.0", "lgpl-2.1-plus", "lgpl-3.0-plus", "osl-3.0",
               "libpng", "gpl-2.0-plus", "gpl-3.0-plus", "bsd-2-clause-freebsd", "bsd-new",
               "mpl-1.1", "mpl-2.0", "cddl-1.0", "agpl-1.0-plus", "agpl-3.0-plus", "zlib"]
rule = []
rule2 = []
# length = [0,0,0,0,0,0,0,0,0,0,0]
for fl in licenseName:
    listName = get_fileName("rules", fl)
    value = []
    for f in listName:
        with open("rules//" + f, "rb") as f1:
            data = f1.read()
            en = chardet.detect(data)
        if en["encoding"] != "ascii":
            continue
        f2 = open("rules//" + f, encoding=en["encoding"])
        str = ""
        for line in f2.readlines():
            str += line.strip() + ' '
        stop_word = ["#", "*", "&", "%", "[", "]", "{", "}", "(", ")", "|", "<", ">", "'", "_", "\"", "`", "=", "~",
                     "`", "!", "$", "^"]
        str1 = ""
        for ch in str:
            if ch not in stop_word:
                str1 += ch
            else:
                str1 += ' '
        str = ""
        for r in str1.split():
            if re.match("(https?|ftp|file)://[-A-Za-z0-9+&@#/%?=~_|!:,.;]+[-A-Za-z0-9+&@#/%=~_|]", r):
                continue
            else:
                str = str + r + " "
        str = str[:len(str) - 1]  # 去掉最后的空格
        length = len(str.split())
        if len(str) > 256 or length < 3:
            continue
        value.append([str, fl])
        rule2.append([str, fl])
        f2.close()
    rule.append(value)


value = []
for i in range(len(rule)):
    temp = rule[i]
    random.shuffle(temp)
    random.shuffle(rule2)
    k = 0
    for j in range(0, len(temp)):  # 自己跟自己配对
        c = random.randint(0, len(temp)-1)
        while c == j or len(temp[j][0])+len(temp[c][0]) >= 300:
            c = random.randint(0, len(temp)-1)
        value.append([temp[j][0], temp[c][0], 1])
    for j in range(len(temp)):  # 自己跟别人配对
        while k < len(rule2) and temp[j][1] == rule2[k][1] or len(temp[j][0])+len(rule2[k][0]) >= 300:
            k += 1
        value.append([temp[j][0], rule2[k][0], 0])
        k += 1
        while k < len(rule2) and temp[j][1] == rule2[k][1] or len(temp[j][0])+len(rule2[k][0]) >= 300:
            k += 1
        value.append([temp[j][0], rule2[k][0], 0])
        k += 1


data = [[], []]
value1 = []
# 关键字识别
with open(r'E:\Documents\osslicPros\projects\bert-utils-master\licensedata.csv', 'r', encoding='utf-8') as f:
    reader = csv.reader(f)
    header_row = next(reader)
    result = list(reader)
for res in result:  # 自己跟自己配对
    data[0].append(res[0])
    data[1].append(res[1])
    for i in range(10):
        value1.append([res[0], res[1], 1])
l = data[1].copy()
for i in range(len(data[0])):  # 自己跟别人配对
    del (l[i])
    for j in range(5):
        random.shuffle(l)
        value1.append([data[0][i], l[0], 0])
    l = data[1].copy()

value += value1
random.shuffle(value)
length = int(len(value)/10)
f = open('train.csv', 'w', encoding='utf-8', newline="")
csv_writer = csv.writer(f)
csv_writer.writerow(['sentence1', 'sentence2', 'label'])
for i in range(length, len(value)):
    csv_writer.writerow(value[i])
f.close()

f = open('dev.csv', 'w', encoding='utf-8', newline="")
csv_writer = csv.writer(f)
csv_writer.writerow(['sentence1', 'sentence2', 'label'])
for i in range(0, length):
    csv_writer.writerow(value[i])
f.close()

# # 导入CSV安装包
# import csv
#
# # 1. 创建文件对象
# f = open('1.csv','w',encoding='utf-8')
#
# # 2. 基于文件对象构建 csv写入对象
# csv_writer = csv.writer(f)
#
# # 3. 构建列表头
# csv_writer.writerow(licenseName)
#
# # 4. 写入csv文件内容
# max = 0
# for i in range(len(licenseName)):
#     if len(licenseName[i])>max :
#         max = len(licenseName[i])
#
# for i in range(max):
#     value = []
#     for j in rule:
#         value.append(rule[j][i])
#     csv_writer.writerow(value)
#
#
# # 5. 关闭文件
# f.close()

# if len(str)<100:
#     length[0]+=1
# elif len(str)<200:
#     length[1]+=1
# elif len(str)<300:
#     length[2]+=1
# elif len(str)<400:
#     length[3]+=1
# elif len(str)<500:
#     length[4]+=1
# elif len(str)<600:
#     length[5]+=1
# elif len(str)<700:
#     length[6]+=1
# elif len(str)<800:
#     length[7]+=1
# elif len(str)<900:
#     length[8]+=1
# elif len(str)<1000:
#     length[9]+=1
# else:
#     length[10]+=1
