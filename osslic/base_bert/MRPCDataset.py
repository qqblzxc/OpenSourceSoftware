from torch.utils.data import Dataset
from itertools import islice
import csv

class MRPCDataset(Dataset):
     def __init__(self):
        file = open(r'D:\bai\Documents\NLP_dataset\Gule\glue_data\MRPC\msr_paraphrase_train.txt', 'r', encoding="utf-8")
        data = []
        for line in islice(file, 1, None):
            content = line.split(sep='\t')
            data.append(content)

        self.data = data

     def __getitem__(self, index):
         # 把标签从char转成int，不然做损失的时候会报错
         if self.data[index][0] == '0':
             label = 0
         else:
             label = 1
         # 这里要手动拼接句子，中间加一个拼接token
         sentences = self.data[index][3] + '[SEP]' + self.data[index][4]
         return sentences, label

     def __len__(self):
         return len(self.data)



