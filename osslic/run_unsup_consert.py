import logging
import math
from datetime import datetime

import torch
from sentence_transformers import InputExample, SentenceTransformer, LoggingHandler
from sentence_transformers import models, losses
from sentence_transformers.ConSERT import ConSERT
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, SimilarityFunction,BinaryClassificationEvaluator
from torch.utils.data import DataLoader

from data.dataset import load_STS_data,load_Mrpc_data

#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])

# 训练参数
model_name = r'D:\bai\Documents\NLP_model\bert-base-uncased'
train_batch_size = 32
num_epochs = 1
max_seq_length = 64
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
device = "cuda"

# 模型保存路径
model_save_path = './output/unsup_consert/stsb_consert-{}-{}-{}'.format("macbert",
                                                                train_batch_size,
                                                                datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

# 建立模型
model = ConSERT(model_name, device=device, cutoff_rate=0.15, close_dropout=True)
model.__setattr__("max_seq_length", max_seq_length)

# 准备训练集
# sts_vocab = load_STS_data(r"E:\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-train.txt")
sts_vocab = load_Mrpc_data('./data/licenses/train.csv')
all_vocab = [x[0] for x in sts_vocab] + [x[1] for x in sts_vocab]
simCSE_data = all_vocab
print("The len of consert unsupervised data is {}".format(len(simCSE_data)))
train_samples = []
for data in all_vocab:
    train_samples.append(InputExample(texts=[data, data]))

# 准备验证集和测试集
# dev_data = load_STS_data(r"E:\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-dev.txt")
# dev_data=dev_data[:1000]
# test_data = load_STS_data(r"E:\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-test.txt")
# test_data=test_data[:1000]
# dev_samples = []
# test_samples = []
# for data in dev_data:
#     dev_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))
# for data in test_data:
#     test_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))

dev_data = load_Mrpc_data('./data/licenses/dev.csv')
dev_samples = []
for data in dev_data:
    dev_samples.append(InputExample(texts=[data[0], data[1]], label=data[2]))
# 初始化评估器
dev_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                 name='mrpc-dev')
                                                                 # main_similarity=SimilarityFunction.COSINE)
test_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                  name='mrpc-test')
                                                                  # main_similarity=SimilarityFunction.COSINE)

# We train our model using the MultipleNegativesRankingLoss
train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=train_batch_size)
train_loss = losses.MultipleNegativesRankingLoss(model)

warmup_steps = math.ceil(len(train_dataloader) * num_epochs * 0.1)  # 10% of train data for warm-up
evaluation_steps = int(len(train_dataloader) * 0.1)  # Evaluate every 10% of the data
logging.info("Training sentences: {}".format(len(train_samples)))
logging.info("Warmup-steps: {}".format(warmup_steps))
logging.info("Performance before training")
dev_evaluator(model)

# 模型训练
model.fit(train_objectives=[(train_dataloader, train_loss)],
          evaluator=dev_evaluator,
          epochs=num_epochs,
          evaluation_steps=evaluation_steps,
          warmup_steps=warmup_steps,
          show_progress_bar=True,
          output_path=model_save_path,
          optimizer_params={'lr': 2e-5},
          use_amp=False  # Set to True, if your GPU supports FP16 cores
          )

# 测试集上的表现
model = SentenceTransformer(model_save_path)
test_evaluator(model, output_path=model_save_path)

# 2023-03-30 15:59:31 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-test dataset:
# 2023-03-30 15:59:33 - Cosine-Similarity :	Pearson: 0.7482	Spearman: 0.7365
# 2023-03-30 15:59:33 - Manhattan-Distance:	Pearson: 0.7345	Spearman: 0.7300
# 2023-03-30 15:59:33 - Euclidean-Distance:	Pearson: 0.7337	Spearman: 0.7292
# 2023-03-30 15:59:33 - Dot-Product-Similarity:	Pearson: 0.7104	Spearman: 0.6990