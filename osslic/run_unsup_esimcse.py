import logging
import math
import os
from datetime import datetime

import torch
from data.dataset import load_STS_data, load_snli_jsonl,load_Mrpc_data
from sentence_transformers import InputExample, SentenceTransformer, LoggingHandler
from sentence_transformers import models, losses
from sentence_transformers.ConSERT import ConSERT
from sentence_transformers.ESimCSE import ESimCSE
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, SimilarityFunction,BinaryClassificationEvaluator
from torch.utils.data import DataLoader

# os.environ["CUDA_VISIBLE_DEVICES"] = "0"

#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])

# 训练参数
# model_name =  r'D:\bai\Documents\NLP_model\unsup-simcse-bert-base-uncased'
model_name = r'D:\bai\Documents\NLP_model\bert-base-uncased'
train_batch_size = 64
num_epochs = 1
max_seq_length = 64
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
device = "cuda"

print(device)
# 模型保存路径
model_save_path = './output/unsup_esimcse/stsb_esimcse-{}-{}-{}'.format("macbert",train_batch_size,
                                                                        datetime.now().strftime(
                                                                            "%Y-%m-%d_%H-%M-%S"))

# 建立模型
moco_encoder = SentenceTransformer(model_name, device=device).to(device)
moco_encoder.__setattr__("max_seq_length", max_seq_length)
word_embedding_model = models.Transformer(model_name).to(device)
word_embedding_model.__setattr__("max_seq_length", max_seq_length)
pooling_model = models.Pooling(word_embedding_dimension=word_embedding_model.get_word_embedding_dimension(),
                               pooling_mode="cls",
                               pooling_mode_cls_token=True)
model = ESimCSE(modules=[word_embedding_model, pooling_model], device=device, dup_rate=0.32, q_size=150).to(device)

# 准备训练集
sts_vocab = load_Mrpc_data('./data/licenses/train.csv')

all_vocab = [x[0] for x in sts_vocab] + [x[1] for x in sts_vocab]
simCSE_data = all_vocab
print("The len of consert unsupervised data is {}".format(len(simCSE_data)))
train_samples = []
for data in all_vocab:
    train_samples.append(InputExample(texts=[data, data]))

# 准备验证集和测试集
dev_data = load_Mrpc_data('./data/licenses/dev.csv')
# dev_data=dev_data[:1000]
# test_data = load_MySTS_data(r"E:\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-test.txt")
# test_data=test_data[:1000]
dev_samples = []
# test_samples = []
for data in dev_data:
    dev_samples.append(InputExample(texts=[data[0], data[1]], label=data[2]))
# for data in test_data:
#     test_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))

# 初始化评估器
dev_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                 name='mrpc-dev')
                                                                 # main_similarity=SimilarityFunction.COSINE)
# test_evaluator = EmbeddingSimilarityEvaluator.from_input_examples(test_samples, batch_size=train_batch_size,
#                                                                   name='sts-test',
#                                                                   main_similarity=SimilarityFunction.COSINE)

# We train our model using the MultipleNegativesRankingLoss
train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=train_batch_size)
train_loss = losses.MultipleNegativesRankingLoss_embeddings(model)

warmup_steps = math.ceil(len(train_dataloader) * num_epochs * 0.1)  # 10% of train data for warm-up
evaluation_steps = int(len(train_dataloader) * 0.1)  # Evaluate every 10% of the data
logging.info("Training sentences: {}".format(len(train_samples)))
logging.info("Warmup-steps: {}".format(warmup_steps))
logging.info("Performance before training")
dev_evaluator(model)

# 模型训练
model.fit(train_objectives=[(train_dataloader, train_loss)],
          evaluator=dev_evaluator,
          moco_encoder=moco_encoder,
          epochs=num_epochs,
          evaluation_steps=evaluation_steps,
          warmup_steps=warmup_steps,
          show_progress_bar=False,
          output_path=model_save_path,
          optimizer_params={'lr': 2e-5},
          use_amp=False  # Set to True, if your GPU supports FP16 cores
          )

# 测试集上的表现
model = SentenceTransformer(model_save_path)
dev_evaluator(model, output_path=model_save_path)

# 2023-04-18 13:12:06 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-dev dataset:
# 2023-04-18 13:12:08 - Cosine-Similarity :	Pearson: 0.5054	Spearman: 0.4884
# 2023-04-18 13:12:08 - Manhattan-Distance:	Pearson: 0.5378	Spearman: 0.4898
# 2023-04-18 13:12:08 - Euclidean-Distance:	Pearson: 0.5422	Spearman: 0.4940
# 2023-04-18 13:12:08 - Dot-Product-Similarity:	Pearson: 0.4419	Spearman: 0.4255

# 2023-04-18 13:15:32 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-dev dataset:
# 2023-04-18 13:15:33 - Cosine-Similarity :	Pearson: 0.5460	Spearman: 0.5176
# 2023-04-18 13:15:33 - Manhattan-Distance:	Pearson: 0.4936	Spearman: 0.4621
# 2023-04-18 13:15:33 - Euclidean-Distance:	Pearson: 0.4969	Spearman: 0.4679
# 2023-04-18 13:15:33 - Dot-Product-Similarity:	Pearson: 0.5517	Spearman: 0.5300