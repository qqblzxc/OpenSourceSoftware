import logging
import math
from datetime import datetime

import torch
from sentence_transformers import InputExample, SentenceTransformer, LoggingHandler
from sentence_transformers import models, losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, SimilarityFunction,BinaryClassificationEvaluator
from torch.utils.data import DataLoader

from data.dataset import load_STS_data, load_Mrpc_data
from csv2examples import mrpccsv_to_examples

#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])

# 训练参数
model_name = r'D:\bai\Documents\NLP_model\bert-base-uncased'
train_batch_size = 64
num_epochs = 1
max_seq_length = 64
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
device = "cuda"


# 模型保存路径
model_save_path = './output/unsup_simcse/stsb_simcse-{}-{}-{}'.format("macbert",train_batch_size,
                                                             datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

# 建立模型
word_embedding_model = models.Transformer(model_name, max_seq_length=max_seq_length)
pooling_model = models.Pooling(word_embedding_dimension=word_embedding_model.get_word_embedding_dimension(),
                               pooling_mode="cls",
                               pooling_mode_cls_token=True)
model = SentenceTransformer(modules=[word_embedding_model, pooling_model], device=device)
model[0].auto_model.attention_probs_dropout_prob = 0.1 #
model[0].auto_model.hidden_dropout_prob = 0.1  #

# 准备训练集
sts_vocab = load_Mrpc_data('./data/licenses/train.csv')


all_vocab = [x[0] for x in sts_vocab] + [x[1] for x in sts_vocab]
simCSE_data = all_vocab
print("The len of SimCSE unsupervised data is {}".format(len(simCSE_data)))
train_samples = []
for data in all_vocab:
    train_samples.append(InputExample(texts=[data, data]))

# 准备验证集和测试集
dev_data = load_Mrpc_data('./data/licenses/dev.csv')
# dev_data=dev_data[:1000]
# test_data = load_STS_data(r"E:\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-test.txt")
# test_data=test_data[:1000]
dev_samples = []
# test_samples = []
for data in dev_data:
    dev_samples.append(InputExample(texts=[data[0], data[1]], label=data[2]))
# for data in test_data:
#     test_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))

# 初始化评估器
dev_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                 name='mrpc_dev')
                                                                 # main_similarity=SimilarityFunction.COSINE)
# test_evaluator = EmbeddingSimilarityEvaluator.from_input_examples(test_samples, batch_size=train_batch_size,
#                                                                   name='sts-test',
#                                                                   main_similarity=SimilarityFunction.COSINE)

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
# model_save_path='./data/output/stsb_simcse-macbert-32-2023-03-11_17-25-34/'
model = SentenceTransformer(model_save_path)
dev_evaluator(model, output_path=model_save_path)

# 2023-03-30 15:46:15 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-test dataset:
# 2023-03-30 15:46:16 - Cosine-Similarity :	Pearson: 0.7231	Spearman: 0.7090
# 2023-03-30 15:46:16 - Manhattan-Distance:	Pearson: 0.7050	Spearman: 0.7098
# 2023-03-30 15:46:16 - Euclidean-Distance:	Pearson: 0.7060	Spearman: 0.7107
# 2023-03-30 15:46:16 - Dot-Product-Similarity:	Pearson: 0.7155	Spearman: 0.7011

# 2023-06-07 19:34:14 - Binary Accuracy Evaluation of the model on mrpc_dev dataset:
# 2023-06-07 19:34:15 - Accuracy with Cosine-Similarity:           75.08	(Threshold: 0.2837)
# 2023-06-07 19:34:15 - F1 with Cosine-Similarity:                 61.01	(Threshold: 0.1683)
# 2023-06-07 19:34:15 - Precision with Cosine-Similarity:          48.62
# 2023-06-07 19:34:15 - Recall with Cosine-Similarity:             81.86
# 2023-06-07 19:34:15 - Average Precision with Cosine-Similarity:  65.84
#
# 2023-06-07 19:34:15 - Accuracy with Manhattan-Distance:           72.73	(Threshold: 393.6852)
# 2023-06-07 19:34:15 - F1 with Manhattan-Distance:                 55.44	(Threshold: 449.7346)
# 2023-06-07 19:34:15 - Precision with Manhattan-Distance:          43.70
# 2023-06-07 19:34:15 - Recall with Manhattan-Distance:             75.81
# 2023-06-07 19:34:15 - Average Precision with Manhattan-Distance:  58.96
#
# 2023-06-07 19:34:15 - Accuracy with Euclidean-Distance:           72.88	(Threshold: 17.0559)
# 2023-06-07 19:34:15 - F1 with Euclidean-Distance:                 56.31	(Threshold: 19.6876)
# 2023-06-07 19:34:15 - Precision with Euclidean-Distance:          50.75
# 2023-06-07 19:34:15 - Recall with Euclidean-Distance:             63.26
# 2023-06-07 19:34:15 - Average Precision with Euclidean-Distance:  59.26
#
# 2023-06-07 19:34:15 - Accuracy with Dot-Product:           75.24	(Threshold: 73.7641)
# 2023-06-07 19:34:15 - F1 with Dot-Product:                 61.36	(Threshold: 46.2031)
# 2023-06-07 19:34:15 - Precision with Dot-Product:          51.76
# 2023-06-07 19:34:15 - Recall with Dot-Product:             75.35
# 2023-06-07 19:34:15 - Average Precision with Dot-Product:  63.82

