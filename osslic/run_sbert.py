import logging
import math
import random
from datetime import datetime

import torch
from data.dataset import load_STS_data, load_snli_jsonl
from sentence_transformers import InputExample, SentenceTransformer, LoggingHandler
from sentence_transformers import losses
from sentence_transformers.evaluation import EmbeddingSimilarityEvaluator, SimilarityFunction,BinaryClassificationEvaluator
from sentence_transformers.losses import TripletDistanceMetric
from torch.utils.data import DataLoader
from csv2examples import mrpccsv_to_examples,snlicsv_to_examples

#### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])

# 训练参数
model_name = r'D:\bai\Documents\NLP_model\esimcse-bert-base-uncased'
train_batch_size = 32
num_epochs = 1
max_seq_length = 64
device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
device = "cuda:0"
train_dataset = "mrpc"  # 选择有监督训练的数据集

# 模型保存路径
model_save_path = './output/sbert/{}-sbert-{}-{}-{}'.format(train_dataset, "bert",
                                                           train_batch_size,datetime.now().strftime( "%Y-%m-%d_%H-%M-%S"))
print(device)
# 建立模型
model = SentenceTransformer(model_name, device=device)
model.__setattr__("max_seq_length", max_seq_length)

# 准备训练集
# assert train_dataset in ["sts", "snli"], "检查数据集是否是sts-b或snli的其中之一"
# if train_dataset == "sts":
#     sts_vocab = load_STS_data(r"D:\bai\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-train.txt")
#     sts_vocab=sts_vocab[:3000]
#     print("The len of SimCSE unsupervised data is {}".format(len(sts_vocab)))
#     train_samples = []
#     for data in sts_vocab:
#         train_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))

assert train_dataset in ["mrpc", "snli"], "检查数据集是否是sts-b或snli的其中之一"
if train_dataset == "mrpc":
    train_samples=mrpccsv_to_examples(r'D:\bai\Documents\PyProjects\myosslic\data\licenses\train.csv')


# elif train_dataset == "snli":
#     snil_vocab = load_snli_jsonl(r"E:\Documents\NLP_dataset\chinese\SNLI\cnsd_snli_v1.0.train.jsonl")
#     random.shuffle(snil_vocab)
#     snil_vocab=snil_vocab[:3000]
#     print("The len of snil supervised data is {}".format(len(snil_vocab)))
#     train_samples = []
#     dic_gold_label = {"entailment": 1, "neutral": 0, "contradiction": 2}
#     for data in snil_vocab:
#         train_samples.append(
#             InputExample(texts=[data["sentence1"], data["sentence2"]], label=dic_gold_label[data["gold_label"]]))


elif train_dataset == "snli":
    # snil_vocab = load_snli_jsonl(r"D:\bai\Documents\NLP_dataset\chinese\SNLI\cnsd_snli_v1.0.trainproceed.txt")
    # random.shuffle(snil_vocab)
    # snil_vocab=snil_vocab[:3000]
    # print("The len of snil supervised data is {}".format(len(snil_vocab)))
    # train_samples = []
    # for data in snil_vocab:
    #     train_samples.append(
    #         InputExample(texts=[data["origin"],data["entailment"],data["contradiction"]])
    #     )
    traindata_path = './data/licenses/trainSNLI.csv'
    train_samples = snlicsv_to_examples(traindata_path)


# 准备验证集和测试集
# dev_data = load_STS_data(r"D:\bai\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-dev.txt")
# dev_data=dev_data[:1000]
# test_data = load_STS_data(r"D:\bai\Documents\NLP_dataset\chinese\STS-B\cnsd-sts-test.txt")
# test_data=test_data[:1000]
#
# dev_samples = []
# test_samples = []
# for data in dev_data:
#     dev_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))
# for data in test_data:
#     test_samples.append(InputExample(texts=[data[0], data[1]], label=data[2] / 5.0))
dev_samples=mrpccsv_to_examples(r'D:\bai\Documents\PyProjects\myosslic\data\licenses\dev.csv')

# 初始化评估器
dev_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                 name='mrpc-dev')
                                                                 # main_similarity=SimilarityFunction.COSINE)
test_evaluator = BinaryClassificationEvaluator.from_input_examples(dev_samples, batch_size=train_batch_size,
                                                                  name='mrpc-test')
                                                                  # main_similarity=SimilarityFunction.COSINE)

# We train our model using the MultipleNegativesRankingLoss
train_dataloader = DataLoader(train_samples, shuffle=True, batch_size=train_batch_size)

if train_dataset == "mrpc":
    train_loss = losses.SoftmaxLoss(model,sentence_embedding_dimension=model.get_sentence_embedding_dimension(), num_labels=2)
elif train_dataset == "snli":
    train_loss = losses.TripletLoss(model, distance_metric=TripletDistanceMetric.COSINE, triplet_margin=0.5)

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

# ***snil
# 2023-03-29 21:54:12 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-test dataset:
# 2023-03-29 21:54:13 - Cosine-Similarity :	Pearson: 0.7232	Spearman: 0.7054
# 2023-03-29 21:54:13 - Manhattan-Distance:	Pearson: 0.7145	Spearman: 0.6921
# 2023-03-29 21:54:13 - Euclidean-Distance:	Pearson: 0.7147	Spearman: 0.6926
# 2023-03-29 21:54:13 - Dot-Product-Similarity:	Pearson: 0.5909	Spearman: 0.5852

#***sts
# 2023-03-29 21:58:39 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-test dataset:
# 2023-03-29 21:58:40 - Cosine-Similarity :	Pearson: 0.7709	Spearman: 0.7585
# 2023-03-29 21:58:40 - Manhattan-Distance:	Pearson: 0.7480	Spearman: 0.7415
# 2023-03-29 21:58:40 - Euclidean-Distance:	Pearson: 0.7477	Spearman: 0.7408
# 2023-03-29 21:58:40 - Dot-Product-Similarity:	Pearson: 0.7371	Spearman: 0.7251


# 2023-06-07 15:14:02 - EmbeddingSimilarityEvaluator: Evaluating the model on sts-test dataset:
# 2023-06-07 15:14:03 - Cosine-Similarity :	Pearson: 0.9434	Spearman: 0.8056
# 2023-06-07 15:14:03 - Manhattan-Distance:	Pearson: 0.9325	Spearman: 0.8054
# 2023-06-07 15:14:03 - Euclidean-Distance:	Pearson: 0.9334	Spearman: 0.8053
# 2023-06-07 15:14:03 - Dot-Product-Similarity:	Pearson: 0.9359	Spearman: 0.8059