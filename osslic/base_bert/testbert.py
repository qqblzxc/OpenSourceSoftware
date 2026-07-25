import logging
from torch.utils.data import DataLoader
from sentence_transformers import SentenceTransformer, InputExample, losses, models,LoggingHandler
from sentence_transformers.evaluation import BinaryClassificationEvaluator
from datasets import load_dataset
import math
from csv2examples import mrpccsv_to_examples
# 加载数据集
### Just some code to print debug information to stdout
logging.basicConfig(format='%(asctime)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    level=logging.INFO,
                    handlers=[LoggingHandler()])

train_batch_size=32

num_epochs=1

dataset = load_dataset("glue", "mrpc")

# 创建训练样本和评估样本
train_examples = [InputExample(texts=[i["sentence1"], i["sentence2"]], label=i["label"]) for i in dataset["train"]]
eval_examples = [InputExample(texts=[i["sentence1"], i["sentence2"]], label=i["label"]) for i in dataset["validation"]]

# 创建数据加载器
train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=train_batch_size)


# 加载预训练的BERT模型
word_embedding_model = models.Transformer(r'D:\bai\Documents\NLP_model\bert-base-uncased', max_seq_length=128)
pooling_model = models.Pooling(word_embedding_model.get_word_embedding_dimension())
model = SentenceTransformer(modules=[word_embedding_model, pooling_model])

# 定义损失函数
train_loss = losses.SoftmaxLoss(model=model, sentence_embedding_dimension=model.get_sentence_embedding_dimension(), num_labels=2)

# 定义评估器
# eval_examples=mrpccsv_to_examples(r"D:\bai\Documents\PyProjects\myosslic\data\licenses\dev.csv")
evaluator = BinaryClassificationEvaluator.from_input_examples(eval_examples,batch_size=train_batch_size)

warmup_steps = math.ceil(len(train_dataloader) * num_epochs * 0.1)  # 10% of train data for warm-up
evaluation_steps = int(len(train_dataloader) * 0.1)  # Evaluate every 10% of the data

evaluator(model)

# 开始训练
model_save_path=r"./output/"
model.fit(train_objectives=[(train_dataloader, train_loss)],
          evaluator=evaluator,
          epochs=num_epochs,
          evaluation_steps=evaluation_steps,
          warmup_steps=warmup_steps,
          output_path=model_save_path)

model = SentenceTransformer(model_save_path)
evaluator(model)

