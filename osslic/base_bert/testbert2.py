

#####软件许可证数据集
from transformers import BertForSequenceClassification, BertTokenizerFast, Trainer, TrainingArguments
from datasets import load_dataset
from sklearn.metrics import accuracy_score
import math,torch
# 加载tokenizer和模型
tokenizer = BertTokenizerFast.from_pretrained(r'D:\bai\Documents\NLP_model\esimcse-bert-base-uncased')
model = BertForSequenceClassification.from_pretrained(r'D:\bai\Documents\NLP_model\esimcse-bert-base-uncased',num_labels = 2)
num_epochs=2
train_batch_size=32
output_dir='./results/lic'
# 加载MRPC数据集
# dataset = load_dataset('glue', 'mrpc')

train_dataset = load_dataset('csv', data_files=r'D:\bai\Documents\PyProjects\myosslic\data\licenses\train.csv')['train']

dev_dataset = load_dataset('csv', data_files=r'D:\bai\Documents\PyProjects\myosslic\data\licenses\dev.csv')['train']

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    out=torch.from_numpy(logits)
    predictions = out.softmax(dim=1).argmax(dim=1)
    return {'accuracy': accuracy_score(labels, predictions)}

# 对数据集进行预处理
def encode(examples):
    outputs = tokenizer(examples['sentence1'], examples['sentence2'], truncation=True, padding='max_length', max_length=128, return_tensors='pt')
    outputs['labels'] = examples['label']
    return outputs

# encoded_dataset = dataset.map(encode, batched=True)
train_dataset = train_dataset.map(encode, batched=True)
dev_dataset = dev_dataset.map(encode, batched=True)
# 定义训练参数
warmup_steps = math.ceil(len(train_dataset) * num_epochs * 0.1/train_batch_size)  # 10% of train data for warm-up

training_args = TrainingArguments(
    output_dir=output_dir,
    num_train_epochs=num_epochs,
    per_device_train_batch_size=train_batch_size,
    per_device_eval_batch_size=64,
    warmup_steps=warmup_steps,
    weight_decay=0.01,
    logging_dir='./logs',
)

# 定义Trainer并进行训练和评估
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    compute_metrics=compute_metrics,
)
print("Evaluate before training:")
eval_results_before_training = trainer.evaluate()
print(eval_results_before_training)

# 进行训练
trainer.train()

# 显式地保存模型
trainer.save_model()

# 加载新保存的训练好的模型
model_after_training = BertForSequenceClassification.from_pretrained(output_dir,num_labels = 2)

# 使用新模型再次创建Trainer并进行评估
trainer_after_training = Trainer(
    model=model_after_training,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    compute_metrics=compute_metrics,
)

print("Evaluate after training:")
eval_results_after_training = trainer_after_training.evaluate()
print(eval_results_after_training)




# #############标准mrpc数据集
# from transformers import BertForSequenceClassification, BertTokenizerFast, Trainer, TrainingArguments
# from datasets import load_dataset
# from sklearn.metrics import accuracy_score
# import math
# import torch
# # 加载tokenizer和模型
# tokenizer = BertTokenizerFast.from_pretrained(r'D:\bai\Documents\NLP_model\bert-base-uncased')
# model = BertForSequenceClassification.from_pretrained(r'D:\bai\Documents\NLP_model\bert-base-uncased',num_labels = 2)
# num_epochs=5
# # 加载MRPC数据集
# train_batch_size=32
#
# dataset = load_dataset('glue', 'mrpc')
#
# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     out=torch.from_numpy(logits)
#     predictions = out.softmax(dim=1).argmax(dim=1)
#     return {'accuracy': accuracy_score(labels, predictions)}
#
# # 对数据集进行预处理
# def encode(examples):
#     outputs = tokenizer(examples['sentence1'], examples['sentence2'], truncation=True, padding='max_length', max_length=128, return_tensors='pt')
#     outputs['labels'] = examples['label']
#     return outputs
#
# encoded_dataset = dataset.map(encode, batched=True)
#
# # 定义训练参数
# warmup_steps = math.ceil(len(encoded_dataset["train"]) * num_epochs * 0.1/train_batch_size)  # 10% of train data for warm-up
#
# training_args = TrainingArguments(
#     output_dir='./results/ori',
#     num_train_epochs=num_epochs,
#     per_device_train_batch_size=train_batch_size,
#     per_device_eval_batch_size=64,
#     warmup_steps=warmup_steps,
#     weight_decay=0.01,
#     logging_dir='./logs',
# )
#
# # 定义Trainer并进行训练和评估
# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=encoded_dataset["train"],
#     eval_dataset=encoded_dataset["validation"],
#     compute_metrics=compute_metrics,
# )
# print("Evaluate before training:")
# eval_results_before_training = trainer.evaluate()
# print(eval_results_before_training)
#
# # 进行训练
# trainer.train()
#
# # 显式地保存模型
# trainer.save_model()
#
# # 加载新保存的训练好的模型
# model_after_training = BertForSequenceClassification.from_pretrained('./results/ori',num_labels = 2)
#
# # 使用新模型再次创建Trainer并进行评估
# trainer_after_training = Trainer(
#     model=model_after_training,
#     args=training_args,
#     train_dataset=encoded_dataset["train"],
#     eval_dataset=encoded_dataset["validation"],
#     compute_metrics=compute_metrics,
# )
#
# print("Evaluate after training:")
# eval_results_after_training = trainer_after_training.evaluate()
# print(eval_results_after_training)