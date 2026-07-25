import csv
from sentence_transformers import InputExample

def mrpccsv_to_examples(csv_file):
    examples = []

    with open(csv_file, mode='r',newline='',encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append(
                InputExample(texts=[row['sentence1'], row['sentence2']], label=int(row['label']))
            )

    return examples


def snlicsv_to_examples(csv_file):
    examples = []

    with open(csv_file,mode='r',newline='',encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            examples.append(
                InputExample(texts=[row['origin'], row['entailment'], row['contradiction']])
            )

    return examples



