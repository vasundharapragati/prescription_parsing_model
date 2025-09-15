# train_ner.py
import os
import json
from datasets import Dataset
import evaluate   # ✅ use evaluate instead of load_metric
from transformers import AutoTokenizer, AutoModelForTokenClassification, TrainingArguments, Trainer, DataCollatorForTokenClassification
import numpy as np
import torch

INPUT_JSONL = "data/ner_dataset.jsonl"
MODEL_NAME = "emilyalsentzer/Bio_ClinicalBERT"
OUTPUT_DIR = "models/ner_model"
MAX_LENGTH = 256
TEST_SIZE = 0.10
VAL_SIZE = 0.10

# 1) read jsonl
def read_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            items.append(json.loads(line))
    return items

# 2) build label list from dataset
def build_label_list(examples):
    labels = set()
    for ex in examples:
        labels.update(ex['labels'])
    labels = sorted(list(labels))
    # ensure O is first
    if 'O' in labels:
        labels.remove('O')
        labels = ['O'] + labels
    return labels

# 3) tokenize & align
def tokenize_and_align_labels(examples, tokenizer, label_to_id):
    tokenized_inputs = tokenizer(
        examples["tokens"],
        is_split_into_words=True,
        truncation=True,
        padding='max_length',
        max_length=MAX_LENGTH
    )
    labels = []
    for i, label in enumerate(examples["labels"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        label_ids = []
        for word_idx in word_ids:
            if word_idx is None:
                label_ids.append(-100)
            else:
                lbl = label[word_idx]
                label_ids.append(label_to_id[lbl])
        labels.append(label_ids)
    tokenized_inputs["labels"] = labels
    return tokenized_inputs

def compute_metrics(p):
    preds = np.argmax(p.predictions, axis=2)
    labels = p.label_ids
    true_preds = []
    true_labels = []
    for pred_seq, label_seq in zip(preds, labels):
        pred_list = []
        label_list = []
        for p_id, l_id in zip(pred_seq, label_seq):
            if l_id == -100:
                continue
            pred_list.append(id2label[p_id])
            label_list.append(id2label[l_id])
        true_preds.append(pred_list)
        true_labels.append(label_list)
    # ✅ use evaluate’s metric
    results = metric.compute(predictions=true_preds, references=true_labels)
    return {
        "precision": results["overall_precision"],
        "recall": results["overall_recall"],
        "f1": results["overall_f1"],
        "accuracy": results["overall_accuracy"],
    }

if __name__ == "__main__":
    examples = read_jsonl(INPUT_JSONL)
    if len(examples) == 0:
        raise SystemExit("No examples found in " + INPUT_JSONL)

    label_list = build_label_list(examples)
    print("Label list:", label_list)
    label_to_id = {l: i for i, l in enumerate(label_list)}
    id2label = {i: l for l, i in label_to_id.items()}

    # ✅ load seqeval from evaluate
    metric = evaluate.load("seqeval")

    # expose id2label for compute_metrics
    globals()["id2label"] = id2label
    globals()["metric"] = metric

    # dataset -> HF Dataset
    ds = Dataset.from_list(examples)
    splits = ds.train_test_split(test_size=TEST_SIZE, seed=42)
    test_ds = splits['test']
    trainval = splits['train']
    val_split = trainval.train_test_split(test_size=VAL_SIZE/(1-TEST_SIZE), seed=42)
    train_ds = val_split['train']
    val_ds = val_split['test']
    print("Sizes -> train:", len(train_ds), "val:", len(val_ds), "test:", len(test_ds))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForTokenClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label_to_id
    )

    def map_fn(examples):
        return tokenize_and_align_labels(examples, tokenizer, label_to_id)

    tokenized_train = train_ds.map(map_fn, batched=True)
    tokenized_val = val_ds.map(map_fn, batched=True)
    tokenized_test = test_ds.map(map_fn, batched=True)

    data_collator = DataCollatorForTokenClassification(tokenizer)

    training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    do_train=True,
    do_eval=True,
    logging_dir="./logs",
    logging_steps=50,
    save_steps=500,
    learning_rate=5e-5,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
    save_total_limit=2
)


    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )

    trainer.train()

    print("Evaluating on test set...")
    res = trainer.evaluate(tokenized_test)
    print(res)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Model and tokenizer saved to", OUTPUT_DIR)
