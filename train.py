import argparse, time
import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, Trainer, TrainingArguments)

p = argparse.ArgumentParser()
p.add_argument("--model", default="microsoft/deberta-v3-base")
p.add_argument("--epochs", type=int, default=5)
p.add_argument("--lr", type=float, default=2e-5)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--max_len", type=int, default=128)
p.add_argument("--config", default=None, help="keep only rows with this config value")
p.add_argument("--out", default="models/deberta-fallacy")
p.add_argument("--no_bf16", action="store_true")
args = p.parse_args()

ds = load_dataset("tasksource/logical-fallacy")
ds = ds.rename_columns({"source_article": "text", "logical_fallacies": "label_name"})
if args.config:
    ds = ds.filter(lambda x: x["config"] == args.config)

labels = sorted(set(ds["train"]["label_name"]))
label2id = {l: i for i, l in enumerate(labels)}
id2label = {i: l for l, i in label2id.items()}
ds = ds.filter(lambda x: x["label_name"] in label2id)
ds = ds.map(lambda x: {"label": label2id[x["label_name"]]})

tok = AutoTokenizer.from_pretrained(args.model)
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=args.max_len), batched=True)

model = AutoModelForSequenceClassification.from_pretrained(
    args.model, num_labels=len(labels), id2label=id2label, label2id=label2id)

def compute_metrics(pred):
    preds = np.argmax(pred.predictions, axis=-1)
    return {"accuracy": accuracy_score(pred.label_ids, preds),
            "macro_f1": f1_score(pred.label_ids, preds, average="macro")}

training_args = TrainingArguments(
    output_dir="checkpoints",
    num_train_epochs=args.epochs,
    learning_rate=args.lr,
    per_device_train_batch_size=args.batch,
    per_device_eval_batch_size=64,
    weight_decay=0.01,
    warmup_steps=60,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    save_total_limit=1,
    bf16= args.no_bf16,
    logging_steps=20,
    report_to="none",
)

trainer = Trainer(model=model, args=training_args,
                  train_dataset=ds["train"], eval_dataset=ds["dev"],
                  processing_class=tok, data_collator=DataCollatorWithPadding(tok),
                  compute_metrics=compute_metrics)

start = time.time()
trainer.train()
print(f"Training time: {(time.time() - start) / 60:.1f} min")
print(f"Peak VRAM: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
print("Dev results:", trainer.evaluate())

trainer.save_model(args.out)
tok.save_pretrained(args.out)
