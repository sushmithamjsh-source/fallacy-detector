import argparse, json, os
import matplotlib
matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

p = argparse.ArgumentParser()
p.add_argument("--model_dir", default="models/roberta-fallacy-8ep")
p.add_argument("--config", default=None)
args = p.parse_args()

tok = AutoTokenizer.from_pretrained(args.model_dir)
model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to("cuda").eval()
label2id = model.config.label2id
names = [model.config.id2label[i] for i in range(len(label2id))]

ds = load_dataset("tasksource/logical-fallacy")["test"]
if args.config:
    ds = ds.filter(lambda x: x["config"] == args.config)
ds = ds.filter(lambda x: x["logical_fallacies"] in label2id)
texts = list(ds["source_article"])
y_true = [label2id[l] for l in ds["logical_fallacies"]]

y_pred = []
for i in range(0, len(texts), 64):
    enc = tok(texts[i:i + 64], truncation=True, max_length=128,
              padding=True, return_tensors="pt").to("cuda")
    with torch.no_grad():
        y_pred += model(**enc).logits.argmax(-1).tolist()

label_ids = list(range(len(names)))
report = classification_report(y_true, y_pred, labels=label_ids,
                               target_names=names, zero_division=0)
metrics = {"accuracy": accuracy_score(y_true, y_pred),
           "macro_f1": f1_score(y_true, y_pred, average="macro"),
           "n_test": len(y_true)}
print(report)
print(metrics)

os.makedirs("results", exist_ok=True)
json.dump(metrics, open("results/test_metrics.json", "w"), indent=2)
open("results/classification_report.txt", "w").write(report)

cm = confusion_matrix(y_true, y_pred, labels=label_ids)
fig, ax = plt.subplots(figsize=(10, 10))
ConfusionMatrixDisplay(cm, display_labels=names).plot(ax=ax, xticks_rotation=90, colorbar=False)
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=150)
print("Saved results/test_metrics.json, classification_report.txt, confusion_matrix.png")
