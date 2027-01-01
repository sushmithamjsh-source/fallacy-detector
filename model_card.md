---
language: en
base_model: roberta-base
datasets:
- tasksource/logical-fallacy
pipeline_tag: text-classification
tags:
- logical-fallacy
- argument-mining
- text-classification
metrics:
- accuracy
- f1
---

# RoBERTa-base fine-tuned for logical fallacy detection

Classifies a short English argument into one of **13 logical fallacy types**.

**Example**

> "Everyone I know loves this phone, so it must be the best phone ever made."
> → *faulty generalization*

Code, training logs and full analysis: [github.com/sushmithamjsh-source/fallacy-detector](https://github.com/sushmithamjsh-source/fallacy-detector)

## How to use

```python
from transformers import pipeline

clf = pipeline("text-classification", model="sushmithamjsh/roberta-base-logical-fallacy", top_k=3)
print(clf("My two neighbours are rude, so all Germans are rude."))
```

## Labels

ad hominem, ad populum, appeal to emotion, circular reasoning, equivocation, fallacy of credibility, fallacy of extension, fallacy of logic, fallacy of relevance, false causality, false dilemma, faulty generalization, intentional

## Results

Evaluated once on the held-out test set of the general (`edu`) part of LOGIC, 300 sentences.

| Metric | Dev | Test |
|---|---|---|
| Accuracy | 0.723 | **0.647** |
| Macro-F1 | 0.704 | **0.593** |

Best classes on test: ad hominem (F1 0.78), ad populum (0.76), false dilemma (0.73).
Weakest: equivocation (0.33, only 5 test examples), intentional (0.33), fallacy of credibility (0.47).

## Training

- Base model: `roberta-base`
- Data: LOGIC dataset, `edu` part (1,849 train / 300 dev / 300 test)
- 8 epochs, learning rate 2e-5, batch size 16, max length 128 tokens, bf16
- Best epoch chosen by dev macro-F1
- Hardware: NVIDIA RTX 5060 Laptop GPU (8 GB), about 2.3 minutes of training, 2.6 GB peak VRAM

## Limitations

- Trained on short, quiz-style English examples from educational websites. It may not transfer well to real debates, social media or other languages.
- Classes are imbalanced. When unsure, the model leans towards *faulty generalization*, the largest class.
- Some labels in the dataset are debatable, which limits performance on rare classes.
- It always picks one of the 13 fallacies; it cannot say that a text contains no fallacy.

Intended for research and learning. The dataset's license is listed as unknown on Hugging Face.

## Citation

Zhijing Jin, Abhinav Lalwani, Tejas Vaidhya, Xiaoyu Shen, Yiwen Ding, Zhiheng Lyu, Mrinmaya Sachan, Rada Mihalcea, and Bernhard Schölkopf. 2022. Logical Fallacy Detection. In *Findings of EMNLP 2022*.
