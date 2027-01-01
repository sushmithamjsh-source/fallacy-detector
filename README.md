# Logical Fallacy Detection with Fine-Tuned Transformers

Fine-tuning pretrained transformer models to classify **13 types of logical fallacies** in short English arguments, trained on a laptop GPU (NVIDIA RTX 5060, 8 GB) under WSL2, published on Hugging Face, and served as a FastAPI service in Docker on Kubernetes (k3d).

**Model on Hugging Face:** [sushmithamjsh/roberta-base-logical-fallacy](https://huggingface.co/sushmithamjsh/roberta-base-logical-fallacy)

**Example**

> "Either you support this plan or you want the city to fail."
> → *false dilemma* (97% confidence)

## Results

Final model: **RoBERTa-base, fine-tuned for 8 epochs**, evaluated once on the held-out test set (300 sentences).

| Metric | Dev | Test |
|---|---|---|
| Accuracy | 0.723 | **0.647** |
| Macro-F1 | 0.704 | **0.593** |

The test score is the one to trust: the dev set was used to choose the model and number of epochs, so its score is slightly optimistic.

![Confusion matrix](results/confusion_matrix.png)

### Per-fallacy results (test set)

| Fallacy | Precision | Recall | F1 | Test examples |
|---|---|---|---|---|
| ad hominem | 0.75 | 0.80 | 0.78 | 41 |
| ad populum | 0.69 | 0.83 | 0.76 | 30 |
| false dilemma | 0.61 | 0.92 | 0.73 | 12 |
| appeal to emotion | 0.93 | 0.57 | 0.70 | 23 |
| faulty generalization | 0.65 | 0.74 | 0.69 | 61 |
| false causality | 0.65 | 0.72 | 0.68 | 18 |
| fallacy of extension | 0.79 | 0.52 | 0.63 | 21 |
| circular reasoning | 0.56 | 0.53 | 0.54 | 19 |
| fallacy of relevance | 0.57 | 0.50 | 0.53 | 24 |
| fallacy of logic | 0.54 | 0.50 | 0.52 | 14 |
| fallacy of credibility | 0.47 | 0.47 | 0.47 | 17 |
| equivocation | 1.00 | 0.20 | 0.33 | 5 |
| intentional | 0.33 | 0.33 | 0.33 | 15 |

**Macro-F1** (every class weighted equally) is the main metric because the classes are strongly imbalanced: accuracy alone would reward a model that favours the largest classes.

![Test-set evaluation output from evaluate.py](docs/images/test-results.png)

## Error analysis

- **Majority-class pull.** Faulty generalization is the largest class, and about 24 misclassified test sentences from other classes were predicted as faulty generalization. When unsure, the model leans towards the class it saw most often in training.
- **Most frequent single confusion:** faulty generalization → ad hominem (5 sentences). Many faulty generalizations are negative stereotypes about groups of people, which look similar to attacks on a person.
- **Rare and broad classes are hardest.** *Equivocation* has only 5 test examples; the model found 1 of them (recall 0.20) but was never wrong when it predicted the class (precision 1.00). *Intentional* is a broad category mixing several debate tricks (shifting the burden of proof, moving the goalposts, "no true Scotsman"), and it is often confused with faulty generalization.
- **Label noise.** Manual inspection of the training data found debatable labels, e.g. the advertising slogan "Expect More. Pay Less." labelled *appeal to emotion*, and an *equivocation* example without a clear double-meaning word. Part of the error on rare classes likely reflects label noise rather than model failure.

## Experiments

All runs use the `edu` part of the dataset, batch size 16 and max length 128 tokens. Unless noted, learning rate 2e-5 and bf16. Logs for every run are in [results/](results/).

| Model | Precision | LR | Epochs | Dev accuracy | Dev macro-F1 | Training time | Result |
|---|---|---|---|---|---|---|---|
| DeBERTa-v3-base | bf16 | 2e-5 | 5 | 0.203 | 0.026 | 1.3 min | no learning (majority class) |
| DeBERTa-v3-base | fp32 | 2e-5 | 5 | 0.203 | 0.026 | 2.0 min | no learning, stable |
| DeBERTa-v3-base | bf16 | 1e-5 | 5 | 0.120 | 0.016 | 1.5 min | diverged to NaN in epoch 1 |
| DeBERTa-v3-base | bf16 | 5e-5 | 5 | 0.120 | 0.016 | 1.4 min | diverged to NaN in epoch 1 |
| DeBERTa-v3-base | fp32 | 3e-5 | 15 | 0.203 | 0.026 | 4.7 min | no learning, then diverged to NaN in epoch 3 |
| RoBERTa-base | bf16 | 2e-5 | 5 | ~0.69 | 0.607–0.618 | 1.4 min | learned normally (two runs) |
| RoBERTa-base | bf16 | 2e-5 | 8 | 0.723 | **0.704** | 2.3 min | best; selected as final model |

### Investigating the DeBERTa failure

The first DeBERTa run trained without errors but learned nothing:

- dev accuracy stayed at exactly 0.2033 after every epoch, the share of the largest class, meaning the model predicted the same class for every sentence;
- macro-F1 of 0.026 matches that exactly: one class with F1 ≈ 0.34, twelve classes with F1 = 0, averaged over 13;
- training loss stayed around 2.5, close to ln(13) ≈ 2.56, the loss of random guessing over 13 classes.

![DeBERTa training log: dev accuracy stuck at 0.2033 every epoch](docs/images/deberta-collapse.png)

I then tested possible causes one at a time:

| Hypothesis | Test | Outcome |
|---|---|---|
| Bug in the script or data | same script with only the model changed to RoBERTa-base | ruled out: RoBERTa learned normally |
| Broken tokenization | tokenized a sample sentence with DeBERTa's tokenizer | ruled out: clean word pieces, no unknown tokens |
| 16-bit precision (bf16) | full-precision (fp32) run, `--no_bf16` | partly: bf16 makes it diverge to NaN faster, but fp32 does not fix it |
| Learning rate | 1e-5, 3e-5 and 5e-5 | ruled out as the sole cause: every rate failed |
| Too little training | fp32, 15 epochs | ruled out: stuck at chance level, then diverged |

In the 15-epoch fp32 run the gradient norm jumped above **30,000** and the loss from 2.5 to over 800 in epoch 2, even though the Trainer clips gradients by default (`max_grad_norm = 1.0`). That points to the model producing extreme values in its forward pass rather than to the optimisation settings.

**Conclusion so far:** the failure is specific to DeBERTa-v3 in this environment, not to the pipeline or data. DeBERTa-v3-base is routinely fine-tuned with these settings, so the most likely remaining cause is a compatibility issue with the very recent stack (transformers 5, PyTorch 2.11, Python 3.14). This is a hypothesis: the next step is to run the same script in an environment with older versions and check whether DeBERTa trains there.

**More epochs.** With 5 epochs, dev macro-F1 was still rising at the last epoch, so training was extended to 8 epochs (0.607 → 0.704). After epoch 5 the dev loss rose slightly while F1 kept improving, and the final training loss (~0.15) was far below the dev loss (~1.09): the model becomes overconfident on its remaining mistakes, an early sign of overfitting.

![RoBERTa training log: dev macro-F1 rising from 0.097 to 0.704 over 8 epochs](docs/images/roberta-8-epochs.png)

**GPU usage.** Training ran on the laptop's RTX 5060 inside WSL2, at about 76% GPU utilisation and under 4 GB of the 8 GB VRAM:

![nvidia-smi during training](docs/images/nvidia-smi-training.png)

## Data

[LOGIC dataset](https://github.com/causalNLP/logical-fallacy) (Jin et al., 2022), loaded from [`tasksource/logical-fallacy`](https://huggingface.co/datasets/tasksource/logical-fallacy) on Hugging Face. Only the general (`edu`) part is used; the climate-claims part is kept aside for a future generalisation test.

| Split | Sentences (`edu`) |
|---|---|
| Train | 1,849 |
| Dev | 300 |
| Test | 300 |

Texts are short (median 23 words). The dataset's license is listed as unknown on Hugging Face, so this project is for research and learning.

> Zhijing Jin, Abhinav Lalwani, Tejas Vaidhya, Xiaoyu Shen, Yiwen Ding, Zhiheng Lyu, Mrinmaya Sachan, Rada Mihalcea, and Bernhard Schölkopf. 2022. Logical Fallacy Detection. In *Findings of EMNLP 2022*.

## How to run

Tested on Ubuntu under WSL2 with an NVIDIA RTX 5060 Laptop GPU, Python 3.14 and transformers 5.

```bash
python3 -m venv venv
source venv/bin/activate

# RTX 50-series GPUs need a PyTorch build with CUDA 12.8 or newer
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

python explore.py                                   # look at the data
python train.py --config edu --model roberta-base --epochs 8 --out models/roberta-fallacy-8ep
python evaluate.py --model_dir models/roberta-fallacy-8ep --config edu
```

`evaluate.py` writes the test metrics, per-class report and confusion matrix to `results/`.

## Serving the model as an API

A small FastAPI service (`app/main.py`) loads the model from the Hugging Face Hub once at startup and exposes two endpoints:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | liveness check, does not touch the model |
| `/predict` | POST | returns the top 3 fallacies with confidence scores |

**Run with Docker** (CPU-only PyTorch, so no GPU needed):

```bash
docker build -t fallacy-detector .
docker run -p 8000:8000 fallacy-detector
```

**Try it:**

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"text": "Either you support this plan or you want the city to fail."}'
```

```json
{"text": "Either you support this plan or you want the city to fail.",
 "top_predictions": [
   {"label": "false dilemma", "score": 0.971},
   {"label": "appeal to emotion", "score": 0.005},
   {"label": "fallacy of credibility", "score": 0.004}]}
```

Interactive API docs are available at `http://localhost:8000/docs`.

**Run without Docker:**

```bash
pip install -r requirements-api.txt
uvicorn app.main:app
```

## Deploying on Kubernetes

The container runs on a local Kubernetes cluster created with [k3d](https://k3d.io/) (k3s inside Docker): one control-plane node and one worker node. The manifests are in `k8s/`.

- **Deployment** (`k8s/deployment.yaml`): one replica, CPU and memory requests and limits, and two probes on `/health`:
  - a **readiness probe**, so traffic only reaches the pod once the model has loaded (about 40–60 s after start)
  - a **liveness probe** with a longer initial delay, so Kubernetes restarts a frozen container without killing it while the model is still loading
- **Service** (`k8s/service.yaml`): a stable cluster address on port 80, forwarding to the API on port 8000

```bash
k3d cluster create fallacy --agents 1
k3d image import fallacy-detector:latest -c fallacy   # copy the local image into the cluster
kubectl apply -f k8s/
kubectl port-forward service/fallacy-detector 8080:80
curl localhost:8080/health
```

The image is imported rather than pulled from a registry, so the Deployment uses `imagePullPolicy: IfNotPresent`; without it, Kubernetes would try to pull the `latest` tag from Docker Hub and fail with `ErrImagePull`.

**Self-healing.** Deleting the running pod on purpose, Kubernetes immediately created a replacement. It became ready (`1/1`) once the model had loaded, and the API answered again without any manual restart:

![Kubernetes replacing a deleted pod](docs/images/k8s-self-healing.png)

The model is served on CPU: the image uses CPU-only PyTorch, because single-sentence predictions are fast enough without a GPU, and the GPU was only needed for training.

## Project structure

```
explore.py              data exploration: splits, class balance, examples, text length
train.py                fine-tuning with the Hugging Face Trainer, best epoch kept by dev macro-F1
evaluate.py             final test-set evaluation and confusion matrix
push.py                 uploads the final model and model card to Hugging Face
model_card.md           the model's page on Hugging Face
app/main.py             FastAPI service with /health and /predict
Dockerfile              container image for the API (CPU-only PyTorch)
k8s/                    Kubernetes Deployment and Service
requirements.txt        packages for training and evaluation
requirements-api.txt    packages for the API only
results/                training logs, test metrics, confusion matrix
docs/images/            screenshots used in this README
```

## Next steps

- Test DeBERTa-v3 in an older environment (Python 3.12, transformers 4.x) to confirm whether the failure is a library compatibility issue
- Several random seeds per model, reporting mean ± spread
- Class weighting or oversampling to help rare fallacies
- Cross-domain test: train on general examples, test on climate claims
- Compare with zero-shot prompting and QLoRA fine-tuning of a small open LLM
- GitOps deployment with ArgoCD, and Prometheus/Grafana monitoring of request latency and prediction distribution
- MLflow experiment tracking and a GitHub Actions pipeline with an evaluation quality gate
