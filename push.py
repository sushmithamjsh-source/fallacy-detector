from huggingface_hub import HfApi
from transformers import AutoModelForSequenceClassification, AutoTokenizer

repo = "sushmithamjsh/roberta-base-logical-fallacy"
model_dir = "models/roberta-fallacy-8ep"

model = AutoModelForSequenceClassification.from_pretrained(model_dir)
tok = AutoTokenizer.from_pretrained(model_dir)
model.push_to_hub(repo)
tok.push_to_hub(repo)

HfApi().upload_file(path_or_fileobj="model_card.md", path_in_repo="README.md", repo_id=repo)
print("https://huggingface.co/" + repo)
