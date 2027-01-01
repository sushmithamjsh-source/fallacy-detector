import os
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline

MODEL_ID = os.getenv("MODEL_ID", "sushmithamjsh/roberta-base-logical-fallacy")
classifier = pipeline("text-classification", model=MODEL_ID, top_k=3)

app = FastAPI(title="Fallacy detector")

class PredictRequest(BaseModel):
    text: str

@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_ID}

@app.post("/predict")
def predict(req: PredictRequest):
    preds = classifier(req.text, truncation=True, max_length=128)[0]
    return {"text": req.text, "top_predictions": preds}
