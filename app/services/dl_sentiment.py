from transformers import pipeline

# pipeline("sentiment-analysis") -> Receive Task -> Select Pipeline (TextClassificationPipeline) -> Select Default Model (DistilBERT) -> Check Local Cache -> Download Model + Tokenizer + Config (if not cached) -> Save to Cache -> Load Config -> Load Tokenizer -> Load Model Weights -> Load into RAM (CPU/GPU) -> Create Ready-to-Use Pipeline Object (_dl) -> Wait for Input -> _dl("I love AI") -> Tokenize Text -> Convert to Token IDs -> Create Tensors -> DistilBERT Forward Pass -> Generate Logits -> Apply Softmax -> Pick Highest Probability -> Return {"label": "POSITIVE", "score": 0.998}

_dl = pipeline("sentiment-analysis")  # pretrained DistilBERT

def dl_sentiment(text: str) -> dict:
    r = _dl(text[:512])[0]
    return {"label": r["label"].lower(), "score":round(r["score"], 3)}
