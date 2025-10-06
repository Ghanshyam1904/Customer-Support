"""Serve the TF-IDF retrieval model via FastAPI for simple inference.

Endpoints:
- GET /health
- POST /predict {"query": "...", "top_k": 3}

"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pathlib import Path
import joblib

app = FastAPI()

MODELS_DIR = Path(__file__).resolve().parents[0] / "models"
MODEL_PATH = MODELS_DIR / 'tfidf_model.joblib'

class PredictIn(BaseModel):
    query: str
    top_k: int = 3

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.on_event('startup')
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError('Model artifact not found. Run mlops/train.py first')
    model = joblib.load(MODEL_PATH)

@app.post('/predict')
def predict(inp: PredictIn):
    vec = model['vectorizer']
    nn = model['nn']
    ids = model['ids']
    x = vec.transform([inp.query])
    dists, idxs = nn.kneighbors(x, n_neighbors=min(inp.top_k, len(ids)))
    res = []
    for d, i in zip(dists[0], idxs[0]):
        res.append({'doc_id': ids[i], 'score': float(1-float(d))})
    return {'query': inp.query, 'results': res}
