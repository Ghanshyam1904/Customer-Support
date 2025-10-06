"""Run a basic retrieval eval using the trained TF-IDF model."""
from pathlib import Path
import joblib

MODELS_DIR = Path(__file__).resolve().parents[0] / "models"
MODEL_PATH = MODELS_DIR / 'tfidf_model.joblib'

if not MODEL_PATH.exists():
    print("Model not found. Run train.py first.")
    raise SystemExit(1)

m = joblib.load(MODEL_PATH)
vec = m['vectorizer']
nn = m['nn']
ids = m['ids']

queries = ["what is terraform", "how to reset password", "refund policy"]
for q in queries:
    x = vec.transform([q])
    dists, idxs = nn.kneighbors(x, n_neighbors=3)
    print('\nQuery:', q)
    for d, i in zip(dists[0], idxs[0]):
        print(' -', ids[i], ' (score=', round(1-float(d), 3), ')')
