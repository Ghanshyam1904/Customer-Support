"""Train a simple TF-IDF retrieval model on markdown data and save artifacts.
This is a lightweight stand-in for a real embedding+vector pipeline for demo purposes.
"""
import os
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
import joblib

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
MODELS_DIR = Path(__file__).resolve().parents[0] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_texts(data_dir: Path):
    texts = []
    ids = []
    for p in data_dir.glob("**/*.md"):
        txt = p.read_text(encoding="utf-8")
        texts.append(txt)
        ids.append(str(p.relative_to(data_dir)))
    return ids, texts


def train():
    ids, texts = load_texts(DATA_DIR)
    if not texts:
        print("No texts found in", DATA_DIR)
        return
    print(f"Training TF-IDF on {len(texts)} documents")
    vec = TfidfVectorizer(stop_words='english', max_features=20000)
    X = vec.fit_transform(texts)
    nn = NearestNeighbors(n_neighbors=5, metric='cosine').fit(X)
    # save artifacts
    joblib.dump({'vectorizer': vec, 'nn': nn, 'ids': ids}, MODELS_DIR / 'tfidf_model.joblib')
    print("Saved model to", MODELS_DIR / 'tfidf_model.joblib')


if __name__ == '__main__':
    train()
