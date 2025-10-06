# MLOps scaffold for Intelligent Customer Support Chatbot

This folder contains a minimal MLOps scaffold to train, evaluate, register, and serve a small retrieval model for the chatbot prototype.

What is included
- `train.py` — trains a simple TF‑IDF retrieval model on `data/` (demo). Saves a model artifact to `mlops/models/`.
- `eval.py` — runs a small retrieval smoke test and prints results.
- `register_model.py` — registers a model artifact into `mlops/models/registry` with a version.
- `serve.py` — a tiny FastAPI model server that loads a registered model and serves nearest-doc lookup.
- `Dockerfile` — container image for the model server.
- `k8s/deployment.yaml` — example Kubernetes deployment + service manifest.
- `requirements-mlops.txt` — requirements for the MLOps tasks.
- `Makefile` — common commands for local development.

Quick start (local)

1) Create venv & install

```powershell
cd mlops
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements-mlops.txt
```

2) Train a demo model

```powershell
py train.py
```

3) Run evaluation

```powershell
py eval.py
```

4) Serve the model

```powershell
py serve.py
# then POST to http://localhost:8000/predict
```

CI

There is a GitHub Actions workflow `.github/workflows/mlops-ci.yml` that runs the train and eval scripts on push.

Notes
- This scaffold uses a lightweight TF‑IDF model for demonstration. For production, replace the training and serving code with your preferred embedding model and vector DB (Chroma/Pinecone) and add model registry integration (MLflow, DVC, or S3).
