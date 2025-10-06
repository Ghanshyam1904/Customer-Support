# Intelligent Customer Support Chatbot (LLM + LangChain)

This repository contains a minimal, end-to-end scaffold for an Intelligent Customer Support Chatbot using LangChain, a vector store (FAISS), embeddings, a FastAPI backend, and a Streamlit frontend.

Key features
- Retrieval-augmented generation (RAG) using FAISS + embeddings
- Context-aware conversations (session-based memory)
- Simple Streamlit frontend for chat
- Dockerfile for backend

What's included
- `backend/` : FastAPI app + LangChain orchestration + ingestion script
- `frontend/` : Streamlit chat UI
- `data/` : sample FAQ used for ingestion
- `docker-compose.yml` : optional compose to run frontend + backend

Quick start (local, Python required)

1) Create and activate a Python venv

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2) Provide your OpenAI API key and install backend requirements and ingest sample data

Create a `.env` file in `backend/` (copy from `.env.example`) and add your key:

```powershell
cd backend
copy .env.example .env
notepad .env  # paste your OPENAI_API_KEY value
```

Then install and ingest:

```powershell
cd backend
pip install -r requirements.txt
python -m app.ingest
```

3) Run the FastAPI backend

```powershell
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

4) In another shell run the Streamlit frontend

```powershell
cd ../frontend
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Notes
- By default the scaffold uses SentenceTransformers embeddings + FAISS so it works without OpenAI, but you can set `OPENAI_API_KEY` and the `LLM_PROVIDER` env var to `openai` to use OpenAI for generation and embeddings.
- This is a scaffold for learning and prototypes. For production, add persistence for conversation state, secure API keys, authentication, monitoring, and deploy via Docker on EC2.

Files changed/created
- backend/app/* : main FastAPI app, chain manager, ingestion and vectorstore utilities
- frontend/streamlit_app.py : simple UI
- data/faqs.md : sample docs
