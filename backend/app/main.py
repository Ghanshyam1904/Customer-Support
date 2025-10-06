# Load environment variables from .env if present
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.chat import ChatManager
import os
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Customer Support Chatbot")

# Single global chat manager (for demo). In production, use per-session managers persisted in DB.
chat_manager = ChatManager()


class Query(BaseModel):
    session_id: str | None = None
    question: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query")
def query(payload: Query):
    if not payload.question:
        raise HTTPException(status_code=400, detail="question is required")
    resp = chat_manager.ask(payload.question, session_id=payload.session_id)
    return resp


@app.post("/reload")
def reload_vectorstore():
    ok = chat_manager.reload()
    if ok:
        return {"status": "reloaded"}
    raise HTTPException(status_code=500, detail="reload failed")
