import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Support Chatbot", layout="wide")

st.title("Intelligent Customer Support Chatbot")

if "history" not in st.session_state:
    st.session_state.history = []

with st.form("ask_form", clear_on_submit=True):
    q = st.text_input("Your question", "")
    submitted = st.form_submit_button("Ask")

if submitted and q:
    payload = {"session_id": "demo", "question": q}
    try:
        r = requests.post(f"{API_URL}/query", json=payload, timeout=30)
        r.raise_for_status()
        data = r.json()
        st.session_state.history.append((q, data.get("answer"), data.get("score")))
    except Exception as e:
        st.error(f"Error contacting backend: {e}")

for user_q, answer, score in reversed(st.session_state.history):
    st.markdown(f"**You:** {user_q}")
    st.markdown(f"**Bot:** {answer}")
    st.caption(f"Confidence: {score}")
