from typing import Optional, List, Dict, Any
import os
import re
from langchain.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.llms import OpenAI
from langchain import HuggingFaceHub
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from app import ingest
from transformers import pipeline
import traceback


class ChatManager:
    def __init__(self, vector_path: str | None = None):
        # load vectorstore
        # allow overriding via env var or constructor
        env_path = os.getenv("VECTOR_STORE_PATH")
        self.vector_path = vector_path or env_path or os.path.join(os.getcwd(), "vector_store")
        self.vectorstore = None
        self._load_vectorstore()
        # memory per session
        self.memories: Dict[str, ConversationBufferMemory] = {}
        # LLM selection: prefer OpenAI if API key present; else use HuggingFaceHub if HF token, else local transformers pipeline
        self.llm = None
        if os.getenv("OPENAI_API_KEY"):
            self.llm = OpenAI(temperature=0)
        elif os.getenv("HUGGINGFACEHUB_API_TOKEN"):
            # use a small HF hosted model (adjust model name via env var HFG_MODEL)
            model = os.getenv("HFG_MODEL", "google/flan-t5-small")
            self.llm = HuggingFaceHub(repo_id=model, model_kwargs={"temperature":0, "max_length":512})
        else:
            # Local pipeline fallback (may be slower). Uses transformers pipeline for text-generation
            local_model = os.getenv("LOCAL_HF_MODEL", "google/flan-t5-small")
            pipe = pipeline("text2text-generation", model=local_model, device_map="auto" if os.getenv("CUDA_DEVICE") else None)
            self.llm = HuggingFacePipeline(pipeline=pipe)

    def _load_vectorstore(self):
        # Try loading FAISS from several common paths and log clear messages
        candidates = [self.vector_path,
                      os.path.join(os.getcwd(), "vector_store"),
                      os.path.normpath(os.path.join(os.getcwd(), "..", "vector_store"))]
        loaded = False
        last_err = None
        for p in candidates:
            try:
                if not p:
                    continue
                if not os.path.exists(p):
                    # skip missing path
                    continue
                import faiss  # type: ignore
                emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
                # The FAISS vectorstore saved by LangChain contains a pickled metadata file.
                # Loading that pickle is disabled by default for safety. Since this project
                # creates the index locally, it's safe to allow deserialization here.
                # If you are loading indexes from untrusted sources, do NOT enable this.
                self.vectorstore = FAISS.load_local(p, emb, allow_dangerous_deserialization=True)
                print(f"Loaded vectorstore from: {p}")
                loaded = True
                break
            except Exception as e:
                last_err = e
                # try next candidate
                continue

        if not loaded:
            print("Vectorstore load failed. Tried paths:")
            for c in candidates:
                print(" -", c)
            if last_err:
                print("Last error:", last_err)
            self.vectorstore = None

    def ask(self, question: str, session_id: Optional[str] = None) -> Dict[str, Any]:
        # prepare memory
        if session_id is None:
            session_id = "anon"
        if session_id not in self.memories:
            self.memories[session_id] = ConversationBufferMemory(memory_key="chat_history", return_messages=True)

        if not self.vectorstore:
            return {"answer": "No vector store available. Run ingestion first.", "score": 0.0, "citations": []}

        # Manual retrieval + prompt + direct LLM call (avoids chain output-key conflicts)
        retriever = self.vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 4})

        # get relevant docs
        try:
            if hasattr(retriever, "get_relevant_documents"):
                source_docs = retriever.get_relevant_documents(question)
            else:
                # some retrievers use retrieve()
                source_docs = retriever.retrieve(question)
        except Exception:
            # fallback to empty docs
            source_docs = []

        # assemble context from source docs and conversation history
        context_parts = []
        for d in source_docs:
            txt = getattr(d, "page_content", "")
            context_parts.append(txt)
        # include short chat history from memory if available
        try:
            mem_vars = self.memories[session_id].load_memory_variables({}) if session_id in self.memories else {}
            hist = mem_vars.get("chat_history")
            if hist:
                if isinstance(hist, list):
                    hist_text = "\n".join([getattr(m, 'content', str(m)) for m in hist])
                else:
                    hist_text = str(hist)
                context_parts.insert(0, "Chat history:\n" + hist_text)
        except Exception:
            pass

        context = "\n\n".join(context_parts) if context_parts else ""

        prompt_template = PromptTemplate(
            template=(
                "You are a helpful, concise assistant. Use the provided context to answer the question. "
                "If you are unsure, say 'I don't know' instead of hallucinating. Keep the answer under 100 words.\n\n"
                "Context:\n{context}\n\nQuestion: {question}\nAnswer concisely:"
            ),
            input_variables=["context", "question"],
        )

        prompt = prompt_template.format(context=context, question=question)

        # call the LLM directly and get a string answer
        try:
            answer = self.llm(prompt)
            if isinstance(answer, dict):
                # some LLM wrappers return dicts; try extracting text
                answer_text = answer.get("text") or answer.get("answer") or str(answer)
            else:
                answer_text = str(answer)
        except Exception as e:
            return {"answer": "Error generating answer: " + str(e), "score": 0.0, "citations": []}

        # post-process repetition
        def clean_repetition(text: str) -> str:
            return re.sub(r"\b(\w+)(?:\s+\1){2,}\b", lambda m: m.group(1), text)

        cleaned = clean_repetition(answer_text)

        # build citations
        citations = []
        for doc in source_docs:
            meta = getattr(doc, "metadata", {}) or {}
            excerpt = getattr(doc, "page_content", "")
            excerpt_snip = excerpt[:240].strip().replace("\n", " ")
            source = meta.get("source") or meta.get("doc_id") or meta.get("filename") or None
            citations.append({"source": source, "excerpt": excerpt_snip})

        # simple confidence heuristic
        conf = 0.2 + 0.2 * min(len(citations), 4)
        conf = round(min(conf, 0.95), 2)

        # try to save context into memory so follow-ups have history
        try:
            if session_id in self.memories:
                # ConversationBufferMemory supports save_context
                self.memories[session_id].save_context({"input": question}, {"output": cleaned})
        except Exception:
            pass

        return {"answer": cleaned, "score": conf, "citations": citations}

    def reload(self) -> bool:
        """Reload the vectorstore from disk. Returns True on success."""
        try:
            self._load_vectorstore()
            return self.vectorstore is not None
        except Exception:
            return False

# The following code is for testing the loading of the vector store and is not part of the ChatManager class

p = os.getenv('VECTOR_STORE_PATH') or r'D:\\DataScience\\ML_Project\\Sample\\vector_store'
print('Trying path:', p)
try:
    # choose embeddings same as ingest: prefer OpenAI if key present
    if os.getenv('OPENAI_API_KEY'):
        emb = OpenAIEmbeddings()
        print('Using OpenAIEmbeddings')
    else:
        emb = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
        print('Using HuggingFaceEmbeddings')
    store = FAISS.load_local(p, emb)
    print('Loaded store OK. Number of docs may be available via store.index:', getattr(store, 'index', 'no index attr'))
except Exception as e:
    print('Load failed:', e)
    traceback.print_exc()

