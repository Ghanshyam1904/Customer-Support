import os
import sys
from langchain.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain.vectorstores import FAISS


def load_store(vector_path: str):
    # choose embeddings the same way ingest does
    if os.getenv("OPENAI_API_KEY"):
        emb = OpenAIEmbeddings()
    else:
        emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = FAISS.load_local(vector_path, emb, allow_dangerous_deserialization=True)
    return store


def main():
    if len(sys.argv) < 2:
        print("Usage: python -m app.debug_retrieve 'your query' [k]")
        sys.exit(1)
    query = sys.argv[1]
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    # default location
    default_vector = os.path.normpath(os.path.join(os.getcwd(), "..", "vector_store"))
    vector_path = os.getenv("VECTOR_STORE_PATH") or default_vector
    print("Loading vector store from:", vector_path)
    store = load_store(vector_path)
    print("Running similarity search for:", query)
    try:
        # try to use similarity_search_with_score
        results = store.similarity_search_with_score(query, k=k)
    except Exception:
        # fallback to plain similarity_search
        docs = store.similarity_search(query, k=k)
        results = [(d, None) for d in docs]

    for i, (doc, score) in enumerate(results, 1):
        print(f"--- Result {i} ---")
        meta = getattr(doc, 'metadata', {}) or {}
        print('source:', meta.get('source') or meta.get('doc_id') or meta.get('filename'))
        content = getattr(doc, 'page_content', '')
        print('score:', score)
        print('excerpt:', content[:400].replace('\n', ' '))


if __name__ == '__main__':
    main()
