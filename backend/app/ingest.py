import argparse
import os
import traceback
from pathlib import Path
from typing import List
import logging

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.docstore.document import Document

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def load_faqs(path: str) -> List[str]:
    p = Path(path)
    texts = []
    if p.is_file():
        texts.append(p.read_text(encoding="utf-8"))
    elif p.is_dir():
        for f in p.glob("**/*.md"):
            texts.append(f.read_text(encoding="utf-8"))
    else:
        logger.warning("Source path %s not found", path)
    return texts


def ingest(source_path: str = None, vector_path: str = None):
    # default to project-relative paths assuming current dir is backend/
    default_source = os.path.normpath(os.path.join(os.getcwd(), "..", "data", "faqs.md"))
    default_vector = os.path.normpath(os.path.join(os.getcwd(), "..", "vector_store"))

    source_path = source_path or default_source
    vector_path = vector_path or default_vector

    logger.info("Ingest started")
    logger.info("Source path: %s", source_path)
    logger.info("Vector path: %s", vector_path)

    try:
        texts = load_faqs(source_path)
        if not texts:
            logger.error("No source texts found to ingest. Check source_path.")
            return False

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        docs = []
        for t in texts:
            parts = splitter.split_text(t)
            for p in parts:
                docs.append(Document(page_content=p))

        # choose embeddings provider based on environment
        if os.getenv("OPENAI_API_KEY"):
            logger.info("Using OpenAIEmbeddings (OPENAI_API_KEY present)")
            emb = OpenAIEmbeddings()
        else:
            logger.info("Using HuggingFaceEmbeddings (no OPENAI_API_KEY)")
            emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

        logger.info("Creating FAISS vectorstore (this may take a moment)")
        store = FAISS.from_documents(docs, emb)
        Path(vector_path).mkdir(parents=True, exist_ok=True)
        store.save_local(vector_path)
        logger.info("Saved vectorstore to %s", vector_path)
        return True

    except Exception as e:
        logger.error("Ingestion failed: %s", e)
        traceback.print_exc()
        return False


def _main():
    parser = argparse.ArgumentParser(description="Ingest docs into FAISS vectorstore")
    parser.add_argument("--source", help="Source markdown/file or directory", default=None)
    parser.add_argument("--vector", help="Output vector store directory", default=None)
    args = parser.parse_args()
    success = ingest(source_path=args.source, vector_path=args.vector)
    if not success:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
