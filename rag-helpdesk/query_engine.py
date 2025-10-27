import os
import faiss
import pickle
from sentence_transformers import SentenceTransformer
from typing import List

# Загружаем модель
model = SentenceTransformer("all-MiniLM-L6-v2")

# Пути к сохранённым данным
INDEX_PATH = "data/index.faiss"
DOCS_PATH = "data/docs.pkl"

# Загружаем FAISS индекс и документы
if os.path.exists(INDEX_PATH) and os.path.exists(DOCS_PATH):
    index = faiss.read_index(INDEX_PATH)
    with open(DOCS_PATH, "rb") as f:
        documents = pickle.load(f)
else:
    index = None
    documents = []

def query_documents(query: str, top_k: int = 3) -> str:
    if index is None:
        return "Индекс не загружен. Сначала запусти ingest_documents.py"

    query_vec = model.encode([query])
    D, I = index.search(query_vec, top_k)

    results = []
    for idx in I[0]:
        if 0 <= idx < len(documents):
            results.append(documents[idx])

    return "\n---\n".join(results)
