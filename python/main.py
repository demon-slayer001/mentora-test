# ============================================================================
# Project: Local Vector Database and Data Cleaner
# Stack: Python, NumPy, Pandas, ChromaDB
# Milestone Focus: Dataset Ingestion and Pandas Cleaning Pipeline -> Text Chunking and NumPy Array Transformation
# ============================================================================
import math
from collections import Counter


def tokenize(text: str) -> Counter:
    words = [w.strip(".,!?;:()").lower() for w in text.split()]
    return Counter(w for w in words if len(w) > 2)

def cosine_similarity(c1: Counter, c2: Counter) -> float:
    common = set(c1.keys()) & set(c2.keys())
    dot = sum(c1[k] * c2[k] for k in common)
    mag1 = math.sqrt(sum(v * v for v in c1.values()))
    mag2 = math.sqrt(sum(v * v for v in c2.values()))
    return round(dot / (mag1 * mag2), 4) if mag1 and mag2 else 0.0


documents = [
    ("doc-1", "FastAPI builds typed async Python REST APIs with Pydantic validation"),
    ("doc-2", "LangGraph orchestrates stateful multi-step AI agent workflows"),
    ("doc-3", "Vector search ranks documents using cosine similarity over embeddings"),
]

query = "What is python?"
q_vec = tokenize(query)
ranked = sorted(
    [(cosine_similarity(q_vec, tokenize(text)), doc_id, text) for doc_id, text in documents],
    reverse=True,
)

print(f"Query: {query}\n")
for score, doc_id, text in ranked:
    print(f"  [{score:.4f}] {doc_id}: {text}")

# TODO Challenge:
# 1. Implement document chunking with configurable chunk_size & overlap.
# 2. Add stop-word filtering to improve retrieval precision!
