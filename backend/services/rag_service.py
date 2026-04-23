import re
import hashlib
from typing import List

import faiss
import numpy as np


class InMemoryRAGStore:
    """A simple in-memory store for document text and chunks."""

    def __init__(self) -> None:
        self.document_text: str = ""
        self.chunks: List[str] = []
        self.dimension = 512
        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunk_map: List[str] = []

    def set_document(self, text: str) -> None:
        self.document_text = text
        self.chunks = split_text(text)
        print(f"[INFO] Number of chunks created: {len(self.chunks)}")

        self.index = faiss.IndexFlatIP(self.dimension)
        self.chunk_map = []

        if not self.chunks:
            return

        vectors = np.vstack([_embed_text(chunk, self.dimension) for chunk in self.chunks]).astype(np.float32)
        self.index.add(vectors)
        self.chunk_map = list(self.chunks)

    def has_document(self) -> bool:
        return bool(self.document_text.strip())

    def get_document(self) -> str:
        return self.document_text

    def retrieve_relevant_chunks(self, question: str, top_k: int = 5) -> List[str]:
        if not self.chunks or not question.strip():
            return []

        k = min(max(top_k, 3), 5)
        if self.index.ntotal == 0:
            return self.chunks[:k]

        query_vec = _embed_text(question, self.dimension).astype(np.float32).reshape(1, -1)
        scores, indices = self.index.search(query_vec, min(k, self.index.ntotal))

        results: List[str] = []
        for idx in indices[0]:
            if idx < 0 or idx >= len(self.chunk_map):
                continue
            results.append(self.chunk_map[idx])

        if not results:
            results = self.chunks[:k]

        print(f"[INFO] Retrieved chunks: {len(results)}")
        for i, chunk in enumerate(results, start=1):
            print(f"[INFO] Chunk {i}: {chunk[:120]}...")

        return results


def split_text(text: str, chunk_size: int = 900, overlap: int = 100) -> List[str]:
    if not text or not text.strip():
        return []

    cleaned = " ".join(text.split())
    chunks: List[str] = []
    start = 0
    length = len(cleaned)

    while start < length:
        end = min(start + chunk_size, length)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break

        start = max(end - overlap, 0)

    return chunks


def _embed_text(text: str, dimension: int) -> np.ndarray:
    vector = np.zeros(dimension, dtype=np.float32)
    tokens = re.findall(r"\b\w+\b", text.lower())
    if not tokens:
        return vector

    for token in tokens:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        idx = int(digest, 16) % dimension
        vector[idx] += 1.0

    norm = float(np.linalg.norm(vector))
    if norm > 0:
        vector = vector / norm

    return vector


rag_store = InMemoryRAGStore()
