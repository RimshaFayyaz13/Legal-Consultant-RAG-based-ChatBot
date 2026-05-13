from __future__ import annotations
from typing import List, Dict, Any, Optional, Tuple
import pickle
from pathlib import Path

import faiss  # type: ignore
import numpy as np
from sentence_transformers import SentenceTransformer

from .config import EMBED_MODEL_NAME

class VectorStore:
    def __init__(self, model_name: str = EMBED_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Dict[str, Any]] = []  # {id, text, meta}

    def _embed(self, texts: List[str]) -> np.ndarray:
        embs = self.model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
        return np.array(embs).astype("float32")

    def _init_index(self, dim: int):
        self.index = faiss.IndexFlatIP(dim)

    def add(self, chunk_texts: List[str], metas: List[Dict[str, Any]]):
        vecs = self._embed(chunk_texts)
        if self.index is None:
            self._init_index(vecs.shape[1])
        self.index.add(vecs)
        start_id = len(self.chunks)
        for i, (t, m) in enumerate(zip(chunk_texts, metas)):
            self.chunks.append({"id": start_id + i, "text": t, "meta": m})

    def search(self, query: str, top_k: int) -> List[Tuple[float, Dict[str, Any]]]:
        if self.index is None or len(self.chunks) == 0:
            return []
        q = self._embed([query])
        D, I = self.index.search(q, top_k)
        results = []
        for score, idx in zip(D[0].tolist(), I[0].tolist()):
            if idx == -1:
                continue
            results.append((float(score), self.chunks[idx]))
        return results

    def save(self, index_path: Path, docs_path: Path):
        if self.index is None:
            return
        faiss.write_index(self.index, str(index_path))
        with open(docs_path, "wb") as f:
            pickle.dump(self.chunks, f)

    def load(self, index_path: Path, docs_path: Path) -> bool:
        if not index_path.exists() or not docs_path.exists():
            return False
        self.index = faiss.read_index(str(index_path))
        with open(docs_path, "rb") as f:
            self.chunks = pickle.load(f)
        return True
