import os
import io
import json
import math
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
from pypdf import PdfReader
from docx import Document
from dotenv import load_dotenv
# Embeddings
from sentence_transformers import SentenceTransformer
from openai import OpenAI
try:
    import faiss   
except Exception:
    faiss = None

load_dotenv()

DATA_DIR = os.getenv("DATA_DIR", "D:/AI Projects/legal-rag-bot/data")
INDEX_PATH = os.getenv("INDEX_PATH", "D:/AI Projects/legal-rag-bot/backend/index.faiss")
METADATA_PATH = os.getenv("METADATA_PATH", "D:/AI Projects/legal-rag-bot/backend/index_meta.json")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sbert:all-MiniLM-L6-v2")
GENERATION_MODEL = "gpt-4o-mini"

TOP_K = int(os.getenv("TOP_K", "12"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.30"))

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "220"))

FALLBACK_STRING = "No relevant information found."

# Utilities
@dataclass
class Chunk:
    doc_id: str
    source: str
    location: str   
    text: str

def _hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

def _read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()

def _read_pdf(path: str) -> List[Tuple[str, str]]:
    reader = PdfReader(path)
    out = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        out.append((f"page {i}", text))
    return out

def _read_docx(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def _read_csv(path: str) -> str:
    df = pd.read_csv(path)
    return df.to_string(index=False)

def _read_xlsx(path: str) -> List[Tuple[str, str]]:
    # Returns list of where the llm extracted tyxt from (location, text) per sheet
    xl = pd.ExcelFile(path)
    out = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)
        text = df.to_string(index=False)
        out.append((f"sheet {sheet}", text))
    return out

def load_documents(data_dir: str = DATA_DIR) -> List[Chunk]:
    chunks: List[Chunk] = []
    for root, _, files in os.walk(data_dir):
        for name in files:
            p = os.path.join(root, name)
            lower = name.lower()
            try:
                if lower.endswith(".txt"):
                    text = _read_txt(p)
                    chunks += chunk_text(text, source=name, doc_id=_hash(p), location="full")
                elif lower.endswith(".pdf"):
                    for loc, page_text in _read_pdf(p):
                        chunks += chunk_text(page_text, source=name, doc_id=_hash(p), location=loc)
                elif lower.endswith(".docx"):
                    text = _read_docx(p)
                    chunks += chunk_text(text, source=name, doc_id=_hash(p), location="full")
                elif lower.endswith(".csv"):
                    text = _read_csv(p)
                    chunks += chunk_text(text, source=name, doc_id=_hash(p), location="full")
                elif lower.endswith(".xlsx") or lower.endswith(".xls"):
                    for loc, sheet_text in _read_xlsx(p):
                        chunks += chunk_text(sheet_text, source=name, doc_id=_hash(p), location=loc)
                else:
                    
                    pass
            except Exception as e:
                
                print(f"[loader] Failed to load {p}: {e}")
                continue
    return chunks

def chunk_text(text: str, source: str, doc_id: str, location: str) -> List[Chunk]:
    text = (text or "").strip()
    if not text:
        return []
    out: List[Chunk] = []
    n = CHUNK_SIZE
    o = CHUNK_OVERLAP
    i = 0
    L = len(text)
    while i < L:
        j = min(i + n, L)
        part = text[i:j]
        out.append(Chunk(doc_id=doc_id, source=source, location=location, text=part))
        if j == L:
            break
        i = j - o
        if i < 0:
            i = 0
    return out

class Embedder:
    def __init__(self, model_id: str = EMBEDDING_MODEL):
        self.kind, self.model = self._parse(model_id)
        self._client = None
        self._sbert = None
        if self.kind == "openai":
            self._client = OpenAI()
        else:
            self._sbert = SentenceTransformer(self.model)

    def _parse(self, s: str):
        # formats: "openai:model" or "sbert:model" whatever will be used by the company
        if ":" in s:
            kind, model = s.split(":", 1)
        else:
            kind, model = "openai", s
        return kind, model

    def embed(self, texts: List[str]) -> np.ndarray:
        if self.kind == "openai":
            # Batch in chunks of ~1000 tokens (just do small batches to do it fast)
            out = []
            for t in texts:
                resp = self._client.embeddings.create(model=self.model, input=t)
                out.append(resp.data[0].embedding)
            return np.array(out, dtype="float32")
        else:
            embs = self._sbert.encode(texts, show_progress_bar=False, normalize_embeddings=True)
            return np.array(embs, dtype="float32")


class VectorStore:
    """
    Uses FAISS if available; otherwise a NumPy brute-force index.
    Both do cosine similarity (inner product on normalized embeddings).
    """
    def __init__(self, dim: int = 1536):
        self.dim = dim
        self.meta: List[Dict[str, Any]] = []
        if faiss is not None:
            self.backend = "faiss"
            self.index = faiss.IndexFlatIP(dim)
        else:
            self.backend = "numpy"
            self._mat = None  # np.ndarray [N, dim]

    def _normalize(self, X: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-10
        return (X / norms).astype("float32")

    def add(self, embs: np.ndarray, meta: List[Dict[str, Any]]):
        embs = self._normalize(embs)
        if self.backend == "faiss":
            if self.index.ntotal == 0 and self.index.d != embs.shape[1]:
                self.index = faiss.IndexFlatIP(embs.shape[1])
            self.index.add(embs)
        else:
            self._mat = embs if self._mat is None else np.vstack([self._mat, embs])
        self.meta.extend(meta)

    def search(self, q: np.ndarray, top_k: int):
        qn = self._normalize(q)
        if self.backend == "faiss":
            D, I = self.index.search(qn, top_k)
        else:
            if self._mat is None or self._mat.shape[0] == 0:
                D = np.zeros((qn.shape[0], top_k), dtype="float32")
                I = -np.ones((qn.shape[0], top_k), dtype="int64")
            else:
                sims = qn @ self._mat.T
                I = np.argpartition(-sims, kth=min(top_k-1, sims.shape[1]-1), axis=1)[:, :top_k]
                row_sorted = np.take_along_axis(sims, I, axis=1)
                order = np.argsort(-row_sorted, axis=1)
                I = np.take_along_axis(I, order, axis=1)
                D = np.take_along_axis(sims, I, axis=1).astype("float32")
        metas = [[self.meta[i] for i in row if i != -1] for row in I]
        return D, I, metas

    def save(self, path: str = INDEX_PATH, meta_path: str = METADATA_PATH):
        if self.backend == "faiss":
            faiss.write_index(self.index, path)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def load(self, path: str = INDEX_PATH, meta_path: str = METADATA_PATH):
        if self.backend == "faiss":
            self.index = faiss.read_index(path)
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)


class StrictAnswerer:
    """
    Extractive-first. If we have context, produce an answer ONLY from it.
    Use the fallback string only when there is truly no usable context.
    If the LLM returns the fallback despite good context, fall back to a
    strictly-extractive snippet (no LLM hallucination).

    """
    def __init__(self, model_id: str = GENERATION_MODEL):
        self.model = (model_id or "").lower()
        self.use_llm = False
        self.client = None

        key = os.getenv("OPENAI_API_KEY")
        if key and self.model not in ("", "none"):
            try:
                from openai import OpenAI
                self.client = OpenAI()
                self.use_llm = True
            except Exception:
                self.use_llm = False
    def _fallback_extractive(self, joined: str) -> str:
        # Return a trimmed, verbatim extractive snippet (no invention)
        # Prefer lines that look like steps or conditions if present.
        text = joined.strip()
        if not text:
            return FALLBACK_STRING
        # Heuristic: keep the first ~2000 chars
        return text[:2000]

    def answer(self, query: str, contexts: List[str]) -> str:
        # If truly no context, return fallback ... it will help identifying 
        usable = [c.strip() for c in contexts if c and c.strip()]
        if not usable:
            return FALLBACK_STRING

        # Join multiple chunks (Excel rows are often fragmented / noisy)
        joined = "\n\n---\n\n".join(usable[:5])

        # Fast local extractive path (no LLM)
        if not self.use_llm:
            # Return the most relevant passages (length)
            return joined[:2500] if joined else FALLBACK_STRING

        # LLM path: extraction-only; no improvisign or add ons 
        system = (
            "أنت مساعد قانوني. أجب بدقة وبالعربية وبالاعتماد على السياق فقط. "
            f"إذا لم يتضمن السياق الإجابة، أجب بالنص التالي فقط: \"{FALLBACK_STRING}\". "
            "لا تضف معلومات خارج السياق. فضّل التعداد النقطي للاشتراطات أو الإجراءات."
        )
        user = (
            f"السؤال:\n{query}\n\n"
            "السياق (مقتطفات متعددة وقد تتضمن جداول أو نقاط):\n"
            f"{joined}\n\n"
            "استخرج المتطلبات/الخطوات حرفيًا قدر الإمكان، ورتّبها كنقاط مختصرة. "
            "إذا كانت موزعة على عدة فقرات، اجمعها. "
            f"إذا تعذر تحديدها من السياق، أجب بالنص: \"{FALLBACK_STRING}\"."
        )
        try:
            resp = self.client.chat.completions.create(
                model=os.getenv("GENERATION_MODEL", "gpt-4o-mini"),
                messages=[{"role":"system","content":system}, {"role":"user","content":user}],
                temperature=0.0,
            )
            text = (resp.choices[0].message.content or "").strip()
        except Exception:
            # If the API call fails for any reason, return strict extract
            return self._fallback_extractive(joined)

        # If the model still chose the fallback despite good context, backstop to extractive snippet
        if text == FALLBACK_STRING and len(joined) >= 200:
            return self._fallback_extractive(joined)

        return text if text else FALLBACK_STRING



class RAGPipeline:
    def __init__(self):
        self.embedder = Embedder(EMBEDDING_MODEL)
        self.store = VectorStore()
        self.answerer = StrictAnswerer(GENERATION_MODEL)

    def ingest(self, data_dir: str = DATA_DIR) -> Dict[str, Any]:
        chunks = load_documents(data_dir)
        if not chunks:
            return {"chunks_indexed": 0, "dims": 0, "index_path": INDEX_PATH, "meta_path": METADATA_PATH}

        texts = [c.text for c in chunks]
        embs = self.embedder.embed(texts)

        self.store = VectorStore(dim=int(embs.shape[1]))

        metas = []
        for c in chunks:
            metas.append({
                "doc_id": c.doc_id,
                "source": c.source,
                "location": c.location,
                "excerpt": c.text[:250],
                "text": c.text
            })

        self.store.add(embs, metas)
        self.store.save()
        return {"chunks_indexed": len(chunks), "dims": int(embs.shape[1]), "index_path": INDEX_PATH, "meta_path": METADATA_PATH}

    def _ensure_loaded(self):
        if self.store.backend == "faiss":
            if getattr(self.store, "index", None) is None or self.store.index.ntotal == 0:
                self.store.load()
        else:
            # numpy backend: rebuild from disk isn't implemented; load only metadata
            if not self.store.meta:
                try:
                    with open(METADATA_PATH, "r", encoding="utf-8") as f:
                        self.store.meta = json.load(f)
                except Exception:
                    pass


    def retrieve(self, query: str) -> Tuple[List[Dict[str, Any]], List[str]]:
        self._ensure_loaded()
        q_emb = self.embedder.embed([query])
        D, I, metas = self.store.search(q_emb, TOP_K)

        # Filter by MIN_SCORE
        scores = D[0].tolist() if len(D) else []
        selected = []
        contexts = []
        for score, meta in zip(scores, metas[0] if metas else []):
            if score >= MIN_SCORE:
                meta_copy = dict(meta)
                meta_copy["score"] = float(score)
                selected.append(meta_copy)
                contexts.append(meta.get("text") or meta.get("excerpt") or "")
        return selected, contexts

    def chat(self, query: str) -> Dict[str, Any]:
        selected, contexts = self.retrieve(query)
        if not contexts:
            return {
                "answer": FALLBACK_STRING,
                "sources": [],
                "used_fallback": True,
                "debug": {"reason": "Below MIN_SCORE or no matches"}
            }
        answer = self.answerer.answer(query, contexts)
        used_fallback = (answer.strip() == FALLBACK_STRING)
        return {
            "answer": answer,
            "sources": selected,
            "used_fallback": used_fallback
        }
