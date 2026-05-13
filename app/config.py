from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

DATA_DIR: Path = Path(os.getenv("DATA_DIR", "data"))
INDEX_PATH: Path = Path(os.getenv("INDEX_PATH", "faiss_index.bin"))
DOCS_PATH: Path = Path(os.getenv("DOCS_PATH", "docs.pkl"))
EMBED_MODEL_NAME: str = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OPENAI_MODEL: str = os.getenv("MODEL", "gpt-4o-mini")
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
TOP_K: int = int(os.getenv("TOP_K", 4))
MAX_TOKENS_CONTEXT: int = int(os.getenv("MAX_TOKENS_CONTEXT", 2000))  # rough chars~tokens
MIN_RELEVANCE: float = float(os.getenv("MIN_RELEVANCE", 0.2))
PORT: int = int(os.getenv("PORT", 8000))

CHUNK_SIZE: int = 900
CHUNK_OVERLAP: int = 150
