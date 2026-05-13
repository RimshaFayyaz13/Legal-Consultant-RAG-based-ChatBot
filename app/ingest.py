from __future__ import annotations
from typing import List, Dict, Tuple
from pathlib import Path
import re

from pypdf import PdfReader

from .config import CHUNK_SIZE, CHUNK_OVERLAP

def read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")

def read_pdf(path: Path) -> str:
    text = []
    with open(path, "rb") as f:
        reader = PdfReader(f)
        for page in reader.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def chunk_text(text: str, source: str) -> List[Tuple[str, Dict]]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    n = len(text)
    i = 0
    while i < n:
        j = min(i + CHUNK_SIZE, n)
        chunk = text[i:j]
        meta = {"source": source, "start": i, "end": j}
        chunks.append((chunk, meta))
        i = j - CHUNK_OVERLAP
        if i < 0:
            i = 0
        if i >= n or j == n:
            break
    return chunks

def ingest_dir(dir_path: Path, add_fn) -> Tuple[int, int]:
    files = list(dir_path.glob("**/*.txt")) + list(dir_path.glob("**/*.pdf"))
    texts, metas = [], []
    for fp in files:
        try:
            content = read_pdf(fp) if fp.suffix.lower() == ".pdf" else read_txt(fp)
            for chunk, meta in chunk_text(content, source=str(fp.name)):
                texts.append(chunk)
                metas.append(meta)
        except Exception:
            continue
    if texts:
        add_fn(texts, metas)
    return len(texts), len(files)
