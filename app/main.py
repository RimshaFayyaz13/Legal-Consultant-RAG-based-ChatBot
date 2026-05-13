from __future__ import annotations
from typing import List, Tuple, Dict, Any
from pathlib import Path
import io

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .config import DATA_DIR, INDEX_PATH, DOCS_PATH, TOP_K, MIN_RELEVANCE, PORT
from .store import VectorStore
from .ingest import ingest_dir, chunk_text
from .llm import call_llm, build_context

from pypdf import PdfReader

app = FastAPI(title="Legal RAG Bot", version="0.2.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

vs = VectorStore()

class ChatRequest(BaseModel):
    query: str

@app.get("/", response_class=HTMLResponse)
def home():
    html = (Path(__file__).parent / "ui" / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html)

@app.post("/chat")
def chat(req: ChatRequest):
    q = req.query.strip()
    if not q:
        return JSONResponse({"answer": "Please enter a question.", "sources": []})

    results = vs.search(q, TOP_K)
    best = max([s for s,_ in [(r[0], r[1]) for r in results]] or [0.0])
    if not results or best < MIN_RELEVANCE:
        return JSONResponse({"answer": "No relevant information found.", "sources": []})

    context = build_context(results, q)
    if not context.strip():
        return JSONResponse({"answer": "No relevant information found.", "sources": []})

    user_prompt = (
        f"User question: {q}\n\n"
        f"CONTEXT:\n{context}\n\n"
        "Rules: Answer ONLY from the CONTEXT. If answer not present, reply exactly: No relevant information found."
    )
    answer = call_llm(user_prompt)

    srcs = list({c[1]['meta']['source'] for c in results})
    return JSONResponse({"answer": answer, "sources": srcs})

@app.post("/ingest")
async def ingest(files: List[UploadFile] = File(...)):
    texts, metas = [], []
    for uf in files:
        data = await uf.read()
        try:
            if uf.filename.lower().endswith(".pdf"):
                reader = PdfReader(io.BytesIO(data))
                content = "\n".join([p.extract_text() or "" for p in reader.pages])
            else:
                content = data.decode("utf-8", errors="ignore")
            for chunk, meta in chunk_text(content, source=uf.filename):
                texts.append(chunk)
                metas.append(meta)
        except Exception as e:
            return JSONResponse({"status": "error", "detail": str(e)}, status_code=400)
    if texts:
        vs.add(texts, metas)
        vs.save(INDEX_PATH, DOCS_PATH)
    return {"status": "ok", "chunks_added": len(texts)}

@app.on_event("startup")
def _startup():
    ok = vs.load(INDEX_PATH, DOCS_PATH)
    if ok:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    added, files = ingest_dir(DATA_DIR, vs.add)
    if added:
        vs.save(INDEX_PATH, DOCS_PATH)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=PORT)
