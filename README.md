# Legal RAG Chatbot

An end-to-end minimal Retrieval-Augmented Generation (RAG) chatbot tailored for **legal documents**.

## Highlights
- **Strict grounding**: answers only from your uploaded legal texts.
- **Graceful fallback**: returns **`No relevant information found.`** when content is out-of-scope.
- **Citations**: every answer cites the exact legal excerpts it used.
- **Simple UI** for quick testing; **FastAPI backend** you can deploy anywhere.
- **Pluggable embeddings/LLM**: use OpenAI (recommended) or a local embeddings model.

---

## Project Structure
```
legal-rag-bot/
├─ backend/
│  ├─ app.py              # FastAPI app (chat + ingest endpoints)
│  ├─ rag.py              # Core RAG pipeline (chunk, embed, search, answer)
│  ├─ models.py           # Pydantic models / dataclasses
│  ├─ requirements.txt    # Python deps
│  ├─ .env.example        # Environment variables template
│  └─ README_BACKEND.md   # Backend usage
├─ frontend/
│  ├─ index.html          # Minimal UI
│  ├─ script.js           # Calls FastAPI
│  └─ styles.css          # Styles
└─ data/                  # Put your legal docs here (PDF/DOCX/TXT/CSV/XLSX)
```

---

## Quickstart

### 1) Python env & install
```bash
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Set your keys in .env (OPENAI_API_KEY)
```

### 2) Put docs
Place your legal documents into `../data/`. Supports: `.pdf`, `.docx`, `.txt`, `.csv`, `.xlsx`.

### 3) Build the index
```bash
uvicorn app:app --reload
# In another terminal, trigger ingestion:
curl -X POST "http://localhost:8000/ingest"
```

### 4) Run the UI
Open `../frontend/index.html` in your browser (or serve it). Chat with your bot.

---

## Design Notes

- **Chunking**: adaptive by characters with overlap; tuned for statute-like text.
- **Embeddings**: default OpenAI (`text-embedding-3-large`). Fallback: `sentence-transformers/all-MiniLM-L6-v2`.
- **Vector store**: FAISS (in-memory + disk persistence).
- **Scoring**: cosine similarity with a min_score threshold to enforce “No relevant information found.”
- **Answering**: a *strict* system prompt instructs the LLM to only use provided context; never hallucinate; otherwise reply with the fallback string.
- **Citations**: top-k chunks used are returned with titles + page/sheet info and character spans.

---

## Production Hardening (outline)
- Document redaction & PII scrubbing.
- Access control & tenant isolation.
- Evaluations: grounding (faithfulness), coverage, and refusal rates.
- Observability: trace RAG steps and store telemetry.
- Guardrails: profanity, hate, and legal-risk checks.
- Caching: embedding + retrieval caches for hot queries.
- Batch pre-compute: frequent-Q queries (FAQs) distilled to canonical answers.
- Router: for multilingual, domain routing, or “no-LLM” extractive answers.

Good luck in your interview!
