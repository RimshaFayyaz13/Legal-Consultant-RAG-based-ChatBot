# Backend: FastAPI

## Run
```bash
uvicorn app:app --reload
```

## Endpoints
- `POST /ingest` — scans `DATA_DIR`, chunks, embeds, builds FAISS index.
- `POST /chat` — body: `{ "query": "..." }` → answer with citations.
- `GET /health` — basic health check.

## Environment
Configure via `.env` or real env vars. See `.env.example`.
