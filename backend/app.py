import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
from fastapi import Body
from rag import RAGPipeline
from models import IngestResponse, ChatRequest, ChatResponse, Source
from rag import RAGPipeline, FALLBACK_STRING

load_dotenv()
app = FastAPI(title="Legal RAG Chatbot", version="1.0.0")

# Allow local file UI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pipeline = RAGPipeline()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ingest", response_model=IngestResponse)
def ingest():
    res = pipeline.ingest()
    return IngestResponse(**res)

@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    res = pipeline.chat(req.query)
    sources = [Source(**s) for s in res.get("sources", [])]
    return ChatResponse(answer=res["answer"], sources=sources, used_fallback=res["used_fallback"])


@app.post("/debug/retrieve")
def debug_retrieve(payload: dict = Body(...)):
    q = payload.get("query", "")
    selected, contexts = pipeline.retrieve(q)
    # return top 5 for inspection
    return {
        "query": q,
        "results": [
            {
                "score": s["score"],
                "source": s["source"],
                "location": s.get("location"),
                "preview": (s.get("text") or s.get("excerpt") or "")[:400]
            }
            for s in selected[:5]
        ]
    }

