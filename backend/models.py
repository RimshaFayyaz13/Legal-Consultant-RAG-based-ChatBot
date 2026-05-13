from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class IngestResponse(BaseModel):
    chunks_indexed: int
    dims: int
    index_path: str
    meta_path: str

class ChatRequest(BaseModel):
    query: str

class Source(BaseModel):
    doc_id: str
    source: str
    location: str
    score: float
    excerpt: str

class ChatResponse(BaseModel):
    answer: str
    sources: List[Source]
    used_fallback: bool
    debug: Optional[Dict[str, Any]] = None
