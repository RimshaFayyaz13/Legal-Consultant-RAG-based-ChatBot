from __future__ import annotations
from typing import List, Tuple, Dict, Any
from .config import OPENAI_API_KEY, OPENAI_MODEL, MAX_TOKENS_CONTEXT
try:
    from openai import OpenAI
except Exception:
    OpenAI = None

STRICT_SYSTEM_PROMPT = (
    "You are a legal assistant. Answer ONLY using the provided context. "
    "If the answer is not explicitly contained in the context, reply exactly with: No relevant information found. "
    "Be concise and cite the source filenames in brackets like [source.pdf]."
)

def call_llm(prompt: str, max_tokens: int = 300) -> str:
    if not OPENAI_API_KEY or OpenAI is None:
        # Fallback extractive heuristic to keep app usable without an API key
        return prompt.split("\n\nCONTEXT:")[-1][:max_tokens]
    client = OpenAI(api_key=OPENAI_API_KEY)
    resp = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": STRICT_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content.strip()

def build_context(results: List[Tuple[float, Dict[str, Any]]], query: str) -> str:
    lines = []
    total_chars = 0
    for score, chunk in results:
        tag = f"[{chunk['meta'].get('source','?')}]"
        snippet = chunk["text"]
        lines.append(f"{tag} {snippet}")
        total_chars += len(snippet)
        if total_chars >= MAX_TOKENS_CONTEXT * 4:
            break
    return "\n\n".join(lines)
