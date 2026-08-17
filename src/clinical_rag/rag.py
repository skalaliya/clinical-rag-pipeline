"""Retrieval + answer generation with citations.

Two generation backends:
- "extractive" (default): returns the most relevant retrieved passages as the
  answer — zero external dependencies, so `docker compose up` demos instantly.
- "ollama": grounded LLM answer via a local Ollama model, constrained to the
  retrieved context and required to cite doc IDs.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any

from . import db
from .config import settings
from .embeddings import Embedder

SYSTEM_PROMPT = (
    "You are a careful clinical research assistant. Answer the question using ONLY "
    "the provided context passages. Cite the doc_id of every passage you rely on in "
    "square brackets, e.g. [SYN-007]. If the context does not contain the answer, "
    "say so explicitly — do not speculate."
)


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[str] = field(default_factory=list)
    passages: list[dict[str, Any]] = field(default_factory=list)
    backend: str = "extractive"


def retrieve(question: str, embedder: Embedder | None = None, top_k: int | None = None) -> list[dict[str, Any]]:
    embedder = embedder or Embedder()
    top_k = top_k or settings.top_k
    query_vec = embedder.embed_one(question)
    with db.get_conn() as conn:
        results = db.search(conn, query_vec, top_k)
        db.audit(conn, "api", "query", {"question": question, "results": len(results)})
        conn.commit()
    return results


def _extractive_answer(question: str, passages: list[dict[str, Any]]) -> str:
    if not passages:
        return "No relevant passages found in the index."
    lines = ["Most relevant evidence found:"]
    for p in passages:
        lines.append(f"- [{p['doc_id']}] {p['title']}: “{p['text'][:220]}…” (score {p['score']:.2f})")
    return "\n".join(lines)


def _ollama_answer(question: str, passages: list[dict[str, Any]]) -> str:
    context = "\n\n".join(f"[{p['doc_id']}] {p['title']}\n{p['text']}" for p in passages)
    payload = {
        "model": settings.ollama_model,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }
    req = urllib.request.Request(
        f"{settings.ollama_base_url}/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read())
    return data["message"]["content"]


def ask(question: str, embedder: Embedder | None = None) -> Answer:
    passages = retrieve(question, embedder)
    backend = settings.generation_backend
    if backend == "ollama":
        try:
            text = _ollama_answer(question, passages)
        except Exception as exc:  # noqa: BLE001 — graceful degradation, never a 500 for the demo
            text = _extractive_answer(question, passages) + f"\n\n(Ollama unavailable: {exc})"
            backend = "extractive-fallback"
    else:
        text = _extractive_answer(question, passages)
    return Answer(
        question=question,
        answer=text,
        citations=sorted({p["doc_id"] for p in passages}),
        passages=passages,
        backend=backend,
    )
